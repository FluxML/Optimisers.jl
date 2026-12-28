module OptimisersReactantExt

using Optimisers: Optimisers, @..
using LinearAlgebra: LinearAlgebra
using Reactant: Reactant, TracedRNumber, TracedRArray, ConcretePJRTArray, ConcreteIFRTArray
using Reactant: ConcretePJRTNumber, ConcreteIFRTNumber

# Once https://github.com/EnzymeAD/Reactant.jl/pull/835 we can support throwing errors
# from compiled MLIR
@inline function Optimisers._assert_positive_eta(eta, ::TracedRNumber{Bool})
    return
end
@inline Optimisers._assert_domain(::TracedRNumber{Bool}, val, msg) = nothing

# The generic `map` scalar-indexes, which is disallowed on GPU. Build on the host and
# place it like `zero(x)` does.
for CA in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval Optimisers.onevalue(λ::T, x::$CA{T}) where {T} = $CA(
        fill(λ, size(x)); client = Reactant.XLA.client(x), device = Reactant.XLA.device(x),
        x.sharding)
end

# Copying between a parameter array and its part of the vector of `destructure` scalar-indexes,
# which is disallowed on GPU. Build that vector on the host and copy it once, and copy whole
# arrays into the parameters of `destructure!`.
for CA in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval begin
        Optimisers._copyleaves!(flat::$CA, leaves) = copyto!(flat,
            Optimisers._copyleaves!(Vector{eltype(flat)}(undef, length(flat)), map(Array, leaves)))
        function Optimisers._write!(x::$CA, o::Integer, flat, seen)
            y = Array(flat[o .+ (1:length(x))])
            copyto!(x, reshape(convert(Array{eltype(x)}, y), size(x)))
            nothing
        end
    end
end

Optimisers._convert(::Type{T}, x::TracedRNumber) where {T} = convert(TracedRNumber{T}, x)

# Traced parameters have eltype `TracedRNumber{T}`, so compute in `TracedRNumber{opmath(T)}`.
Optimisers.opmath(::Type{TracedRNumber{T}}) where {T} = TracedRNumber{Optimisers.opmath(T)}

# A scalar has no axes to partition, so replicate it on the parameter's mesh.
for (CA, CN) in ((ConcretePJRTArray, ConcretePJRTNumber), (ConcreteIFRTArray, ConcreteIFRTNumber))
    @eval begin
        function Optimisers._state_scalar(x::$CA, value)
            sharding = Reactant.Sharding.is_sharded(x.sharding) ?
                Reactant.Sharding.Replicated(x.sharding.mesh) : x.sharding
            return $CN(value; client = Reactant.XLA.client(x), device = Reactant.XLA.device(x),
                       sharding)
        end

        function Optimisers._state_scalar(x::$CN{T}, value) where {T}
            return $CN{T}(convert(T, value); client = Reactant.XLA.client(x),
                          device = Reactant.XLA.device(x), x.sharding)
        end
    end
end

# `LinearAlgebra.norm` iterates, and so does the `Broadcasted` reduction reached when the
# gradient is the lazy output of a previous rule. Materialise the latter, and compute the
# norm of a concrete array in a compiled function (a traced one has its own `norm`).
Optimisers._norm(dx::Union{ConcretePJRTArray,ConcreteIFRTArray}, p::Real) =
    Reactant.@jit LinearAlgebra.norm(dx, p)

# BLAS cannot multiply concrete arrays, so compile the whole iteration of `Muon`.
# While tracing `apply!` with an untyped gradient, inference reaches this method, and on
# Julia 1.10 optimising the inferred `@jit` crashes (φ node not at the start of a block).
# `invokelatest` keeps it out of inference.
Optimisers._newton_schulz(G::Union{ConcretePJRTArray{<:Any,2},ConcreteIFRTArray{<:Any,2}},
                          coefficients, steps::Int, epsilon) =
    Base.invokelatest(_compiled_newton_schulz, G, coefficients, steps, epsilon)
_compiled_newton_schulz(G, coefficients, steps, epsilon) =
    Reactant.@jit Optimisers._newton_schulz(G, coefficients, steps, epsilon)

Optimisers._newton_schulz!(G::Union{ConcretePJRTArray{<:Any,2},ConcreteIFRTArray{<:Any,2}},
                           coefficients, steps::Int, epsilon) =
    Base.invokelatest(_compiled_newton_schulz!, G, coefficients, steps, epsilon)
_compiled_newton_schulz!(G, coefficients, steps, epsilon) =
    Reactant.@jit Optimisers._newton_schulz!(G, coefficients, steps, epsilon)

const ReactantStyle = Union{
    Broadcast.ArrayStyle{ConcretePJRTArray}, Broadcast.ArrayStyle{ConcreteIFRTArray},
    Reactant.TracedRArrayOverrides.AbstractReactantArrayStyle,
}
Optimisers._norm(dx::Broadcast.Broadcasted{<:ReactantStyle}, p::Real) =
    Optimisers._norm(copy(dx), p)

# `T(::TracedRNumber)` is not defined, so the stock `T(o.eta)` / `T.(o.beta)` lines blow
# up when the rule's scalars are traced (promoted via `to_rarray(opt; track_numbers=...)`
# or `make_reactant_compatible`). Convert traced scalars within the trace instead, so the
# arithmetic runs in `opmath` of the parameters' eltype as in the eager rule.
@inline _to(::Type{T}, x::TracedRNumber) where {T} = convert(TracedRNumber{T}, x)
@inline _to(::Type{T}, x) where {T} = T(x)
@inline _eps(::Type{T}, x::TracedRNumber) where {T} = _to(real(Optimisers.opmath(T)), x)
@inline _eps(::Type{T}, x) where {T} = Optimisers._eps(T, x)

# A traced `AccumGrad` cannot return `nothing` on the steps where it is still accumulating.
# It returns its (zero until complete) update wrapped together with the traced flag
# `ready`, which the traced `OptimiserChain` below uses to hold the downstream rules'
# state. Anything else consuming the update just broadcasts over `dx`.
struct AccumulatedGrad{D,R}
    dx::D
    ready::R
end

Base.broadcastable(g::AccumulatedGrad) = g.dx

function Optimisers.apply!(
    o::Optimisers.AccumGrad{<:TracedRNumber{<:Integer}}, state, x, dx
)
    accum_dx, counter = state
    restart = counter == 1
    @.. accum_dx = ifelse(restart, zero(accum_dx), accum_dx) + dx / o.n
    ready = counter == o.n
    counter = ifelse(ready, one(counter), counter + 1)
    dx′ = @. ifelse(ready, accum_dx, zero(accum_dx))
    return (accum_dx, counter), AccumulatedGrad(dx′, ready)
end

# Under tracing the rules after an `AccumGrad` cannot be skipped, so they run on every
# step and their previous state is selected back until the accumulation is complete.
function Optimisers.apply!(
    o::Optimisers.OptimiserChain, states, x::TracedRArray, dx, dxs...
)
    init = ((), dx, nothing)
    states′, dx′, ready = foldl(tuple.(o.opts, states); init) do (states′, dx′, ready), (opt, state)
        dx′ isa Optimisers.Zero && return (states′..., state), dx′, ready
        old = ready === nothing ? state : _snapshot(state)
        state′, dx′ = Optimisers.apply!(opt, state, x, dx′, dxs...)
        ready === nothing || (state′ = _select(ready, state′, old))
        if dx′ isa AccumulatedGrad
            ready = ready === nothing ? dx′.ready : ready & dx′.ready
            dx′ = dx′.dx
        end
        return (states′..., state′), dx′, ready
    end
    (ready === nothing || dx′ isa Optimisers.Zero) && return states′, dx′
    dx′ = @. ifelse(ready, dx′, zero(dx′))
    return states′, AccumulatedGrad(dx′, ready)
end

# Rules update their state arrays in place, so keep a (free, under tracing) copy of the
# old values to select from.
_snapshot(x::TracedRArray) = copy(x)
_snapshot(x::Union{Tuple,NamedTuple}) = map(_snapshot, x)
_snapshot(x) = x

_select(c, new::TracedRArray, old::TracedRArray) = ifelse.(c, new, old)
_select(c, new::TracedRNumber{T}, old::TracedRNumber) where {T} = ifelse(c, new, _to(T, old))
_select(c, new::Tuple, old::Tuple) = map((n, o) -> _select(c, n, o), new, old)
_select(c, new::NamedTuple{K}, old::NamedTuple{K}) where {K} =
    map((n, o) -> _select(c, n, o), new, old)
_select(c, new, old) = new

# Selecting the old state back still runs the whole optimiser on every step. When every leaf's rule
# starts with `AccumGrad`, a traced conditional instead runs the update only on the steps where some
# leaf completes its accumulation, and on the others only accumulates. The leaves are arrays, which
# `_update!` writes in place under tracing, so the model is returned as it is.
function Optimisers._update_or_accumulate!(done::TracedRNumber{Bool}, tree, model, grads, grad...)
    for ℓ in keys(grads)
        ℓ.state = _unalias(ℓ.state)
    end
    Reactant.@trace track_numbers=false if done
        _update_all!(tree, model, grad...)
    else
        _accumulate_all!(tree, model, grad...)
    end
    return model
end

# The branches assign new states, and the conditional writes each new value into the traced number
# that held the old one. A number the state shares with the rule, as Adam's `βt` and `beta` after a
# traced `setup`, would change the rule too (EnzymeAD/Reactant.jl#3725), so each state gets
# numbers of its own. The compiler folds the additions away.
_unalias(x::TracedRNumber) = x + zero(x)
_unalias(x::TracedRNumber{Bool}) = x | false
_unalias(x::Union{Tuple,NamedTuple}) = map(_unalias, x)
_unalias(x) = x

# A traced conditional can't capture the `IdDict` of gradients, so each branch collects its own.
function _update_all!(tree, model, grad...)
    Optimisers._update!(tree, model; grads = _leaf_grads(tree, model, grad...), params = IdDict())
    return nothing
end

function _accumulate_all!(tree, model, grad...)
    for (ℓ, dxs) in _leaf_grads(tree, model, grad...)
        ℓ.frozen || (ℓ.state = Optimisers._accumulate(ℓ.rule, ℓ.state, first(dxs)))
    end
    return nothing
end

function _leaf_grads(tree, model, grad...)
    grads = IdDict{Optimisers.Leaf, Any}()
    Optimisers._grads!(grads, tree, model, grad...)
    return grads
end

# RAdam under tracing. Stock `apply!` (rules.jl) takes a host-side
# `if ρ > 4` branch, which fires `TypeError: non-boolean
# (TracedRNumber{Bool}) used in boolean context` because `ρ` is a
# TracedRNumber whenever the state's `βt` tuple or its `mt`/`vt`
# arrays trace, regardless of whether the rule's own `beta` field was
# promoted. This variant uses `ifelse` / `ifelse.` so both arms lower
# to XLA selects with no host branching. The `one(ρ)` fallback inside
# `sqrt` ensures the argument is valid when ρ ≤ 4 (the value is
# discarded by the outer broadcasted `ifelse.`). Dispatch fires
# whenever `x` is a `TracedRArray`, which is the only situation in
# which `apply!` runs inside a Reactant trace, so eager / CPU users
# continue to hit the stock method.
function Optimisers.apply!(
    o::Optimisers.RAdam, state, x::TracedRArray{T}, dx,
) where {T}
    S = Optimisers.opmath(T)
    η = _to(S, o.eta)
    β = map(b -> _to(S, b), o.beta)
    ϵ = _eps(T, o.epsilon)
    ρ∞ = real(2 / (1 - β[2]) - 1)

    mt, vt, βt, t = state

    @.. mt = β[1] * mt + (1 - β[1]) * dx
    @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
    ρ = real(ρ∞ - 2 * t * βt[2] / (1 - βt[2]))

    r = sqrt(ifelse(ρ > 4,
        (ρ - 4) * (ρ - 2) * ρ∞ / ((ρ∞ - 4) * (ρ∞ - 2) * ρ),
        one(ρ)))

    mt_bc = mt ./ (1 .- βt[1])
    dx′ = ifelse.(ρ > 4,
        mt_bc ./ (sqrt.(vt ./ (1 .- βt[2])) .+ ϵ) .* η .* r,
        mt_bc .* η)

    return (mt, vt, βt .* β, t + 1), dx′
end

end
