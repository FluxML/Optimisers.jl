using Optimisers
using ChainRulesCore, Functors, StaticArrays, Zygote
using LinearAlgebra, Statistics, Test, Random
using BFloat16s: BFloat16
import ForwardDiff

Random.seed!(1)

RULES = [
  # All the rules at default settings:
  Descent(), Adam(), Momentum(), Nesterov(), Rprop(), RMSProp(),
  AdaGrad(), AdaMax(), AdaDelta(), AMSGrad(), NAdam(),
  AdamW(), RAdam(), OAdam(), AdaBelief(), Lion(),
  MixedPrecision(Float64, Adam()),
  Adafactor(),
  # A few chained combinations:
  OptimiserChain(SignDecay(0.001), Adam(0.001)),
  OptimiserChain(ClipNorm(), Adam(0.001)),
  OptimiserChain(ClipGrad(0.5), Momentum()),
  OptimiserChain(WeightDecay(), OAdam(), ClipGrad(1)),
  # Not the default:
  RMSProp(centred = true), AdamW(couple=false),
]

# Rules which accept only matrices, used where every parameter is a matrix:
MATRIX_RULES = [Muon(), OptimiserChain(ClipNorm(), Muon(nesterov = false))]

# Rules which require second-order information (e.g. Hessian diagonal / HVP):
SECOND_ORDER_RULES = [
  AdaHessian(),
  OptimiserChain(ClipNorm(), AdaHessian()),
]

# Utils for testing second-order rules in the main testset
is_second_order(o) = o isa AdaHessian
is_second_order(o::OptimiserChain) = any(is_second_order, o.opts)

name(o) = typeof(o).name.name  # just for printing testset headings
name(o::OptimiserChain) = join(name.(o.opts), " → ")
name(o::RMSProp) = o.centred ? "RMSProp(centred = true)" : :RMSProp

LOG = Dict()  # for debugging these testsets, this makes it easy to plot each optimiser's loss

loggradient(o) = (f, xs...) -> begin
  y, dxs = Zygote.withgradient(f, xs...)
  push!(get!(() -> Float32[], LOG, name(o)), y)
  dxs  # save the loss, return the gradient
end

loghvp(o; rng = Random.default_rng()) = (f, model) -> begin
  y, dxs = Zygote.withgradient(f, model)
  push!(get!(() -> Float32[], LOG, name(o)), y)
  flat, re = Optimisers.destructure(model)
  R = real(eltype(flat))
  z = rand(rng, (R(-1), R(1)), length(flat))
  Hz = ForwardDiff.derivative(
    t -> Zygote.gradient(p -> f(re(p)), flat .+ t .* z)[1],
    zero(R),
  )
  dxs[1], re(Hz)
end

# For gradient-based testsets:
function step_args(o, f, x)
  if is_second_order(o)
    return loghvp(o)(f, x)          # returns (g, h)
  else
    return loggradient(o)(f, x)     # returns (g,)
  end
end

# For synthetic/array testsets
dummy_args(o, g) = is_second_order(o) ? (g, g) : (g,)

@testset "independence" begin
  empty!(LOG)
  @testset "$(name(o))" for o in [RULES; MATRIX_RULES; SECOND_ORDER_RULES]
    w = randn(10, 10)
    w′ = randn(10, 10)
    iloss(x, w, w′) = mean((w*x .- w′*x) .^ 2)
    @test iloss(rand(10, 10), w, w′) > 1
    st = Optimisers.setup(o, w)
    for t = 1:10^5
      x = rand(10, 20)
      args = step_args(o, w -> iloss(x, w, w′), w)
      st, w = Optimisers.update!(st, w, args...)
    end
    @test iloss(rand(10, 10), w, w′) < 0.01
  end
end

@testset "simple sum" begin
  empty!(LOG)
  @testset "$(name(o))" for o in [RULES; MATRIX_RULES; SECOND_ORDER_RULES]
    m = shuffle!(reshape(1:64, 8, 8) .+ 0.0)
    s = Optimisers.setup(o, m)
    for _ in 1:10^5
      args = step_args(o, x -> sum(abs2, x + x'), m)
      s, m = Optimisers.update!(s, m, args...)
    end
    @test sum(m) < sum(1:64)
    if sum(m) < 1
      @test sum(m) < 1
    else
      @show name(o) sum(m)/sum(1:64)
      @test_broken sum(m) < 1
    end
  end
end

@testset "original" begin
  empty!(LOG)
  @testset "$(name(o))" for o in [RULES; MATRIX_RULES; SECOND_ORDER_RULES]
    w′ = (α = rand(3, 3), β = rand(3, 3))
    w = (α = 5rand(3, 3), β = rand(3, 3))
    st = Optimisers.setup(o, w)
    loss(x, y) = mean((x.α .* x.β .- y.α .* y.β) .^ 2)
    @test loss(w, w′) > 1
    for i = 1:10^4
      args = step_args(o, x -> loss(x, w′), w)
      st, w = Optimisers.update(st, w, args...)
    end
    @test loss(w, w′) < 0.001
  end
end

@testset "StaticArrays" begin
  empty!(LOG)
  @testset "$(name(o))" for o in [RULES; SECOND_ORDER_RULES]
    W1 = @SMatrix randn(10, 10)
    b1 = @SVector randn(10)
    W2 = @SMatrix randn(10, 10)
    model = (; W1, b1, W2, tanh)
    s_loss(m, x, y) = sum(abs2, m.W2 * (m.tanh).(m.W1*x .+ m.b1) .- y)
    # x = @SMatrix randn(10, 10)
    # y = @SMatrix randn(10, 10)  # gives an error from sum(; dims=())
    x = @SVector randn(10)
    y = @SVector randn(10)
    @test s_loss(model, x, y) > 10
    state = Optimisers.setup(o, model)
    for t = 1:10^3
      args = step_args(o, m -> s_loss(m, x, y), model)
      state, model = Optimisers.update!(state, model, args...)
    end
    if o isa Descent
      @show name(o) s_loss(model, x, y)
      @test_broken s_loss(model, x, y) < 1
    else
      @test s_loss(model, x, y) < 1
    end
  end
end

@testset "element types" begin
  @testset "$(name(o))" for o in [RULES; SECOND_ORDER_RULES]
    marray = (Float32[1,2], Float64[3,4], Float16[5,6])
    types = map(eltype, marray)

    # This is a weak test, as it copies & then does `update!`
    uparray = Optimisers.update(Optimisers.setup(o, marray), marray, dummy_args(o, marray)...)[2]
    @test map(eltype, uparray) == types

    # Static version is truly out-of-place:
    mstatic = (SA{Float32}[1,2], SA{Float64}[3,4]) # , SA{Float16}[5,6])  with Float16, all fail
    upstatic = Optimisers.update(Optimisers.setup(o, mstatic), mstatic, dummy_args(o, mstatic)...)[2]
    @test map(eltype, upstatic) == types[1:2]
    @test upstatic[1] isa SVector

    # With ordinary Array gradient, what happens? Not so important!
    upstatic2 = Optimisers.update(Optimisers.setup(o, mstatic), mstatic, dummy_args(o, marray[1:2])...)[2]
    # @test map(eltype, upstatic2) == types[1:2]  # same information
    if upstatic2[1] isa SVector
      @test upstatic2[1] isa SVector
    else
      @test_broken upstatic2[1] isa SVector
    end
  end
end

@testset "gradient types" begin
  @testset "$(name(o))" for o in [RULES; MATRIX_RULES; SECOND_ORDER_RULES]
    x = (a = ones(2,2), b = transpose(ones(2,2)))
    s = Optimisers.setup(o, x)

    g1 = (a = [1 2; 3 4], b = nothing)
    _, x1 = Optimisers.update(s, x, dummy_args(o, g1)...)
    @test x1.a != ones(2,2)
    @test x1.b == ones(2,2)

    gfill = (a = Zygote.Fill(2.0,2,2), b = Zygote.Fill(true,2,2))
    _, xfill = Optimisers.update(s, x, dummy_args(o, gfill)...)
    @test xfill.a != ones(2,2)
    @test xfill.b != ones(2,2)

    bc = Optimisers.@lazy 1 + log([2 3; 4 5]) / 6
    gbc = (a = bc, b = bc)
    _, xbc = Optimisers.update(s, x, dummy_args(o, gbc)...)
    @test xbc.a != ones(2,2)
    @test xbc.b != ones(2,2)

    th = ChainRulesCore.@thunk @. 1 + log([2 3; 4 5]) / 6
    gth = (a = bc, b = bc)
    _, xth = Optimisers.update(s, x, dummy_args(o, gth)...)
    @test xth.a != ones(2,2)
    @test xth.b != ones(2,2)
  end
end

@testset "mutation check" begin
  # If @lazy captures a matrix which is later mutated, the results won't agree here:
  @testset "$(name(o))" for o in [RULES; SECOND_ORDER_RULES]
    model = Float64.(rand(Int8, 8))
    s_model = SVector{8}(model)
    grads = [Float64.(rand(Int8, 8)) for t in 1:13]
    s_grads = [SVector{8}(x) for x in grads]
    state = Optimisers.setup(o, model)
    s_state = Optimisers.setup(o, s_model)
    for t in 1:13
      state, model = Optimisers.update!(state, model, dummy_args(o, grads[t])...)
      s_state, s_model = Optimisers.update!(s_state, s_model, dummy_args(o, s_grads[t])...)
    end
    @test model == s_model
  end
end

@testset "with complex numbers: Flux#1776" begin
  empty!(LOG)
  @testset "$(name(opt))" for opt in [
              # The Flux PR had 1e-2 for all. But AdaDelta(ρ) needs ρ≈0.9 not small. And it helps to make ε not too small too:
              Adam(1e-2), RMSProp(1e-2), RMSProp(1e-2, centred = true), RAdam(1e-2), OAdam(1e-2), AdaGrad(1e-2), AdaDelta(0.9, 1e-5), NAdam(1e-2), AdaBelief(1e-2),
              # These weren't in Flux PR:
              Descent(1e-2), Momentum(1e-2), Nesterov(1e-2), AdamW(1e-2), AdaMax(1e-2), AMSGrad(1e-2),
              # Adafactor steps are relative to rms(w), so starting at w = 0 they need a larger ϵ₂ and η:
              Adafactor(1.0; epsilon = (nothing, 0.1)),
              AdaHessian(1e-2),
              ]
    # Our "model" is just a complex number
    model = (w = zeros(ComplexF64, 1),)

    # Our model attempts to learn `f(x) = conj(x)` where `f(x) = w*x`
    function loss(m)
      # Deterministic training data is the best training data
      x = ones(1, 1) + 1im*ones(1, 1)
      # Manually implement `mse()` to allow demonstration of brokenness
      # on older Flux builds that don't have a fixed `mse()`
      return sum(abs2.(m.w * x .- conj(x)))
    end
    @test loss(model) ≈ 2.0

    state = Optimisers.setup(opt, model)

    # Train for 10 iterations, enforcing that loss is monotonically decreasing
    last_loss = Inf
    for idx in 1:10
      args = step_args(opt, loss, model)
      state, model = Optimisers.update!(state, model, args...)
      opt isa Union{Momentum, Nesterov} && idx > 8 && continue  # these are very flat at the end
      @test loss(model) < last_loss
      last_loss = loss(model)
    end
    @test loss(model) < 1.9

    # Repeat with StaticArrays
    static_model = (w = SA[0.0 + 0im],)
    static_state = Optimisers.setup(opt, static_model)
    function static_loss(m)
      x = hcat(SA[1.0 + im])
      sum(abs2.(m.w * x .- conj(x)))
    end
    last_loss = Inf
    for idx in 1:10
      args = step_args(opt, static_loss, static_model)
      static_state, static_model = Optimisers.update!(static_state, static_model, args...)
      opt isa Union{Momentum, Nesterov} && idx > 8 && continue
      @test static_loss(static_model) < last_loss
      last_loss = static_loss(static_model)
    end
    @test static_loss(static_model) < 1.9 
  end
end

@testset "AccumGrad" begin
  x0 = rand(5)
  x = copy(x0)
  lr = 0.01
  tree = Optimisers.setup(OptimiserChain(AccumGrad(3), Descent(lr)), x)

  g1 = rand(5)
  tree, x1 = Optimisers.update(tree, x, g1)
  @test x1 ≈ x
  @test x1 ≈ x0 
  g2 = rand(5)
  tree, x2 = Optimisers.update(tree, x1, g2)
  @test x2 ≈ x
  @test x2 ≈ x0 
  g3 = rand(5)
  tree, x3 = Optimisers.update(tree, x2, g3)
  @test x3 ≈ x0 .- lr .* (g1 .+ g2 .+ g3) ./ 3
  g4 = rand(5)
  
  tree, x4 = Optimisers.update(tree, x3, g4)
  @test x4 ≈ x3
end

@testset "Lion matches the paper" begin
  # https://github.com/FluxML/Optimisers.jl/issues/245
  # Algorithm 2 of https://arxiv.org/abs/2302.06675, without weight decay
  function lion_ref(x, grads; η, β)
    x, m = copy(x), zero(x)
    for g in grads
      c = @. β[1] * m + (1 - β[1]) * g
      @. x -= η * sign(c)
      @. m = β[2] * m + (1 - β[2]) * g
    end
    x, m
  end
  x0 = randn(5)
  # A run of positive gradients, then small negative ones: the momentum should
  # keep the step going in the original direction for a while.
  grads = [[fill(1.0, 5) .+ 0.1 .* rand(5) for _ in 1:30]; [fill(-0.05, 5) for _ in 1:10]]
  for β in [(0.9, 0.99), (0.95, 0.98), (0.9, 0.999)]
    st = Optimisers.setup(Lion(0.01, β), x0)
    x = x0
    for g in grads
      st, x = Optimisers.update(st, x, g)
    end
    xref, mref = lion_ref(x0, grads; η = 0.01, β)
    @test x ≈ xref
    @test st.state ≈ mref
  end
  st = Optimisers.setup(Lion(0.1, (0.9, 0.99)), [0.0])
  st, _ = Optimisers.update(st, [0.0], [1.0])
  @test st.state ≈ [0.01]
end

@testset "NAdam matches a reference implementation" begin
  # https://github.com/FluxML/Optimisers.jl/issues/280
  # Dozat's NAdam with constant momentum μ = β[1] as in optax (not the paper's μ schedule),
  # and the second moment estimate v / (1 - β[2]^t) of Adam and of PyTorch's NAdam
  function nadam_ref(x, grads; η, β, ϵ)
    x, m, v = copy(x), zero(x), zero(x)
    for (t, g) in enumerate(grads)
      @. m = β[1] * m + (1 - β[1]) * g
      @. v = β[2] * v + (1 - β[2]) * g^2
      m̂ = @. β[1] * m / (1 - β[1]^(t + 1)) + (1 - β[1]) * g / (1 - β[1]^t)
      v̂ = @. v / (1 - β[2]^t)
      @. x -= η * m̂ / (sqrt(v̂) + ϵ)
    end
    x
  end
  x0 = randn(5)
  grads = [randn(5) for _ in 1:20]
  for β in [(0.9, 0.999), (0.9, 0.9), (0.5, 0.8)]
    st = Optimisers.setup(NAdam(0.01, β), x0)
    x = x0
    for g in grads
      st, x = Optimisers.update(st, x, g)
    end
    @test x ≈ nadam_ref(x0, grads; η = 0.01, β, ϵ = 1e-8)
  end
end

@testset "Float16 epsilon" begin
  # issue https://github.com/FluxML/Optimisers.jl/issues/167
  x = Float16[0.579, -0.729, 0.5493]
  δx = Float16[-0.001497, 0.0001875, -0.013176]

  os = Optimisers.setup(Adam(1e-4), x);
  os, x = Optimisers.update(os, x, δx)
  @test x ≈ Float16[1.835, -0.886, 0.5493] rtol=1e-3

  # zero-gradient entries must not become NaN, for every rule with an epsilon
  @testset "zero gradient, $(name(o))" for o in (Adam(1e-3), AdamW(1e-3), AdamW(1e-3, (0.9, 0.999), 0.01), AdamW(couple=false))
    x = Float16[1, 2, 3]
    os = Optimisers.setup(o, x)
    os, x′ = Optimisers.update(os, x, Float16[0, 0.5, 0])
    @test all(isfinite, x′)
    @test x′[1] ≈ x[1] atol=0.1
  end
end

@testset "BFloat16" begin
  # issue https://github.com/FluxML/Optimisers.jl/issues/215: BFloat16(0.999) == 1
  @test Optimisers.opmath(BFloat16) == Optimisers.opmath(Float16) == Float32
  @test Optimisers.opmath(Float64) == Float64
  @test Optimisers.opmath(ComplexF16) == ComplexF32

  # Starting from zero, the parameters' rounding is relative to the update itself.
  gs = [randn(Float32, 100) .* 1f-2 for _ in 1:20]
  @testset "same as Float64, $(name(o))" for o in RULES
    s64, x64 = Optimisers.setup(o, zeros(100)), zeros(100)
    s16, x16 = Optimisers.setup(o, zeros(BFloat16, 100)), zeros(BFloat16, 100)
    for g in gs
      s64, x64 = Optimisers.update(s64, x64, Float64.(g))
      s16, x16 = Optimisers.update(s16, x16, BFloat16.(g))
    end
    @test x16 isa Vector{BFloat16}
    @test Float64.(x16) ≈ x64 rtol=0.05
  end

  @testset "states keep the parameter eltype" begin
    st = Optimisers.setup(Adam(), zeros(BFloat16, 2))
    st, _ = Optimisers.update(st, zeros(BFloat16, 2), BFloat16[1, -1])
    @test st.state[1] isa Vector{BFloat16}
    @test st.state[3] isa Tuple{Float32, Float32}

    # not writable, so `@..` returns a new state
    xs = SA{BFloat16}[0, 0]
    st, xs = Optimisers.update(Optimisers.setup(Adam(), xs), xs, SA{BFloat16}[1, -1])
    @test xs isa SVector{2, BFloat16}
    @test st.state[1] isa SVector{2, BFloat16}
    @test st.state[2] isa SVector{2, BFloat16}
  end
end

@testset "show" begin
  # The rules whose `show` spells out its own field list, which can drift from the fields.
  # Those from the `@def` macro are generated from the names, so cannot.
  @test sprint(show, Descent()) == "Descent(0.1f0)"
  @test sprint(show, RMSProp()) == "RMSProp(eta=0.001, rho=0.9, epsilon=1.0e-8, centred=false)"
  @test sprint(show, RMSProp(centred = true)) ==
    "RMSProp(eta=0.001, rho=0.9, epsilon=1.0e-8, centred=true)"
  @test sprint(show, AdamW()) ==
    "AdamW(eta=0.001, beta=(0.9, 0.999), lambda=0.0, epsilon=1.0e-8, couple=true)"
  @test sprint(show, Adafactor()) ==
    "Adafactor(eta=0.01, beta2_decay=-0.8, epsilon=(nothing, 0.001), d=1.0, lambda=0.0)"
  # Muon's own is checked alongside its constructors, below.
end

@testset "centred RMSProp with constant gradient" begin
  # `quad - abs2(lin)` can round to a small negative number
  x = [0f0]
  st = Optimisers.setup(RMSProp(1f-3, centred = true), x)
  for _ in 1:500
    st, x = Optimisers.update(st, x, [0.1f0])
  end
  @test all(isfinite, x)
end

@testset "AMSGrad starts from zero state" begin
  # issue https://github.com/FluxML/Optimisers.jl/issues/247
  function amsgrad_ref(x, grads; η=0.001, β=(0.9, 0.999), ϵ=1e-8)
    m = zero(x); v = zero(x); v̂ = zero(x); x = copy(x)
    for g in grads
      @. m = β[1] * m + (1 - β[1]) * g
      @. v = β[2] * v + (1 - β[2]) * g^2
      @. v̂ = max(v̂, v)
      @. x -= η * m / (sqrt(v̂) + ϵ)
    end
    x
  end

  x0 = [1.0, 1.0]
  @test Optimisers.setup(AMSGrad(), x0).state == (zeros(2), zeros(2), zeros(2))

  # zero gradient must not move the parameter
  s, x = Optimisers.setup(AMSGrad(), x0), x0
  for _ in 1:3
    s, x = Optimisers.update(s, x, zeros(2))
  end
  @test x == x0

  # first step with g = 1 is η(1-β1)/(√(1-β2)+ϵ), with no bias correction
  s, x = Optimisers.update(Optimisers.setup(AMSGrad(), x0), x0, ones(2))
  @test x ≈ x0 .- 3.1622766601686935e-3

  # small and decaying gradients match the reference update; in the latter,
  # v̂ stays above v after the first step, exercising the max
  grads_small = [fill(1e-6, 2) for _ in 1:3]
  grads_decay = [[1e-3, 1e-2], [1e-5, -1e-5], [0.0, 0.0], [1e-5, 1e-5]]
  for grads in (grads_small, grads_decay)
    s, x = Optimisers.setup(AMSGrad(), x0), x0
    for g in grads
      s, x = Optimisers.update(s, x, g)
    end
    @test x ≈ amsgrad_ref(x0, grads)
  end
  @test all(s.state[3] .> s.state[2])

  # state keeps the parameter eltype
  s32 = Optimisers.setup(AMSGrad(), Float32[1, 1])
  s32, x32 = Optimisers.update(s32, Float32[1, 1], Float32[0.5, -0.5])
  @test eltype(x32) == Float32
  @test all(t -> eltype(t) == Float32, s32.state)
end

@testset "MixedPrecision" begin
  x = rand(Float16, 2)
  opt_state = Optimisers.setup(MixedPrecision(Adam(1e-3)), x)
  @test opt_state.state[1] isa Vector{Float32}
  @test opt_state.state[2][1] isa Vector{Float32}
  g = rand(Float16, 2)
  new_state, new_x = Optimisers.update(opt_state, x, rand(Float16, 2))
  @test new_x == Float16.(new_state.state[1])
  @test new_x ≈ x .- 1e-3 .* g

  x = rand(Float16, 2)
  opt_state = Optimisers.setup(MixedPrecision(Float64, Adam(1e-3)), x)
  @test opt_state.state[1] isa Vector{Float64}
  @test opt_state.state[2][1] isa Vector{Float64}

  opt = MixedPrecision(Float64, Adam(1e-3))
  opt2 = Optimisers.adjust(opt, 2e-3)
  @test opt2.rule.eta == 2e-3
  @test opt2 isa MixedPrecision{Float64, <:Adam}

  @test_throws ArgumentError OptimiserChain(MixedPrecision(Adam()))

  @testset "MixedPrecision forwards the Hessian" begin
    x, g, Hz = Float16.(randn(4)), Float16.(randn(4)), Float16.(randn(4))
    st = Optimisers.setup(MixedPrecision(Float32, AdaHessian()), x)
    st, x′ = Optimisers.update(st, x, g, Hz)
    @test eltype(x′) == Float16
    @test all(isfinite, x′)
  end
end

@testset "Muon" begin
  @testset "constructors" begin
    @test Muon(0.1, 0.9, 0.01; epsilon = 1e-6, nesterov = false) ===
      Muon(eta = 0.1, mu = 0.9, lambda = 0.01, epsilon = 1e-6, nesterov = false)
    # The fourth field was once `nesterov`, so it must not be read as `epsilon`:
    @test_throws MethodError Muon(0.1, 0.9, 0.01, false)
    @test Optimisers.adjust(Muon(nesterov = false), 0.1) === Muon(0.1; nesterov = false)
    @test_throws DomainError Muon(-0.1)
    @test_throws DomainError Muon(0.02, 1)
    @test_throws TypeError Muon(nesterov = 1)
    @test Muon(ns_coefficients = [3, -4, 2], ns_steps = 3) === Muon(ns_coefficients = (3.0, -4.0, 2.0), ns_steps = 3)
    @test Optimisers.adjust(Muon(ns_steps = 3); ns_coefficients = (3, -4, 2)) === Muon(ns_coefficients = (3.0, -4.0, 2.0), ns_steps = 3)
    @test_throws ArgumentError Muon(ns_coefficients = (3.4445, -4.7750))
    @test_throws DomainError Muon(ns_steps = 0)
    @test_throws DomainError Muon(ns_steps = -1)
    @test_throws ArgumentError Muon(adjust_lr_fn = :bogus)
    @test_throws DomainError Muon(epsilon = -2.0)
    @test_throws DomainError Muon(epsilon = NaN)
    @test_throws DomainError Muon(epsilon = Inf)
    @test Muon(epsilon = 0).epsilon === 0.0
    @test_throws ArgumentError Muon(ns_coefficients = (1 + im, 0, 0))
    @test_throws ArgumentError Muon(ns_coefficients = (1, 0, "0"))
    @test_throws DomainError Muon(ns_coefficients = (1.0, NaN, 0.0))

    # `adjust` rebuilds field by field, skipping the keyword constructor, so it checks too:
    @test_throws ArgumentError Optimisers.adjust(Muon(); adjust_lr_fn = :bogus)
    @test_throws ArgumentError Optimisers.adjust(Muon(); ns_coefficients = (1.0, 2.0))
    @test_throws DomainError Optimisers.adjust(Muon(); ns_steps = 0)
    @test_throws DomainError Optimisers.adjust(Muon(); mu = 1.0)
    @test_throws DomainError Optimisers.adjust(Muon(); epsilon = -2.0)
    @test_throws ArgumentError Optimisers.adjust(Muon(); ns_coefficients = (1 + im, 0, 0))
    @test_throws DomainError Optimisers.adjust(Muon(); ns_coefficients = (1, Inf, 0))
    @test_throws TypeError Optimisers.adjust(Muon(); ns_steps = 3.0)
    @test_throws DomainError Optimisers.adjust(Muon(), -0.1)  # the positional `eta` path
    # Which covers `adjust!` on a tree, the filter and rule-type forms, and a wrapped Muon,
    # all of which reach those methods through `_adjust_rule`:
    @test_throws DomainError Optimisers.adjust!(Optimisers.setup(Muon(), rand(2, 2)), -0.1)
    @test_throws DomainError Optimisers.adjust!(Optimisers.setup(Muon(), rand(2, 2)), Muon; mu = 1.0)
    @test_throws DomainError Optimisers.adjust(OptimiserChain(ClipNorm(), Muon()); mu = 1.0)
    @test_throws DomainError Optimisers.adjust(MixedPrecision(Float64, Muon()); ns_steps = 0)
    # An unrecognised keyword is still silently ignored, as it is for every rule:
    @test Optimisers.adjust(Muon(); zeta = "this does nothing") === Muon()
    # Valid adjustments still go through, keeping the rule type so `adjust!` can store them:
    @test Optimisers.adjust(Muon(), 0.1) === Muon(0.1)
    @test Optimisers.adjust(Muon(); adjust_lr_fn = :match_rms_adamw) ===
      Muon(adjust_lr_fn = :match_rms_adamw)
    # ... including those which the constructor converts:
    st = Optimisers.setup(Muon(), rand(2, 2))
    Optimisers.adjust!(st; ns_coefficients = [3, -4, 2], ns_steps = Int32(3))
    @test st.rule === Muon(ns_coefficients = (3.0, -4.0, 2.0), ns_steps = 3)
    @test sprint(show, Muon()) == "Muon(eta=0.02, mu=0.95, lambda=0.0, epsilon=1.0e-7, " *
      "nesterov=true, adjust_lr_fn=:original, ns_coefficients=(3.4445, -4.775, 2.0315), ns_steps=5)"
  end

  @testset "scaling by shape" begin
    # The three variants of PyTorch's `adjust_lr_fn`, on square, tall and wide matrices.
    @test Optimisers._muon_lr_scale(:original, 1024, 1024) == 1
    @test Optimisers._muon_lr_scale(:original, 8, 2) ≈ 2
    @test Optimisers._muon_lr_scale(:original, 2, 8) == 1  # clamped at one
    @test Optimisers._muon_lr_scale(:spectral_unclamped, 2, 8) ≈ 0.5  # not clamped
    @test Optimisers._muon_lr_scale(:spectral_unclamped, 8, 2) ≈ 2  # agrees above one
    @test Optimisers._muon_lr_scale(:match_rms_adamw, 1024, 1024) ≈ 6.4
    @test Optimisers._muon_lr_scale(:match_rms_adamw, 2, 8) ≈ 0.2 * sqrt(8)
  end

  @testset "only matrices" begin
    @test_throws ArgumentError Optimisers.setup(Muon(), rand(3))
    @test_throws ArgumentError Optimisers.setup(Muon(), (w = rand(2, 2), k = rand(3, 3, 2, 4)))
    @test_throws ArgumentError Optimisers.apply!(Muon(), nothing, rand(3), rand(3))
  end

  # Each step of X ← a X + b (X X') X + c (X X')² X acts on every singular value of X
  # as σ ↦ a σ + b σ³ + c σ⁵, with Keller Jordan's coefficients by default:
  KELLER = (3.4445, -4.7750, 2.0315)
  function orthogonalise(G, (a, b, c) = KELLER, steps = 5, ϵ = 1e-7)
    F = svd(G)
    p(σ) = foldl((σ, _) -> a * σ + b * σ^3 + c * σ^5, 1:steps; init = σ)
    return F.U * Diagonal(p.(F.S ./ (norm(G) + ϵ))) * F.Vt
  end

  @testset "Newton-Schulz, $T, size $sz, $steps steps of $coef, eps $ϵ" for
      T in (Float64, ComplexF64), sz in ((6, 4), (4, 6), (5, 5)),
      (coef, steps) in ((KELLER, 5), (KELLER, 1), ((3, -4, 2), 3), ((3, -4, 2), 4), ((1.5, -0.5, 0.0), 7)),
      ϵ in (1e-7, 0.1)
    G = randn(T, sz)
    G0 = copy(G)
    O = Optimisers._newton_schulz(G, coef, steps, ϵ)
    @test G == G0
    @test O ≈ orthogonalise(G, coef, steps, ϵ)
    @test isequal(Optimisers._newton_schulz!(copy(G), coef, steps, ϵ), O)
  end

  @testset "zero and rank-one gradients, $T, size $sz, nesterov = $nesterov, $steps steps" for
      T in (Float32, Float64, ComplexF32, ComplexF64), sz in ((5, 3), (3, 5)),
      nesterov in (true, false), (coef, steps) in ((KELLER, 5), ((3, -4, 2), 4))
    rule = Muon(0.02, 0.9, 0.1; nesterov, ns_coefficients = coef, ns_steps = steps)
    x = randn(T, sz)
    # Zero gradient leaves momentum zero, so `norm(m)` is zero and weight decay still applies.
    st, x0 = Optimisers.update(Optimisers.setup(rule, x), x, zeros(T, sz))
    @test x0 ≈ (1 - T(0.02) * T(0.1)) .* x
    @test iszero(st.state)
    @test !any(isnan, x0) && !any(isnan, st.state)

    # Rank-one gradient has a single nonzero singular value.
    g = randn(T, sz[1]) * randn(T, sz[2])'
    g0 = copy(g)
    st, x1 = Optimisers.update(Optimisers.setup(rule, x), x, g)
    m_ref = T(0.1) .* g
    u_ref = nesterov ? T(0.9) .* m_ref .+ T(0.1) .* g : m_ref
    γ = real(T)(Optimisers._muon_lr_scale(:original, sz...))
    tol = real(T) == Float32 ? 2f-4 : 1e-11
    @test g == g0
    @test st.state ≈ m_ref rtol=tol
    @test x1 ≈ (1 - T(0.02) * T(0.1)) .* x .- T(0.02) .* γ .* orthogonalise(u_ref, coef, steps) rtol=tol
  end

  @testset "reference algorithm, $T, nesterov = $nesterov, size $sz, $steps steps of $coef, $fn" for
      T in (Float32, Float64, ComplexF32, ComplexF64),
      nesterov in (true, false), sz in ((6, 4), (4, 6)),
      (coef, steps) in ((KELLER, 5), ((3, -4, 2), 4)),
      fn in (:original, :match_rms_adamw, :spectral_unclamped)
    # Keller Jordan's `muon_update` and `Muon.step`. From zero momentum the first two
    # orthogonalised inputs are parallel with or without `nesterov`, so take three steps.
    # Note that γ multiplies only the orthogonalised update, never the weight decay.
    η, μ, λ = 0.02, 0.9, 0.1
    γ = real(T)(Optimisers._muon_lr_scale(fn, sz...))
    x = randn(T, sz)
    st = Optimisers.setup(
      Muon(η, μ, λ; nesterov, adjust_lr_fn = fn, ns_coefficients = coef, ns_steps = steps), x)
    x_ref, m = copy(x), zero(x)
    tol = real(T) == Float32 ? 5f-4 : 1e-11
    for _ in 1:3
      g = randn(T, sz)
      m = T(μ) * m + (1 - T(μ)) * g
      u = nesterov ? T(μ) * m + (1 - T(μ)) * g : m
      x_ref = (1 - T(η) * T(λ)) * x_ref - T(η) * γ * orthogonalise(u, coef, steps)
      st, x = Optimisers.update(st, x, g)
    end
    @test x ≈ x_ref rtol=tol
    @test st.state ≈ m rtol=tol
  end

  @testset "element type $T" for T in (Float16, BFloat16, Float32, Float64, ComplexF32, ComplexF64)
    x = T.(randn(Float32, 4, 3))
    g = T.(randn(Float32, 4, 3))
    st, x′ = Optimisers.update(Optimisers.setup(Muon(), x), x, g)
    @test x′ isa Matrix{T}
    @test st.state isa Matrix{T}
  end

  @testset "type stability, size $sz, steps $steps" for sz in ((8, 4), (4, 8)), steps in (4, 5)
    x = randn(Float32, sz)
    @inferred Optimisers._newton_schulz(x, KELLER, steps, 1e-7)
    @inferred Optimisers._newton_schulz!(copy(x), KELLER, steps, 1e-7)
    @inferred Optimisers.apply!(Muon(ns_steps = steps), zero(x), x, x)
    @inferred Optimisers.apply!(Muon(nesterov = false, ns_steps = steps), zero(x), x, x)
  end

  @testset "StaticArrays, size $sz, nesterov = $nesterov, steps = $steps" for
      sz in ((4, 3), (3, 4)), nesterov in (true, false), steps in (4, 5)
    # Like the "mutation check" above, but only up to rounding, as BLAS is not used.
    R, C = sz
    coef = steps == 4 ? (3.0, -4.0, 2.0) : KELLER
    rule = Muon(ns_coefficients = coef, ns_steps = steps, nesterov = nesterov)
    x = randn(R, C)
    xs = SMatrix{R, C}(x)
    st, sts = Optimisers.setup(rule, x), Optimisers.setup(rule, xs)
    for _ in 1:5
      g = randn(R, C)
      st, x = Optimisers.update!(st, x, g)
      sts, xs = Optimisers.update!(sts, xs, SMatrix{R, C}(g))
    end
    @test xs isa SMatrix{R, C, Float64}
    @test xs ≈ x

    # Mixed writable Matrix state with immutable SMatrix gradient falls back cleanly:
    m_mix, x_mix = zeros(Float32, R, C), ones(Float32, R, C)
    gs = @SMatrix ones(Float32, R, C)
    _, d_mix = Optimisers.apply!(rule, m_mix, x_mix, gs)
    @test copy(d_mix) ≈ copy(Optimisers.apply!(rule, zeros(Float32, R, C), x_mix, Matrix(gs))[2])
  end

  @testset "saved lazy updates, aliasing, and chaining" begin
    for nesterov in (true, false), steps in (4, 5)
      coef = steps == 4 ? (3.0, -4.0, 2.0) : KELLER
      rule = Muon(0.02, 0.9, 0.1; nesterov, ns_coefficients = coef, ns_steps = steps)
      x = randn(Float32, 6, 4)
      m = zeros(Float32, 6, 4)
      g1, g2 = randn(Float32, 6, 4), randn(Float32, 6, 4)

      # A saved lazy update remains valid across subsequent apply! calls that mutate `m`.
      _, d1 = Optimisers.apply!(rule, m, x, g1)
      saved = copy(d1)
      Optimisers.apply!(rule, m, x, g2)
      @test isequal(copy(d1), saved)

      # Aliasing: `dx === x` and `dx === mom`.
      x_sep, x_ali = copy(x), copy(x)
      st_sep = Optimisers.setup(rule, x_sep)
      st_ali = Optimisers.setup(rule, x_ali)
      _, x_sep = Optimisers.update!(st_sep, x_sep, copy(x))
      _, x_ali = Optimisers.update!(st_ali, x_ali, x_ali)
      @test isequal(x_ali, x_sep) && isequal(st_ali.state, st_sep.state)

      m_ali = copy(g1)
      m_sep = copy(g1)
      _, d_ali = Optimisers.apply!(rule, m_ali, x, m_ali)
      _, d_sep = Optimisers.apply!(rule, m_sep, x, copy(g1))
      @test isequal(m_ali, m_sep) && isequal(copy(d_ali), copy(d_sep))

      # Views and transposed inputs are not mutated when passed as borrowed state or gradient.
      parent_m = copy(g1)
      view_m = view(parent_m, :, :)
      m_out, d_view = Optimisers.apply!(rule, view_m, x, view(copy(g2), :, :))
      @test parent_m == g1
      @test copy(d_view) ≈ copy(Optimisers.apply!(rule, copy(g1), x, g2)[2])
      @test m_out ≈ 0.9f0 .* g1 .+ 0.1f0 .* g2

      # Tied weights and freeze!/thaw!.
      w = copy(x)
      tied = (a = w, b = transpose(w))
      st_tied = Optimisers.setup(rule, tied)
      gt = randn(Float32, 4, 6)
      _, tied2 = Optimisers.update(st_tied, tied, (a = g1, b = gt))
      _, w_ref = Optimisers.update(Optimisers.setup(rule, x), x, g1 .+ transpose(gt))
      @test tied2.b.parent === tied2.a
      @test tied2.a ≈ w_ref
      Optimisers.freeze!(st_tied.a)
      _, tied_frozen = Optimisers.update(st_tied, tied, (a = g1, b = gt))
      @test tied_frozen.a == w
      Optimisers.thaw!(st_tied)
      _, tied_thawed = Optimisers.update(st_tied, tied, (a = g1, b = gt))
      @test tied_thawed.a ≈ w_ref

      # Chaining before and after Muon, AccumGrad, and MixedPrecision.
      for chain in (
          OptimiserChain(ClipNorm(0.5), WeightDecay(0.05), rule),
          OptimiserChain(rule, ClipNorm(0.5)),
        )
        stc = Optimisers.setup(chain, copy(x))
        stc, xc = Optimisers.update(stc, copy(x), g1)
        @test all(isfinite, xc) && xc != x
      end

      st_acc = Optimisers.setup(OptimiserChain(AccumGrad(2), rule), copy(x))
      st_acc, x_acc1 = Optimisers.update(st_acc, copy(x), g1)
      @test x_acc1 == x
      st_acc, x_acc2 = Optimisers.update(st_acc, x_acc1, g2)
      _, x_mean = Optimisers.update(Optimisers.setup(rule, copy(x)), copy(x), (g1 .+ g2) ./ 2)
      @test x_acc2 ≈ x_mean

      x16, g16 = Float16.(x), Float16.(g1)
      st_mp, x16′ = Optimisers.update(Optimisers.setup(MixedPrecision(Float32, rule), x16), x16, g16)
      @test x16′ isa Matrix{Float16} && all(isfinite, x16′)

      # Reconstructed aliased views from `destructure(model; alias = true)`.
      flat, re = destructure((w = copy(x),); alias = true)
      m_alias = re(copy(flat))
      _, m_alias2 = Optimisers.update(Optimisers.setup(rule, m_alias), m_alias, (w = g1,))
      _, x_dense2 = Optimisers.update(Optimisers.setup(rule, copy(x)), copy(x), g1)
      @test m_alias2.w ≈ x_dense2
    end

    # Consuming the private Nesterov direction in place avoids an extra matrix allocation,
    # matching the allocation count of `nesterov = false`.
    for sz in ((64, 16), (16, 64)), steps in (4, 5)
      x = randn(Float32, sz)
      g = randn(Float32, sz)
      m_nest, m_plain = zero(x), zero(x)
      r_nest = Muon(nesterov = true, ns_steps = steps)
      r_plain = Muon(nesterov = false, ns_steps = steps)
      Optimisers.apply!(r_nest, m_nest, x, g)
      Optimisers.apply!(r_plain, m_plain, x, g)
      @test (@allocated Optimisers.apply!(r_nest, m_nest, x, g)) ==
            (@allocated Optimisers.apply!(r_plain, m_plain, x, g))
    end
  end
end

@testset "Adafactor" begin
  @testset "constructors" begin
    kw = (beta2_decay = -0.5, epsilon = (1e-30, 1e-3), d = 2.0, lambda = 0.01)
    @test Adafactor(0.1; kw...) === Adafactor(; eta = 0.1, kw...)
    @test Adafactor() === Adafactor(1e-2)
    @test Adafactor().epsilon === (nothing, 1e-3)  # `nothing` means eps of the type the step is computed in
    @test Adafactor(1; d = 2).eta === 1.0  # numbers become floats
    @test Adafactor(1; d = 2).d === 2.0

    @test_throws DomainError Adafactor(-0.1)
    @test_throws DomainError Adafactor(beta2_decay = 0)
    @test_throws DomainError Adafactor(beta2_decay = 0.8)
    @test_throws DomainError Adafactor(d = 0)
    @test_throws DomainError Adafactor(d = 0.5)  # PyTorch requires d ≥ 1
    @test_throws DomainError Adafactor(epsilon = (-1e-30, 1e-3))
    @test_throws DomainError Adafactor(epsilon = (NaN, 1e-3))
    @test_throws DomainError Adafactor(epsilon = (nothing, -1.0))
    @test_throws DomainError Adafactor(epsilon = (Inf, 1e-3))
    @test_throws DomainError Adafactor(epsilon = (nothing, Inf))
    @test_throws DomainError Adafactor(epsilon = (nothing, NaN))

    # `adjust` rebuilds the rule without the constructor, so it checks too:
    @test Optimisers.adjust(Adafactor(), 0.1) === Adafactor(0.1)
    @test Optimisers.adjust(Adafactor(); d = 2.0) === Adafactor(d = 2.0)
    @test_throws DomainError Optimisers.adjust(Adafactor(), -0.1)
    @test_throws DomainError Optimisers.adjust(Adafactor(); d = -1.0)
    @test_throws DomainError Optimisers.adjust(Adafactor(); beta2_decay = 0.5)
    @test_throws DomainError Optimisers.adjust(Adafactor(epsilon = (1e-30, 1e-3)); epsilon = (-1.0, 1e-3))
    @test_throws DomainError Optimisers.adjust!(Optimisers.setup(Adafactor(), rand(2, 2)); d = -1.0)

    # As documented, `adjust!` cannot change ϵ₁ from `nothing` to a number:
    @test_throws ArgumentError Optimisers.adjust!(Optimisers.setup(Adafactor(), rand(2, 2)); epsilon = (1e-30, 1e-3))
  end

  @testset "first step is exact for a rank-1 gradient, size $(size(dx))" for dx in (
      fill(randn()),                                              # 0-dim, full V̂
      randn(5),                                                   # full V̂
      randn(4) * randn(6)',                                       # factored
      cat(randn(3) * randn(4)', randn(3) * randn(4)'; dims = 3),  # factored, one factorisation per slice
    )
    # On the first step β₂ = 0, so V̂ comes from this gradient alone. When G ⊙ G has rank 1,
    # the row and column means rebuild it exactly, so U = G ./ |G| = sign.(G), rms(U) = 1 needs
    # no clipping, and the whole step is α .* sign.(G):
    x = randn(size(dx))
    st, x′ = Optimisers.update(Optimisers.setup(Adafactor(0.1), x), x, dx)
    α = max(1e-3, sqrt(sum(abs2, x) / length(x))) * 0.1
    @test x .- x′ ≈ α .* sign.(dx)
    @test st.state[end] === 2  # the step counter stays an Int
  end

  # Reference values from torch.optim.Adafactor 2.16 in Float64, with lr = 0.9, weight_decay = 0.1,
  # d = 1 and the other settings at their defaults. Over 3 steps this covers the β₂ schedule,
  # the moving averages, the switch from ρ = η to ρ = 1/√t, weight decay, and clipping, which is
  # active on every step for the matrix. The vector starts with rms(x) < ϵ₂, so ϵ₂ sets its step.
  @testset "matches PyTorch over 3 steps, $name" for (name, x, grads, want) in (
      ("matrix", [0.5 -1.0; 2.0 0.25; -0.75 1.5],
        [[0.1 -0.2; 0.3 0.05; -0.1 0.4], [0.4 -1.0; 1.4 0.2; 0.0 1.8], [0.9 -2.1; 3.0 0.45; -0.3 3.9]],
        [[-0.3198524160951565 0.2321754364835435; 0.11095152116637734 0.017563979525230377; -0.26227727658646466 0.1261367982720072],
         [-0.38347170168063693 0.37413280432613333; -0.14506639301532198 -0.008793853586284404; -0.23867232169368285 -0.06002682088724272],
         [-0.44485135533120534 0.4985247463869645; -0.37312168633748405 -0.033551871124288424; -0.19846186397725707 -0.2266341211179432]]),
      ("vector", [1e-4, -2e-4, 3e-4],
        [[0.1, -0.2, 0.3], [0.5, 0.1, -0.9], [-2.0, 1.5, 0.4]],
        [[-0.000809, 0.000718, -0.000627],
         [-0.0015598504203559976, 0.0002336183361352762, 0.00023278773942154768],
         [-0.0007499571327845881, -0.0004692753019311196, -8.280999530323462e-5]]),
    )
    st = Optimisers.setup(Adafactor(0.9; lambda = 0.1, d = 1.0), x)
    for (g, x_torch) in zip(grads, want)
      st, x = Optimisers.update(st, x, g)
      @test x ≈ x_torch rtol=1e-12
    end
  end

  @testset "low precision, $T" for T in (Float16, BFloat16)
    # The state and the arithmetic are Float32:
    st = Optimisers.setup(Adafactor(), ones(T, 4, 3))
    @test eltype(st.state[1]) == eltype(st.state[2]) == Float32

    # A Float16 gradient above 256 squares to Inf in Float16, which made the factored path NaN,
    # and the vector path take no step at all:
    @testset "size $sz" for sz in ((4,), (4, 3))
      x = ones(T, sz)
      _, x′ = Optimisers.update(Optimisers.setup(Adafactor(), x), x, fill(T(300), sz))
      @test all(isfinite, x′)
      @test all(<(1), x′)
    end

    # Summing a million squares in BFloat16 gave an rms of 0.91 instead of 1:
    x = T.(randn(Random.MersenneTwister(0), Float32, 10^6))
    @test only(Optimisers._rms(x)) ≈ sqrt(sum(abs2, Float64.(x)) / length(x)) rtol=1e-4
  end

  @testset "StaticArrays keep a static state" begin
    for x in (@SVector(randn(3)), @SMatrix(randn(3, 4)))
      st = Optimisers.setup(Adafactor(), x)
      @test all(s -> s isa SArray, Base.front(st.state))
      _, x′ = Optimisers.update(st, x, x)
      @test x′ isa SArray
    end
  end
end

@testset "AdaHessian" begin
  @testset "constructors" begin
    kw = (beta = (0.8, 0.99), epsilon = 1e-6, k = 0.5, lambda = 0.01)
    @test AdaHessian(0.1; kw...) == AdaHessian(; eta = 0.1, kw...)
    @test AdaHessian().eta == 0.15  # the authors' default
    @test Optimisers.adjust(AdaHessian(), 0.3).eta == 0.3
    @test Optimisers.adjust(AdaHessian(); k = 0.5).k == 0.5
    @test_throws DomainError AdaHessian(-0.1)
    @test_throws DomainError AdaHessian(beta = (0.9, 1.0))
    @test_throws DomainError AdaHessian(epsilon = -1)
    @test_throws DomainError AdaHessian(k = 2)
    @test_throws DomainError Optimisers.adjust(AdaHessian(); k = -1)
    @test_throws ArgumentError AdaHessian(beta = (0.9, 0.99, 0.9))
    @test sprint(show, AdaHessian()) ==
      "AdaHessian(eta=0.15, beta=(0.9, 0.999), epsilon=0.0001, k=1.0, lambda=0.0)"
  end

  @testset "needs Hessian-vector products" begin
    x = randn(3)
    st = Optimisers.setup(AdaHessian(), x)
    @test_throws ArgumentError Optimisers.update(st, x, x)
    # A leaf of `nothing` is an error too, as a zero Hessian gives steps of η * m̂ / ϵ:
    m = (a = randn(3), b = randn(2))
    st = Optimisers.setup(AdaHessian(), m)
    @test_throws ArgumentError Optimisers.update(st, m, m, (a = m.a, b = nothing))
    # Zeros can be passed explicitly:
    _, m′ = Optimisers.update(st, m, m, (a = m.a, b = zero(m.b)))
    @test m.b .- m′.b ≈ 0.15 .* m.b ./ 1e-4
    # A parameter without a gradient takes no step, and needs no Hessian:
    _, m′ = Optimisers.update(st, m, (a = m.a, b = nothing), (a = m.a, b = nothing))
    @test m′.b == m.b
    # A parameter without a gradient takes no step, even when an HVP is present:
    _, m′ = Optimisers.update(st, m, (a = m.a, b = nothing), (a = m.a, b = randn(2)))
    @test m′.b == m.b
  end

  @testset "a convolutional kernel of size $sz keeps a small second moment" for (sz, dims) in (
      ((3, 3, 2, 4), (1, 2)),  # Conv
      ((5, 2, 4), 1),          # Conv1D, which torch_optimizer does not accept
    )
    x = randn(sz)
    st = Optimisers.setup(AdaHessian(), x)
    @test size(st.state[1]) == size(x)
    @test size(st.state[2]) == size(sum(x; dims))
    Hz = randn(size(x))
    st, _ = Optimisers.update(st, x, x, Hz)
    @test st.state[2] ≈ 0.001 .* mean(abs, Hz; dims) .^ 2
  end

  # Reference values from torch_optimizer.Adahessian 0.3 with torch 2.16 in Float64, for
  # lr = 0.1 and weight_decay = 0.05, over 3 steps. The loss sum(a .* x.^2 / 2 + c .* x.^4 / 12)
  # has a diagonal Hessian, so |H z| = a + c x² whatever the random z. PyTorch's conv kernel
  # (cout, cin, kh, kw) = (2, 1, 2, 2) is Julia's (kw, kh, cin, cout) = (2, 2, 1, 2), in the
  # same memory order, and its spatial average covers the Hessian varying within the kernel.
  @testset "matches PyTorch over 3 steps, k = $k, $name" for (k, name, sz, want) in (
      (1.0, "vector", (3,), [-0.250305076849226, -1.2741401254986737, -0.3423773646364311]),
      (1.0, "matrix", (3, 2), [-0.250305076849226, -1.2741401254986737, -0.3423773646364311,
        1.0070547006174329, 0.8619856897302, -0.4666922419643689]),
      (1.0, "conv", (2, 2, 1, 2), [0.4874370465134195, -0.9423145514400222, -0.8905679574239559,
        0.44672191366003244, 1.1783518197248857, 0.1857487830277119, -1.0073729078882572,
        -0.6964065333123561]),
      (0.5, "vector", (3,), [-0.26852997347377694, -1.0950360128725076, -0.3282798250736719]),
      (0.5, "matrix", (3, 2), [-0.26852997347377694, -1.0950360128725076, -0.3282798250736719,
        0.8621367288686996, 0.7448860158247842, -0.403805604168093]),
      (0.5, "conv", (2, 2, 1, 2), [0.4680747876009725, -0.8511302272358344, -0.7863567359456564,
        0.4030002792766048, 0.9918433337120623, 0.15866023966105286, -0.7933524600594911,
        -0.5380584294022119]),
    )
    i = reshape(0.0:prod(sz)-1, sz)
    x = @. cos(1.3i + 0.3 * length(name)) * 1.5
    a, c = @.(0.5 + 0.25i), @.(1 + 0.5sin(i))
    st = Optimisers.setup(AdaHessian(0.1; lambda = 0.05, k), x)
    for _ in 1:3
      g = @. a * x + c * x^3 / 3
      z = rand((-1.0, 1.0), sz)
      st, x = Optimisers.update!(st, x, g, @. (a + c * x^2) * z)
    end
    @test vec(x) ≈ want rtol=1e-12
  end

  @testset "the docstring's example" begin
    model = (w = randn(3, 2), b = randn(3), k = randn(2, 2, 1, 2), σ = tanh)
    loss(m) = sum(abs2, m.w) * sum(m.b) / 2 + sum(m.w .* m.b) + sum(m.k .^ 4) / 12
    st = Optimisers.setup(AdaHessian(), model)

    flat, re = destructure(model)
    z = rand((-1, 1), length(flat))
    Hz = ForwardDiff.derivative(t -> Zygote.gradient(p -> loss(re(p)), flat .+ t .* z)[1], 0.0)
    H = Zygote.hessian(p -> loss(re(p)), flat)
    @test Hz ≈ H * z
    grad = Zygote.gradient(loss, model)[1]
    st, model′ = Optimisers.update(st, model, grad, re(Hz))
    @test model′.σ === tanh
    @test model′.k != model.k
    @test size(st.k.state[2]) == (1, 1, 1, 2)
  end

  @testset "in a chain, the Hessian is passed on" begin
    x, g, Hz = randn(4), [30.0, -40.0, 0.0, 0.0], randn(4)  # norm(g) = 50, so ClipNorm acts
    _, x1 = Optimisers.update(Optimisers.setup(OptimiserChain(ClipNorm(1.0), AdaHessian()), x), x, g, Hz)
    _, x2 = Optimisers.update(Optimisers.setup(AdaHessian(), x), x, g ./ 50, Hz)
    @test x1 ≈ x2
  end
end
