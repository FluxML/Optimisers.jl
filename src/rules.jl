@deprecate ADAM Adam
@deprecate NADAM NAdam
@deprecate ADAMW AdamW
@deprecate RADAM RAdam
@deprecate OADAM OAdam
@deprecate ADAGrad AdaGrad
@deprecate ADADelta AdaDelta

"""
    Descent(η = 1f-1)
    Descent(; [eta])

Classic gradient descent optimiser with learning rate `η`.
For each parameter `p` and its gradient `dp`, this runs `p -= η*dp`.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
"""
struct Descent{T} <: AbstractRule
  eta::T
end

Descent(; eta = 1f-1) = Descent(eta)

init(o::Descent, x::AbstractArray) = nothing

function apply!(o::Descent, state, x, dx)
  η = ofeltype(x, o.eta)

  return state, @lazy dx * η  # @lazy creates a Broadcasted, will later fuse with x .= x .- dx
end

function Base.show(io::IO, o::Descent)
  print(io, "Descent(")
  show(io, o.eta)
  print(io, ")")
end

"""
    Momentum(η = 0.01, ρ = 0.9)
    Momentum(; [eta, rho])

Gradient descent optimizer with learning rate `η` and momentum `ρ`.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Momentum (`ρ == rho`): Controls the acceleration of gradient descent in the
                  prominent direction, in effect dampening oscillations.
"""
@def struct Momentum <: AbstractRule
  eta = 0.01  # Macro @def uses 0.01 as default value, and Float64 as the type
  rho = 0.9
end

init(o::Momentum, x::AbstractArray) = zero(x)

function apply!(o::Momentum, mvel, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, ρ = S(o.eta), S(o.rho)
  @.. mvel = ρ * mvel + η * dx  # Macro @.. broadcasts into mvel if it can, else @. of rhs.

  return mvel, mvel
end

"""
    Nesterov(η = 0.001, ρ = 0.9)
    Nesterov(; [eta, rho])


Gradient descent optimizer with learning rate `η` and Nesterov momentum `ρ`.

# Parameters
- Learning rate (`η`): Amount by which gradients are discounted before updating
                       the weights.
- Nesterov momentum (`ρ`): Controls the acceleration of gradient descent in the
                           prominent direction, in effect dampening oscillations.
"""
@def struct Nesterov <: AbstractRule
  eta = 0.001
  rho = 0.9
end

init(o::Nesterov, x::AbstractArray) = zero(x)

function apply!(o::Nesterov, vel, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, ρ = S(o.eta), S(o.rho)

  newdx = @. - ρ^2 * vel + (1+ρ) * η * dx  # Cannot be lazy as this needs the old velocity
  @.. vel = ρ * vel - η * dx

  return vel, newdx
end

"""
    RMSProp(η = 0.001, ρ = 0.9, ϵ = 1e-8; centred = false)
    RMSProp(; [eta, rho, epsilon, centred])

Optimizer using the
[RMSProp](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)
algorithm. Often a good choice for recurrent networks. Parameters other than learning rate
generally don't need tuning.

[Centred RMSProp](http://arxiv.org/abs/1308.08500) is a variant which normalises
gradients by an estimate their variance, instead of their second moment.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Momentum (`ρ == rho`): Controls the acceleration of gradient descent in the
                  prominent direction, in effect dampening oscillations.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
- Keyword `centred` (or `centered`): Indicates whether to use centred variant
                                     of the algorithm.
"""
struct RMSProp{Teta,Trho,Teps} <: AbstractRule
  eta::Teta
  rho::Trho
  epsilon::Teps
  centred::Bool
end

function RMSProp(η, ρ = 0.9, ϵ = 1e-8; centred::Bool = false, centered::Bool = false)
  η < 0 && throw(DomainError(η, "the learning rate cannot be negative"))
  return RMSProp(float(η), float(ρ), float(ϵ), centred | centered)
end
RMSProp(; eta = 0.001, rho = 0.9, epsilon = 1e-8, kw...) = RMSProp(eta, rho, epsilon; kw...)

init(o::RMSProp, x::AbstractArray) = (zero(x), o.centred ? zero(x) : false)

function apply!(o::RMSProp, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, ρ, ϵ = S(o.eta), S(o.rho), _eps(T, o.epsilon)
  quad, lin = state

  @.. quad = ρ * quad + (1 - ρ) * abs2(dx)
  if o.centred
    @.. lin = ρ * lin + (1 - ρ) * dx
    dx′ = @lazy dx * η / (sqrt(max(real(quad) - abs2(lin), 0)) + ϵ)  # rounding can make the difference slightly negative
  else
    # `lin` is a `false` placeholder, and Reactant cannot trace `abs2` of a `Bool`.
    dx′ = @lazy dx * η / (sqrt(quad) + ϵ)
  end

  return (quad, lin), dx′
end

function adjust(r::RMSProp; kw...)
  :centred in keys(kw) && throw(ArgumentError("adjust(::RMSProp; centred) is not allowed, as the variants store different states"))
  _adjust(r, NamedTuple(kw))  # that's why _adjust exists!
end

function Base.show(io::IO, o::RMSProp)
  print(io, "RMSProp(eta=$(o.eta), rho=$(o.rho), epsilon=$(o.epsilon), centred=$(o.centred))")
end


"""
    Rprop(η = 1e-3, ℓ = (0.5, 1.2), Γ = (1e-6, 50.0))
    Rprop(; [eta, ell, gamma])

Optimizer using the
[Rprop](https://ieeexplore.ieee.org/document/298623) algorithm. A full-batch
learning algorithm that depends only on the sign of the gradient.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.

- Scaling factors (`ℓ::Tuple == ell`): Multiplicative increase and decrease factors.

- Step sizes (`Γ::Tuple == gamma`): Mminimal and maximal allowed step sizes.
"""
@def struct Rprop <: AbstractRule
    eta =  1e-3
    ell = (0.5, 1.2)
    gamma = (1e-6, 50.0)
end

init(o::Rprop, x::AbstractArray) = (zero(x), onevalue(o.eta, x))

function apply!(o::Rprop, state, x::AbstractArray{T}, dx) where T
    ℓ, Γ = T.(o.ell), T.(o.gamma)
    g, η = state
  
    # Branch-free, so that array types which trace the broadcast (Reactant) work too.
    η = broadcast(g, η, dx) do g, η, dx
        ifelse(g * dx > 0, min(η * ℓ[2], Γ[2]), ifelse(g * dx < 0, max(η * ℓ[1], Γ[1]), η))
    end
    g = broadcast(g, dx) do g, dx
        ifelse(g * dx < 0, zero(g), oftype(g, dx))
    end
    dx′ = @lazy η * sign(g)

    return (g, η), dx′
end

"""
    Adam(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    Adam(; [eta, beta, epsilon])

[Adam](https://arxiv.org/abs/1412.6980) optimiser.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct Adam <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end

# Some backends need scalar state to reside alongside the parameter or the previous state.
_state_scalar(x, value) = value
_init_betas(x::AbstractArray{T}, β) where T = _state_scalar.(Ref(x), opmath(T).(β))
_next_betas(βt, β) = _state_scalar.(βt, βt .* β)

init(o::Adam, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta))

function apply!(o::Adam, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, vt, βt = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  dx′ = @lazy mt / (1 - βt[1]) / (sqrt(vt / (1 - βt[2])) + ϵ) * η

  return (mt, vt, _next_betas(βt, β)), dx′
end

"""
    Lion(η = 0.001, β = (0.9, 0.999))
    Lion(; [eta, beta])

[Lion](https://arxiv.org/abs/2302.06675) optimiser.

# Parameters
- Learning rate (`η == eta`): Magnitude by which gradients are updating the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
"""
@def struct Lion <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
end

init(o::Lion, x::AbstractArray) = zero(x)

function apply!(o::Lion, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β = S(o.eta), S.(o.beta)

  @.. state = β[2] * state + (1-β[2]) * dx

  # The paper writes the update in terms of the old momentum,
  # but easy to solve in terms of the current momentum instead:
  dx′ = @lazy η * sign((β[2]-β[1]) * dx + β[1] * state)

  return state, dx′
end

"""
    RAdam(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    RAdam(; [eta, beta, epsilon])

[Rectified Adam](https://arxiv.org/abs/1908.03265) optimizer.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct RAdam <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end

init(o::RAdam, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta), _state_scalar(x, 1))

function apply!(o::RAdam, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  ρ∞ = 2/(1-β[2]) - 1 |> real

  mt, vt, βt, t = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  ρ = ρ∞ - 2*t * βt[2] / (1 - βt[2]) |> real
  if ρ > 4
    r = sqrt((ρ - 4) * (ρ - 2) * ρ∞/((ρ∞ - 4) * (ρ∞ - 2) * ρ))
    dx′ = @lazy mt / (1 - βt[1]) / (sqrt(vt / (1 - βt[2])) + ϵ) * η * r
  else
    dx′ = @lazy mt / (1 - βt[1]) * η
  end

  return (mt, vt, _next_betas(βt, β), _state_scalar(t, t + 1)), dx′
end

"""
    AdaMax(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    AdaMax(; [eta, beta, epsilon])

[AdaMax](https://arxiv.org/abs/1412.6980) is a variant of Adam based on the ∞-norm.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct AdaMax <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end

init(o::AdaMax, x::AbstractArray) = (zero(x), zero(real.(x)), _init_betas(x, o.beta))

function apply!(o::AdaMax, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, ut, βt = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. ut = max(real(β[2]) * ut, abs(dx))
  dx′ = @lazy (η/(1 - βt[1])) * mt/(ut + ϵ)

  return (mt, ut, _next_betas(βt, β)), dx′
end

"""
    OAdam(η = 0.001, β = (0.5, 0.9), ϵ = 1e-8)
    OAdam(; [eta, beta, epsilon])

[OAdam](https://arxiv.org/abs/1711.00141) (Optimistic Adam)
is a variant of Adam adding an "optimistic" term suitable for adversarial training.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct OAdam <: AbstractRule
  eta = 0.001
  beta = (0.5, 0.9)
  epsilon = 1e-8
end

init(o::OAdam, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta), zero(x))

function apply!(o::OAdam, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, vt, βt, term = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  prev = copy(term)
  @.. term = η * mt / (1 - βt[1]) / (sqrt(vt / (1 - βt[2])) + ϵ)
  dx′ = @lazy 2 * term - prev

  return (mt, vt, _next_betas(βt, β), term), dx′
end

"""
    AdaGrad(η = 0.1, ϵ = 1e-8)
    AdaGrad(; [eta, epsilon])

[AdaGrad](http://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf) optimizer. It has
parameter specific learning rates based on how frequently it is updated.
Parameters don't need tuning.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct AdaGrad <: AbstractRule
  eta = 0.1
  epsilon = 1e-8
end

init(o::AdaGrad, x::AbstractArray) = onevalue(o.epsilon, x)

function apply!(o::AdaGrad, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, ϵ = S(o.eta), _eps(T, o.epsilon)
  acc = state

  @.. acc = acc + abs2(dx)
  dx′ = @lazy dx * η / (sqrt(acc) + ϵ)

  return acc, dx′
end

"""
    AdaDelta(ρ = 0.9, ϵ = 1e-8)
    AdaDelta(; [rho, epsilon])

[AdaDelta](https://arxiv.org/abs/1212.5701) is a version of AdaGrad adapting its learning
rate based on a window of past gradient updates.
Parameters don't need tuning.

# Parameters
- Rho (`ρ == rho`): Factor by which the gradient is decayed at each time step.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct AdaDelta <: AbstractRule
  rho = 0.9
  epsilon = 1e-8
end

init(o::AdaDelta, x::AbstractArray) = (zero(x), zero(x))

function apply!(o::AdaDelta, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  ρ, ϵ = S(o.rho), _eps(T, o.epsilon)
  acc, Δacc = state

  @.. acc = ρ * acc + (1 - ρ) * abs2(dx)
  # DON'T remove epsilon from numerator or even out of the square roots!
  dx′ = @. dx * sqrt(Δacc + ϵ) / sqrt(acc + ϵ)  # Cannot be lazy as this needs the old Δacc
  @.. Δacc = ρ * Δacc + (1 - ρ) * abs2(dx′)

  return (acc, Δacc), dx′
end

"""
    AMSGrad(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    AMSGrad(; [eta, beta, epsilon])

The [AMSGrad](https://openreview.net/forum?id=ryQu7f-RZ) version of the Adam
optimiser. Parameters don't need tuning.

As in Algorithm 2 of the paper, the moment estimates start from zero and
are not bias-corrected, unlike in [`Adam`](@ref).

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct AMSGrad <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end

init(o::AMSGrad, x::AbstractArray) = (zero(x), zero(real.(x)), zero(real.(x)))

function apply!(o::AMSGrad, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, vt, v̂t = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = real(β[2]) * vt + (1 - real(β[2])) * abs2(dx)
  @.. v̂t = max(v̂t, vt)
  dx′ = @lazy η * mt / (sqrt(v̂t) + ϵ)

  return (mt, vt, v̂t), dx′
end

"""
    NAdam(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    NAdam(; [eta, beta, epsilon])

[NAdam](https://openreview.net/forum?id=OM0jvwB8jIp57ZJjtNEZ) is a Nesterov variant of Adam,
also described in [this CS229 report](https://cs229.stanford.edu/proj2015/054_report.pdf).
Parameters don't need tuning.

The second moment estimate is bias-corrected as in [`Adam`](@ref), `v_t / (1 - β2^t)`,
unlike Algorithm 2 of the ICLR 2016 workshop paper linked above, which has an extra factor `β2`.
The momentum coefficient is the constant `μ = β1`, as in optax, rather than the schedule
`μ_t = β1 * (1 - 0.96^(t/250) / 2)` of the paper, which Keras and PyTorch use by default.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
"""
@def struct NAdam <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end

init(o::NAdam, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta))

function apply!(o::NAdam, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, vt, βt = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  dx′ = @lazy (β[1] * mt / (1 - β[1] * βt[1]) + (1 - β[1]) * dx / (1 - βt[1])) /
          (sqrt(vt / (1 - βt[2])) + ϵ) * η

  return (mt, vt, _next_betas(βt, β)), dx′
end

"""
    AdamW(η = 0.001, β = (0.9, 0.999), λ = 0, ϵ = 1e-8; couple = true)
    AdamW(; [eta, beta, lambda, epsilon, couple])

[AdamW](https://arxiv.org/abs/1711.05101) is a variant of Adam fixing (as in repairing) its
weight decay regularization.
Implemented as an [`OptimiserChain`](@ref) of [`Adam`](@ref) and [`WeightDecay`](@ref)`.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Weight decay (`λ == lambda`): Controls the strength of ``L_2`` regularisation.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (no need to change default)
- Keyword `couple`: If `true`, the weight decay is coupled with the learning rate, as in pytorch's AdamW.
                    This corresponds to an update of the form `x = x - η * (dx + λ * x)`, where `dx` is the
                    update from Adam with learning rate 1.
                    If `false`, the weight decay is decoupled from the learning rate, in the spirit of the original paper.
                    This corresponds to an update of the form `x = x - η * dx - λ * x`.
                    Default is `true`.

!!! warning "Breaking change in v0.4"
    With version 0.4 the default update rule for AdamW has changed to match the pytorch implementation.
    The previous rule, which is closer to the original paper, can be obtained by setting `AdamW(..., couple=false)`.
    See [this issue](https://github.com/FluxML/Flux.jl/issues/2433) for more details.
"""
struct AdamW{Teta,Tbeta<:Tuple,Tlambda,Teps} <: AbstractRule
  eta::Teta
  beta::Tbeta
  lambda::Tlambda
  epsilon::Teps
  couple::Bool
end

function AdamW(η, β = (0.9, 0.999), λ = 0.0, ϵ = 1e-8; couple::Bool = true)
  η < 0 && throw(DomainError(η, "the learning rate cannot be negative"))
  return AdamW(float(η), β, float(λ), float(ϵ), couple)
end

AdamW(; eta = 0.001, beta = (0.9, 0.999), lambda= 0.0,  epsilon = 1e-8, kw...) =
  AdamW(eta, beta, lambda, epsilon; kw...)

init(o::AdamW, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta))

function apply!(o::AdamW, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ, λ = S(o.eta), S.(o.beta), _eps(T, o.epsilon), S(o.lambda)
  mt, vt, βt = state

  # standard Adam update with learning rate eta=1
  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  dx′ = @lazy mt / (1 - βt[1]) / (sqrt(vt / (1 - βt[2])) + ϵ)

  # apply learning rate and weight decay
  if o.couple
    dx′′ = @lazy η * (dx′ + λ * x)
  else
    dx′′ = @lazy η * dx′ + λ * x
  end

  return (mt, vt, _next_betas(βt, β)), dx′′
end

function Base.show(io::IO, o::AdamW)
  print(io, "AdamW(eta=$(o.eta), beta=$(o.beta), lambda=$(o.lambda), epsilon=$(o.epsilon), couple=$(o.couple))")
end


"""
    AdaBelief(η = 0.001, β = (0.9, 0.999), ϵ = 1e-16)
    AdaBelief(; [eta, beta, epsilon])

The [AdaBelief](https://arxiv.org/abs/2010.07468) optimiser is a variant of the well-known
Adam optimiser.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the
                                   second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                                  (no need to change default)
"""
@def struct AdaBelief <: AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-16
end

init(o::AdaBelief, x::AbstractArray) = (zero(x), zero(x), _init_betas(x, o.beta))

function apply!(o::AdaBelief, state, x::AbstractArray{T}, dx) where T
  S = opmath(T)
  η, β, ϵ = S(o.eta), S.(o.beta), _eps(T, o.epsilon)
  mt, st, βt = state

  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. st = β[2] * st + (1 - β[2]) * abs2(dx - mt) + ϵ
  dx′ = @lazy η * mt / (1 - βt[1]) / (sqrt(st / (1 - βt[2])) + ϵ)

  return (mt, st, _next_betas(βt, β)), dx′
end

"""
    Muon(η = 0.02, μ = 0.95, λ = 0; epsilon = 1e-7, nesterov = true, adjust_lr_fn = :original,
         ns_coefficients = (3.4445, -4.7750, 2.0315), ns_steps = 5)
    Muon(; [eta, mu, lambda, epsilon, nesterov, adjust_lr_fn, ns_coefficients, ns_steps])

[Muon](https://kellerjordan.github.io/posts/muon/) optimiser for matrix parameters,
following Keller Jordan's [reference implementation](https://github.com/KellerJordan/Muon).

Each step updates the momentum `m = μ * m + (1 - μ) * dx`, then orthogonalises it: `O` has
the same singular vectors as `m`, but singular values close to one. (With `nesterov = true`,
the default, this acts on `μ * m + (1 - μ) * dx` instead.) A parameter `x` of size `(r, c)`
then changes by `x .-= η .* (γ .* O .+ λ .* x)`, where the scaling `γ` depends on the
shape, and by default is `sqrt(max(1, r / c))`.
For Flux's `Dense`, whose weight is `(out, in)` like that of PyTorch's `Linear`,
this is the same scaling as in the reference. Note that `γ` multiplies only `O`:
the weight decay uses `η` alone, as in the reference and in PyTorch.

`O` comes from `ns_steps` steps of a quintic Newton-Schulz iteration, starting from
`m / (norm(m) + epsilon)`. The default coefficients are tuned for speed rather than convergence:
after five steps, singular values of `m / norm(m)` above about `0.003` end up between
`0.68` and `1.2`, and smaller ones stay smaller. This runs in the element type of `x`,
while the reference uses `BFloat16`.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating
                       the weights.
- Momentum (`μ == mu`): Decay of the exponential moving average `m` of the gradient,
                  with `0 ≤ μ < 1`.
- Weight decay (`λ == lambda`): Decoupled weight decay, multiplied by the learning rate,
                  as in the reference and in [`AdamW`](@ref).
- Keyword `epsilon`: Constant added to `norm(m)` before dividing by it, to prevent
                  division by zero when the momentum is zero, with `epsilon ≥ 0`.
- Keyword `nesterov`: If `true`, orthogonalise `μ * m + (1 - μ) * dx` (with the new `m`)
                  instead of `m`.
- Keyword `adjust_lr_fn`: Which shape-dependent scaling `γ` to apply to `O`, one of
                  `:original`, `:match_rms_adamw`, or `:spectral_unclamped`, described below.
- Keyword `ns_coefficients`: The three coefficients `(a, b, c)` of the quintic iteration,
                  which acts on each singular value as `σ ↦ a * σ + b * σ^3 + c * σ^5`.
- Keyword `ns_steps`: How many times to apply that iteration, with `ns_steps ≥ 1`.

!!! note
    A step compiled by Reactant has `nesterov`, `adjust_lr_fn` and `ns_steps` built into it.
    Changing them with [`adjust!`](@ref Optimisers.adjust!) has no effect on that step until
    it is recompiled.

# Scaling by shape

For a parameter of size `(r, c)`, the keyword `adjust_lr_fn` selects `γ` as in PyTorch's
`Muon`:

| `adjust_lr_fn` | `γ` | |
|:---|:---|:---|
| `:original` | `sqrt(max(1, r / c))` | the default, as in the reference |
| `:match_rms_adamw` | `0.2 * sqrt(max(r, c))` | so that learning rates transfer from `AdamW` |
| `:spectral_unclamped` | `sqrt(r / c)` | like `:original`, without the clamp at one |

!!! warning
    These differ by more than a little: for a `(1024, 1024)` parameter, `:original` gives
    `γ = 1` while `:match_rms_adamw` gives `γ = 6.4`. The point of the latter is that it
    rescales the update to the size `AdamW` would take, so that a learning rate tuned for
    `AdamW` can be reused. Changing `adjust_lr_fn` without also changing `η` will not
    give a comparable step.

# Which parameters

Muon is meant for the hidden weight matrices of a network. Everything else should use a
standard rule such as [`AdamW`](@ref): biases and normalisation gains, and also the input
embedding and the output layer, although these are matrices too. As the shape of a parameter
does not tell which is which, `setup` throws an error on any array which is not a matrix,
rather than silently using another rule. This includes convolution kernels: the reference
flattens PyTorch's `(c_out, c_in, k...)` kernels to `(c_out, :)` matrices, but Flux stores
them as `(k..., c_in, c_out)`.

To use Muon for some matrices only, give [`setup`](@ref Optimisers.setup) a function which
chooses the rule of each array, from its [`KeyPath`](@ref) in the model and the array itself:

```jldoctest muon
julia> using Functors: fmap

julia> model = (embed = ones(2, 5), hidden = (weight = ones(2, 2), bias = zeros(2)), head = ones(5, 2));

julia> state = Optimisers.setup(model) do kp, x
         kp[1] == :hidden && ndims(x) == 2 ? Muon() : AdamW()
       end;

julia> fmap(s -> nameof(typeof(s.rule)), state; exclude = s -> s isa Optimisers.Leaf)
(embed = :AdamW, hidden = (weight = :Muon, bias = :AdamW), head = :AdamW)

julia> state.hidden.weight
Leaf(Muon(eta=0.02, mu=0.95, lambda=0.0, epsilon=1.0e-7, nesterov=true, adjust_lr_fn=:original, ns_coefficients=(3.4445, -4.775, 2.0315), ns_steps=5), [0.0, 0.0, 0.0, …])
```

As Muon's learning rate is much larger than AdamW's, a schedule should change each
separately, using [`adjust!`](@ref Optimisers.adjust!) with a rule type:

```jldoctest muon
julia> Optimisers.adjust!(state, Muon, 0.01)

julia> Optimisers.adjust!(state, AdamW, 3e-4)

julia> state.hidden.weight.rule.eta, state.hidden.bias.rule.eta
(0.01, 0.0003)
```
"""
struct Muon{Teta,Tmu,Tlambda,Teps,Tcoef} <: AbstractRule
  eta::Teta
  mu::Tmu
  lambda::Tlambda
  epsilon::Teps
  nesterov::Bool
  adjust_lr_fn::Symbol
  ns_coefficients::Tcoef
  ns_steps::Int
end

function Muon(η, μ = 0.95, λ = 0.0; epsilon = 1e-7, nesterov::Bool = true,
              adjust_lr_fn::Symbol = :original,
              ns_coefficients = (3.4445, -4.7750, 2.0315), ns_steps::Integer = 5)
  coefficients = map(float, _muon_coefficients(ns_coefficients))
  return _muon_checked(Muon(float(η), float(μ), float(λ), float(epsilon), nesterov,
                            adjust_lr_fn, coefficients, Int(ns_steps)))
end

Muon(; eta = 0.02, mu = 0.95, lambda = 0.0, kw...) = Muon(eta, mu, lambda; kw...)

const _MUON_ADJUST_LR_FNS = (:original, :match_rms_adamw, :spectral_unclamped)

adjust(r::Muon, eta::Real) = _muon_checked(_adjust(r, (; eta)))
adjust(r::Muon; kw...) = _muon_checked(_adjust(r, _muon_adjust_args(NamedTuple(kw))))

# Give the new values the types of the fields, so that `adjust!` can store the new rule in
# the same `Leaf`. (Then `_keeptype` converts the coefficients to the old number type.)
function _muon_adjust_args(nt::NamedTuple)
  if haskey(nt, :ns_coefficients)
    nt = merge(nt, (; ns_coefficients = _muon_coefficients(nt.ns_coefficients)))
  end
  if haskey(nt, :ns_steps)
    nt = merge(nt, (; ns_steps = Int(nt.ns_steps::Integer)))
  end
  return nt
end

function _muon_coefficients(cs)
  length(cs) == 3 || throw(ArgumentError(
    "Muon needs three Newton-Schulz coefficients, got $(length(cs))"))
  all(c -> c isa Number && !(c isa Complex), cs) || throw(ArgumentError(
    "Muon's Newton-Schulz coefficients must be real numbers, got $cs"))
  return Tuple(cs)
end

function _muon_checked(r::Muon)
  _assert_positive_eta(r.eta)
  _assert_domain((0 <= r.mu) & (r.mu < 1), r.mu, "the momentum must satisfy 0 ≤ μ < 1")
  _assert_domain((0 <= r.epsilon) & (r.epsilon < Inf), r.epsilon,
    "epsilon must be finite, and cannot be negative")
  for c in r.ns_coefficients
    _assert_domain(isfinite(c), c, "the Newton-Schulz coefficients must be finite")
  end
  r.adjust_lr_fn in _MUON_ADJUST_LR_FNS || _muon_bad_adjust_lr_fn(r.adjust_lr_fn)
  r.ns_steps > 0 || throw(DomainError(r.ns_steps, "the number of Newton-Schulz steps must be positive"))
  return r  # unchanged, so that `adjust!` can store it back in the same `Leaf`
end

init(o::Muon, x::AbstractMatrix) = zero(x)
init(o::Muon, x::AbstractArray) = _muon_matrix_only(x)

function apply!(o::Muon, mom, x::AbstractMatrix{T}, dx) where T
  η, μ, λ = T(o.eta), T(o.mu), T(o.lambda)

  @.. mom = μ * mom + (1 - μ) * dx
  O = if o.nesterov
    _newton_schulz!((@. μ * mom + (1 - μ) * dx), o.ns_coefficients, o.ns_steps, o.epsilon)
  else
    _newton_schulz(mom, o.ns_coefficients, o.ns_steps, o.epsilon)
  end
  γ = real(T)(_muon_lr_scale(o.adjust_lr_fn, size(x, 1), size(x, 2)))

  return mom, @lazy η * (γ * O + λ * x)
end
apply!(o::Muon, state, x::AbstractArray, dx) = _muon_matrix_only(x)

_muon_matrix_only(x) = throw(ArgumentError("Muon only accepts matrices, not $(summary(x)). " *
  "Use another rule such as AdamW for this parameter, as explained in the docstring of Muon."))

# The shape-dependent scaling of `O`, named as in PyTorch's `Muon`. Not applied to the
# weight decay, which uses `η` alone. Branching beats dispatching on `Val(name)`, which
# inference cannot resolve from a field, leaving `apply!` returning `Any`.
function _muon_lr_scale(name::Symbol, r, c)
  name === :original && return sqrt(max(1, r / c))
  name === :match_rms_adamw && return 0.2 * sqrt(max(r, c))
  name === :spectral_unclamped && return sqrt(r / c)
  # Not reachable through the constructor or `adjust`, both of which check. Still needed:
  # without it an unknown name falls through to `false`, making γ zero without complaint.
  return _muon_bad_adjust_lr_fn(name)
end

_muon_bad_adjust_lr_fn(name) = throw(ArgumentError("Muon's adjust_lr_fn must be one of " *
  "$(join(repr.(_MUON_ADJUST_LR_FNS), ", ")), not $(repr(name))"))

function Base.show(io::IO, o::Muon)
  print(io, "Muon(eta=$(o.eta), mu=$(o.mu), lambda=$(o.lambda), epsilon=$(o.epsilon), ",
        "nesterov=$(o.nesterov), adjust_lr_fn=$(repr(o.adjust_lr_fn)), ",
        "ns_coefficients=$(o.ns_coefficients), ns_steps=$(o.ns_steps))")
end

# Keller Jordan's quintic iteration, X ← a X + (b A + c A²) X with A = X X', from X = G / ‖G‖.
# The Gram matrix is taken on the shorter side, and the buffers are reused across steps.
function _newton_schulz(G::AbstractMatrix{T}, coefficients, steps::Int, epsilon) where T
  X = similar(G)
  X .= G ./ (sqrt.(_sumabs2(G)) .+ _eps(T, epsilon))  # reduces with dims to avoid a GPU readback
  return _newton_schulz_steps!(X, coefficients, steps)
end

# Consumes a freshly allocated direction `G` in place when writable, avoiding an extra matrix
# allocation in the Nesterov branch while keeping `_newton_schulz` non-mutating for borrowed inputs.
function _newton_schulz!(G::AbstractMatrix{T}, coefficients, steps::Int, epsilon) where T
  maywrite(G) || return _newton_schulz(G, coefficients, steps, epsilon)
  G .= G ./ (sqrt.(_sumabs2(G)) .+ _eps(T, epsilon))  # reduces with dims to avoid a GPU readback
  return _newton_schulz_steps!(G, coefficients, steps)
end

function _newton_schulz_steps!(X::AbstractMatrix{T}, coefficients, steps::Int) where T
  a, b, c = real(T).(coefficients)
  tall = size(X, 1) > size(X, 2)
  k = min(size(X)...)
  A, B, Y = similar(X, k, k), similar(X, k, k), similar(X)
  for _ in 1:steps
    tall ? mul!(A, X', X) : mul!(A, X, X')
    copyto!(B, A)
    mul!(B, A, A, c, b)
    copyto!(Y, X)
    tall ? mul!(Y, X, B, one(a), a) : mul!(Y, B, X, one(a), a)
    X, Y = Y, X
  end
  return X
end

# Squares in `opmath`, so that Float16 and BFloat16 neither overflow nor lose precision:
_abs2_opmath(g) = abs2(convert(opmath(typeof(g)), g))
_sumabs2(G) = sum(_abs2_opmath, vec(G); dims = 1)
_sumabs2(G::Number) = _abs2_opmath(G)  # a broadcast over 0-dim arrays returns a scalar

"""
    Adafactor(η = 1e-2; beta2_decay = -0.8, epsilon = (nothing, 1e-3), d = 1.0, lambda = 0.0)
    Adafactor(; [eta, beta2_decay, epsilon, d, lambda])

[Adafactor](https://arxiv.org/abs/1804.04235) optimiser, following
[PyTorch's `Adafactor`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Adafactor.html),
which has no momentum.

Like [`Adam`](@ref), it divides the gradient by the square root of a moving average `V̂` of
its square. For a matrix, it stores only the averages of the square over each row and each
column, which take memory proportional to `m + n` for an `(m, n)` matrix, and builds `V̂`
from them. A vector keeps the full `V̂`, as in Adam.

An array with more than two dimensions is treated as a batch of matrices: only the first two
dimensions are factored, as PyTorch does with its last two. The saving is then smaller. For a
convolution kernel of size `(3, 3, cin, cout)`, the state is `2/3` the size of Adam's.

The state is kept in `Float32` for `Float16` and `BFloat16` parameters, and is real for
complex ones. (With `β₂` close to one, a moving average stored in `BFloat16` would stop
changing.)

The step is relative to the size of the parameter `x`: it is `max(ϵ₂, rms(x)) * ρ`,
where `ρ = min(η, 1 / sqrt(t))` at step `t`. The update is then scaled down when its root mean
square exceeds `d`.

# Parameters
- Learning rate (`η == eta`): Not a step size, unlike for other rules. It is the largest
                  allowed value of the relative step size `ρ`, and it multiplies the weight decay.
                  This is PyTorch's `lr`. The paper uses `0.01` and does not apply weight decay.
- Keyword `beta2_decay`: The exponent `τ < 0` in the decay `β₂ = 1 - t^τ` of the moving
                  average `V̂`, which therefore approaches one during training.
- Keyword `epsilon`: A tuple `(ϵ₁, ϵ₂)`. `ϵ₁` prevents division by zero, and defaults to
                  `nothing`, meaning `eps` of the type the step is computed in, which is
                  `eps(Float32)` for `Float16`, `BFloat16` and `Float32` parameters. (PyTorch
                  uses `eps` of the parameters' own type.) `ϵ₂` is the smallest
                  value of `rms(x)` used for the step, so that parameters starting at zero can move.
                  Both must be finite, with `ϵ ≥ 0`.
- Keyword `d`: Clipping threshold `d ≥ 1` for the root mean square of the update, as in
                  PyTorch. The paper uses `d = 1`.
- Keyword `lambda`: Decoupled weight decay `λ`, multiplied by `η`, as in [`AdamW`](@ref).

!!! note
    Changing `ϵ₁` with [`adjust!`](@ref Optimisers.adjust!) between `nothing` and a number
    changes the type of the rule, which `adjust!` cannot do. Construct the rule with a
    number to adjust it later.
"""
struct Adafactor{Teta,Ttau,Teps,Td,Tlambda} <: AbstractRule
  eta::Teta
  beta2_decay::Ttau
  epsilon::Teps
  d::Td
  lambda::Tlambda
end

function Adafactor(η; beta2_decay = -0.8, epsilon = (nothing, 1e-3), d = 1.0, lambda = 0.0)
  ϵ₁, ϵ₂ = epsilon
  return _adafactor_checked(
    Adafactor(
      float(η), float(beta2_decay),
      (isnothing(ϵ₁) ? nothing : float(ϵ₁), float(ϵ₂)),
      float(d),
      float(lambda)
    )
  )
end

Adafactor(; eta = 1e-2, beta2_decay = -0.8, epsilon = (nothing, 1e-3), d = 1.0, lambda = 0.0) =
  Adafactor(eta; beta2_decay=beta2_decay, epsilon=epsilon, d=d, lambda=lambda)

function _adafactor_checked(r::Adafactor)
  _assert_positive_eta(r.eta)
  _assert_domain(r.beta2_decay < 0, r.beta2_decay, "beta2_decay must be negative")
  _assert_domain(r.d >= 1, r.d, "the clipping threshold d must be at least 1")
  ϵ₁, ϵ₂ = r.epsilon
  isnothing(ϵ₁) || _assert_domain((0 <= ϵ₁) & (ϵ₁ < Inf), ϵ₁,
    "epsilon[1] must be finite, and cannot be negative")
  _assert_domain((0 <= ϵ₂) & (ϵ₂ < Inf), ϵ₂, "epsilon[2] must be finite, and cannot be negative")
  return r
end

function init(o::Adafactor, x::AbstractArray{T}) where T
  S = real(opmath(T))
  t = _state_scalar(x, 1)  # the step t, a device scalar under Reactant
  ndims(x) < 2 && return (_adafactor_zeros(S, x), t)  # full V̂ for vectors
  r = _adafactor_zeros(S, sum(x; dims = 2))  # R: mean of G² over dim 2, size (m, 1, …)
  c = _adafactor_zeros(S, sum(x; dims = 1))  # C: mean of G² over dim 1, size (1, n, …)
  return (r, c, t)
end

# Zeros of type S shaped like y. Unlike `similar` with sizes, `zero` keeps an SArray static.
# Broadcasting `S` instead fails on Reactant arrays outside `@jit`:
_adafactor_zeros(S, y) = eltype(y) === S ? zero(y) : fill!(similar(y, S), 0)

adjust(r::Adafactor, eta::Real) = _adafactor_checked(_adjust(r, (; eta)))
adjust(r::Adafactor; kw...) = _adafactor_checked(_adjust(r, NamedTuple(kw)))

function apply!(o::Adafactor, state, x::AbstractArray{T}, dx) where T
  S = real(opmath(T))
  η, τ, d, λ, t = S(o.eta), S(o.beta2_decay), S(o.d), S(o.lambda), last(state)
  ϵ₁ = isnothing(o.epsilon[1]) ? eps(S) : S(o.epsilon[1])
  ϵ₂ = S(o.epsilon[2])

  β₂ = 1 - S(t)^τ
  ρ = min(η, 1 / sqrt(S(t)))
  α = max.(ϵ₂, _rms(x)) * ρ

  stats, V̂ = _adafactor_second_moment!(Base.front(state), dx, β₂, ϵ₁)

  U = @. dx / max(sqrt(V̂), ϵ₁)

  clip = max.(1, _rms(U) ./ d)
  Û = @lazy U / clip
  dx′ = @lazy α * Û + η * λ * x

  return (stats..., _state_scalar(t, t + 1)), dx′
end

_rms(x) = sqrt.(_sumabs2(x) ./ length(x))

function _adafactor_second_moment!((v,)::Tuple{AbstractArray}, dx, β, ϵ)
  @.. v = β * v + (1 - β) * _abs2_opmath(dx)
  return (v,), v
end

function _adafactor_second_moment!((r, c)::Tuple{AbstractArray,AbstractArray}, dx, β, ϵ)
  # Squaring in opmath, as a Float16 gradient above 256 would square to Inf:
  g = Broadcast.materialize(dx)  # dx can be lazy, as after ClipNorm in a chain
  g²_rows = sum(_abs2_opmath, g; dims = 2) ./ size(g, 2)  # (m, 1, …)
  g²_cols = sum(_abs2_opmath, g; dims = 1) ./ size(g, 1)  # (1, n, …)
  @.. r = β * r + (1 - β) * g²_rows
  @.. c = β * c + (1 - β) * g²_cols
  denom = max.(sum(r; dims = 1) ./ size(r, 1), ϵ)           # max(1ₙᵀ·Rₜ, ϵ₁), (1, 1, …)
  return (r, c), @lazy r * c / denom
end

function Base.show(io::IO, o::Adafactor)
  print(io, "Adafactor(eta=$(o.eta), beta2_decay=$(o.beta2_decay), epsilon=$(o.epsilon), ",
        "d=$(o.d), lambda=$(o.lambda))")
end

"""
    AdaHessian(η = 0.15; beta = (0.9, 0.999), epsilon = 1e-4, k = 1, lambda = 0.0)
    AdaHessian(; [eta, beta, epsilon, k, lambda])

[AdaHessian](https://arxiv.org/abs/2006.00719) optimiser, a second-order method that
follows [`Adam`](@ref) but replaces the square of the gradient by the square of an estimate
of the Hessian's diagonal. This follows [`torch_optimizer.Adahessian`](https://github.com/jettify/pytorch-optimizer).

This rule needs a tree of Hessian-vector products `H * z` (with a random
vector `z` of `±1` entries), passed after the gradient:
`Optimisers.update!(state, model, grad, hvp)`. The rule uses `abs.(H * z)`, which is the
absolute value of Hutchinson's estimate `z .* (H * z)` of the diagonal of `H`, so either can be
passed. Every parameter with a gradient needs one: a leaf of `nothing` is an error.

Where the Hessian's diagonal is zero, the second moment stays zero and, for `k > 0`, the
step is `η * m̂ / ϵ`, which is `1500` times the moving average `m̂` of the gradient with the
default `η` and `ϵ`. This happens for a parameter in which the loss is linear.
[`freeze!`](@ref Optimisers.freeze!) such parameters, or train them with another rule.

For an array with three or more dimensions, such as the kernel of a convolutional layer, the
estimate is averaged over all but the last two dimensions, the spatial ones, so that a
`(3, 3, cin, cout)` kernel keeps a second moment of size `(1, 1, cin, cout)`. Vectors and
matrices are not averaged. (`torch_optimizer` averages 4-dimensional arrays only, over their
last two dimensions in PyTorch's layout, and fails for 3 or 5 dimensions).

This package does not compute `H * z`, which needs differentiating the gradient.
For example, it can be done with ForwardDiff over Zygote on the flattened parameters:

```julia
flat, re = destructure(model)
z = rand((-1.0, 1.0), length(flat))
Hz = ForwardDiff.derivative(t -> Zygote.gradient(p -> loss(re(p)), flat .+ t .* z)[1], 0.0)
grad = Zygote.gradient(loss, model)[1]
state, model = Optimisers.update!(state, model, grad, re(Hz))
```

Each step then costs about two gradients.

# Parameters
- Learning rate (`η == eta`): Amount by which the update is scaled. The default is the
                  authors' default.
- Keyword `beta`: Exponential decay `(β₁, β₂)` of the moving averages of the gradient and of
                  the square of the Hessian's diagonal, each with `0 ≤ β < 1`.
- Keyword `epsilon`: Constant `ϵ ≥ 0` added to the denominator.
- Keyword `k`: The Hessian power `0 ≤ k ≤ 1`, the exponent of the root mean square of the
                  Hessian's diagonal in the denominator. `k = 0` gives momentum SGD with
                  learning rate `η / (1 + ϵ)`. The paper and the authors' code use `k = 1`,
                  while `torch_optimizer.Adahessian` defaults to `0.5`.
- Keyword `lambda`: Decoupled weight decay `λ`, multiplied by `η`, as in [`AdamW`](@ref).
"""
struct AdaHessian{Teta,Tbeta<:Tuple,Teps,Tk,Tlambda} <: AbstractRule
  eta::Teta
  beta::Tbeta
  epsilon::Teps
  k::Tk
  lambda::Tlambda
end

AdaHessian(η; beta = (0.9, 0.999), epsilon = 1e-4, k = 1, lambda = 0.0) =
  _adahessian_checked(AdaHessian(float(η), float.(beta), float(epsilon), float(k), float(lambda)))

AdaHessian(; eta = 0.15, beta = (0.9, 0.999), epsilon = 1e-4, k = 1, lambda = 0.0) =
  AdaHessian(eta; beta, epsilon, k, lambda)

function _adahessian_checked(r::AdaHessian)
  _assert_positive_eta(r.eta)
  length(r.beta) == 2 || throw(ArgumentError("AdaHessian needs two betas, got $(r.beta)"))
  for β in r.beta
    _assert_domain((0 <= β) & (β < 1), β, "each beta must satisfy 0 ≤ β < 1")
  end
  _assert_domain((0 <= r.epsilon) & (r.epsilon < Inf), r.epsilon,
    "epsilon must be finite, and cannot be negative")
  _assert_domain((0 <= r.k) & (r.k <= 1), r.k, "the Hessian power k must satisfy 0 ≤ k ≤ 1")
  return r
end

adjust(r::AdaHessian, eta::Real) = _adahessian_checked(_adjust(r, (; eta)))
adjust(r::AdaHessian; kw...) = _adahessian_checked(_adjust(r, NamedTuple(kw)))

# The dimensions averaged over, as for the spatial dimensions of a convolutional kernel:
_adahessian_dims(x) = ntuple(identity, max(ndims(x) - 2, 0))

function init(o::AdaHessian, x::AbstractArray)
  v = ndims(x) < 3 ? zero(x) : zero(sum(x; dims = _adahessian_dims(x)))
  return (zero(x), v, _init_betas(x, o.beta))
end

apply!(o::AdaHessian, state, x::AbstractArray, dx) = throw(ArgumentError(
  "AdaHessian needs a tree of Hessian-vector products after the gradient, " *
  "as in `Optimisers.update!(state, model, grad, hvp)`"))

# Taking a missing leaf as zero would give steps of η * m̂ / ϵ, see the docstring:
apply!(o::AdaHessian, state, x::AbstractArray, dx, hvp::Zero) = throw(ArgumentError(
  "AdaHessian got a gradient but no Hessian-vector product for a parameter of size " *
  "$(size(x)). To pass a zero Hessian, pass zeros, but note that the step is then η * m̂ / ϵ"))

apply!(o::AdaHessian, state, x::AbstractArray, dx::Zero, hvp) = state, dx
apply!(o::AdaHessian, state, x::AbstractArray, dx::Zero, hvp::Zero) = state, dx 

function apply!(o::AdaHessian, state, x::AbstractArray{T}, dx, hvp) where T
  S = opmath(T)
  η, β, ϵ, k, λ = S(o.eta), S.(o.beta), _eps(T, o.epsilon), real(S)(o.k), S(o.lambda)
  mt, vt, βt = state

  D = _adahessian_diag(x, hvp)
  @.. mt = β[1] * mt + (1 - β[1]) * dx
  @.. vt = β[2] * vt + (1 - β[2]) * abs2(D)
  dx′ = @lazy η * (mt / (1 - βt[1]) / (sqrt(vt / (1 - βt[2]))^k + ϵ) + λ * x)

  return (mt, vt, _next_betas(βt, β)), dx′
end

# The estimate of the Hessian's diagonal, averaged over spatial dimensions. Only its
# absolute value matters, as it is squared after any averaging:
function _adahessian_diag(x, hvp)
  ndims(x) < 3 && return hvp
  dims = _adahessian_dims(x)
  return sum(abs, Broadcast.materialize(hvp); dims) ./ prod(size(x, d) for d in dims)
end

function Base.show(io::IO, o::AdaHessian)
  print(io, "AdaHessian(eta=$(o.eta), beta=$(o.beta), epsilon=$(o.epsilon), k=$(o.k), ",
        "lambda=$(o.lambda))")
end

"""
    WeightDecay(λ = 5e-4)
    WeightDecay(; [lambda])

Implements ``L_2`` regularisation, also known as ridge regression, 
when composed  with other rules as the first transformation in an [`OptimiserChain`](@ref).

It does this by adding `λ .* x` to the gradient. This is equivalent to adding 
`λ/2 * sum(abs2, x) == λ/2 * norm(x)^2` to the loss.

See also [`SignDecay`] for ``L_1`` normalisation.

# Parameters
- Penalty (`λ ≥ 0`): Controls the strength of the regularisation.
"""
@def struct WeightDecay <: AbstractRule
  lambda = 5e-4
end

init(o::WeightDecay, x::AbstractArray) = nothing

function apply!(o::WeightDecay, state, x::AbstractArray{T}, dx) where T
  λ = opmath(T)(o.lambda)
  dx′ = @lazy dx + λ * x

  return state, dx′
end

function adjust(r::WeightDecay; gamma = nothing, kw...)
   if isnothing(gamma)
     return _adjust(r, NamedTuple(kw))
   else
     Base.depwarn("The strength of WeightDecay is now field :lambda, not :gamma", :adjust, force=true)
     nt = (; lambda = gamma, NamedTuple(kw)...)
     return _adjust(r, nt)
   end
 end

"""
    SignDecay(λ = 1e-3)
    SignDecay(; [lambda])

Implements ``L_1`` regularisation, also known as LASSO regression,
when composed  with other rules as the first transformation in an [`OptimiserChain`](@ref).

It does this by adding `λ .* sign(x)` to the gradient. This is equivalent to adding 
`λ * sum(abs, x) == λ * norm(x, 1)` to the loss.

See also [`WeightDecay`] for ``L_2`` normalisation.
They can be used together: `OptimiserChain(SignDecay(0.012), WeightDecay(0.034), Adam())`
is equivalent to adding `0.012 * norm(x, 1) + 0.017 * norm(x, 2)^2` to the loss function.

# Parameters
- Penalty (`λ ≥ 0`): Controls the strength of the regularisation.
"""
@def struct SignDecay <: AbstractRule
  lambda = 1e-3
end

init(o::SignDecay, x::AbstractArray) = nothing

function apply!(o::SignDecay, state, x::AbstractArray{T}, dx) where T
  λ = opmath(T)(o.lambda)
  dx′ = @lazy dx + λ * sign(x)

  return state, dx′
end


"""
    ClipGrad(δ = 10)
    ClipGrad(; [delta])

Restricts every gradient component to obey `-δ ≤ dx[i] ≤ δ`.

Typically composed with other rules using [`OptimiserChain`](@ref).

See also [`ClipNorm`](@ref).
"""
@def struct ClipGrad <: AbstractRule
  delta = 10.0
end

init(o::ClipGrad, x::AbstractArray) = nothing

function apply!(o::ClipGrad, state, x::AbstractArray{T}, dx) where T
  δ = opmath(T)(o.delta)
  dx′ = @lazy clamp(dx, -δ, δ)

  return state, dx′
end

"""
    ClipNorm(ω = 10, p = 2; throw = true)

Scales any gradient array for which `norm(dx, p) > ω`
to stay at this threshold (unless `p==0`).

Throws an error if the norm is infinite or `NaN`,
which you can turn off with `throw = false`.

Typically composed with other rules using [`OptimiserChain`](@ref).

See also [`ClipGrad`](@ref).
"""
struct ClipNorm{To,Tp} <: AbstractRule
  omega::To
  p::Tp
  throw::Bool
end
ClipNorm(ω = 10, p = 2; throw::Bool = true) = ClipNorm(float(ω), float(p), throw)

init(o::ClipNorm, x::AbstractArray) = nothing

function apply!(o::ClipNorm, state, x::AbstractArray{T}, dx) where T
  nrm = _norm(dx, o.p)
  if o.throw && !isfinite(nrm)
    throw(DomainError("gradient has $(o.p)-norm $nrm, for array $(summary(x))"))
  end
  λ = opmath(T)(min(o.omega / nrm, 1))

  return state, @lazy dx * λ
end

_norm(dx::AbstractArray, p::Real) = norm(dx, p)  # LinearAlgebra, CUDA
function _norm(dx::Broadcast.Broadcasted, p::Real)
  if p == 2
    # This lacks the undeflow/overflow tests of LinearAlgebra's version
    sqrt(sum(abs2, dx))
  elseif p == 1
    float(sum(abs, dx))
  elseif p == Inf
    float(maximum(abs, dx))
  elseif p == 0
    cnt = count(!iszero, dx)
    T = Base.@default_eltype dx
    T <: Number ? convert(float(T), cnt) : cnt
  elseif p == -Inf
    float(minimum(abs, dx))
  else
    # This isn't optimally fast but does ensure p::Float64 doesn't promote
    tmp = abs.(dx)
    q = convert(float(eltype(tmp)), p)
    sum(tmp .^ q) ^ (1/q)
  end
end

"""
    OptimiserChain(opts...)

Compose a sequence of optimisers so that each `opt` in `opts`
updates the gradient, in the order specified.

With an empty sequence, `OptimiserChain()` is the identity,
so `update!` will subtract the full gradient from the parameters.
This is equivalent to `Descent(1)`.

# Example

```jldoctest
julia> o = OptimiserChain(ClipGrad(1.0), Descent(0.1));

julia> m = (zeros(3),);

julia> s = Optimisers.setup(o, m)
(Leaf(OptimiserChain(ClipGrad(delta=1.0), Descent(0.1)), (nothing, nothing)),)

julia> Optimisers.update(s, m, ([0.3, 1, 7],))[2]  # clips before discounting
([-0.03, -0.1, -0.1],)
```
"""
struct OptimiserChain{O<:Tuple} <: AbstractRule
  opts::O
end

function OptimiserChain(opts...)
  any(opt -> opt isa MixedPrecision, opts) && throw(ArgumentError("MixedPrecision optimisers should wrap the entire OptimiserChain, not be inside it."))
  return OptimiserChain(opts)
end

@functor OptimiserChain

init(o::OptimiserChain, x::AbstractArray) = map(opt -> init(opt, x), o.opts)

function apply!(o::OptimiserChain, states, x, dx, dxs...)
  foldl(tuple.(o.opts, states); init = ((), dx)) do (states′, dx′), (opt, state)
    if dx′ isa Zero
      return (states′..., state), dx′
    else 
      state′, dx′ = apply!(opt, state, x, dx′, dxs...)
      return (states′..., state′), dx′
    end
  end
end

function Base.show(io::IO, c::OptimiserChain)
  print(io, "OptimiserChain(")
  join(io, c.opts, ", ")
  print(io, ")")
end

adjust(ℓ::OptimiserChain, eta::Real) = OptimiserChain(map(opt -> adjust(opt, eta), ℓ.opts)...)
adjust(ℓ::OptimiserChain; kw...) = OptimiserChain(map(opt -> adjust(opt; kw...), ℓ.opts)...)

_adjust_rule(f, kp, ℓ::OptimiserChain, args, nt) =
  OptimiserChain(map(opt -> _adjust_rule(f, kp, opt, args, nt), ℓ.opts)...)


"""
    AccumGrad(n::Int)

A rule constructed `OptimiserChain(AccumGrad(n), Rule())` will accumulate for `n` steps,
before applying `Rule` to the mean of these `n` gradients.

This is useful for training with effective batch sizes too large for the available memory.
Instead of computing the gradient for batch size `b` at once, compute it for size `b/n` and
accumulate `n` such gradients.

# Example
```jldoctest
julia> m = (x=[1f0], y=[2f0]);

julia> r = OptimiserChain(AccumGrad(2), WeightDecay(0.01), Descent(0.1));

julia> s = Optimisers.setup(r, m);

julia> Optimisers.update!(s, m, (x=[33], y=[0]));

julia> m  # model not yet changed
(x = Float32[1.0], y = Float32[2.0])

julia> Optimisers.update!(s, m, (x=[0], y=[444]));

julia> m  # n=2 gradients applied at once
(x = Float32[-0.651], y = Float32[-20.202002])
```
"""
struct AccumGrad{N} <: AbstractRule
  n::N
end

function AccumGrad(n::Integer)
  n > 0 || throw(ArgumentError("AccumGrad must accumulate at least one gradient"))
  return AccumGrad{typeof(n)}(n)
end

init(::AccumGrad{N}, x) where N = (zero(x), N(1))

function apply!(o::AccumGrad, state, x, dx)
  accum_dx, counter = state
  if counter == 1
    @.. accum_dx = dx / o.n
  else
    @.. accum_dx = accum_dx + dx / o.n
  end
  if counter == o.n
    return (accum_dx, 1), accum_dx
  else
    return (accum_dx, counter + 1), nothing
  end
end

"""
    MixedPrecision([T = Float32,] opt)

An optimiser that wraps another optimiser `opt` in order to perform mixed precision
training [1]. 

The state of `MixedPrecision{T}` will contain a copy in precision `T` of any trainable parameter `x`, 
call it `xT`, as well as the internal state of `opt` also at precision `T`.
If `T` is not specified, it defaults to `Float32`.

Call `g` the gradient of `x`. Both `g` and `x` are typically in a precision lower than `T`
(e.g. `Float16`).

In the `update!(opt_state, x, g)` call, `opt` is used to update `xT` instead of `x`, 
then `x` is updated with the value of `xT`. 

# Reference

[1] Micikevicius et al. '17, "Mixed Precision Training", https://arxiv.org/abs/1710.03740 .

# Examples

```julia
x = rand(Float16, 2) # A trainable parameter in low precision

opt = MixedPrecision(Adam(1e-3)) # Equivalent to MixedPrecision(Float32, Adam(1e-3))
opt_state = Optimisers.setup(opt, x) # The state contains a copy of x in Float32 precision

g = rand(Float16, 2) # A gradient in low precision

# Accumulation is performed in high precision,
# then also the low precision x is synced
Optimisers.update!(opt_state, x, g)  
```
"""
struct MixedPrecision{T<:Number, O<:AbstractRule} <: AbstractRule
  rule::O
end

@functor MixedPrecision

MixedPrecision(rule::AbstractRule) = MixedPrecision{Float32, typeof(rule)}(rule)
MixedPrecision(T::Type, rule::AbstractRule) = MixedPrecision{T, typeof(rule)}(rule)

function init(o::MixedPrecision{T}, x::AbstractArray) where T
  xT = T.(x)
  return (xT, init(o.rule, xT))
end

function apply!(o::MixedPrecision{T}, state, x, dx, dxs...) where T
  xT, st = state
  st′, dx′ = apply!(o.rule, st, xT, dx, dxs...)
  xT = subtract!(xT, dx′)
  if maywrite(x)
    x .= xT
    dx′ = nothing
  else
    dx′ = eltype(x).(x .- xT)
  end
  return (xT, st′), dx′
end

adjust(o::MixedPrecision{T}, eta::Real) where T = MixedPrecision(T, adjust(o.rule, eta))
adjust(o::MixedPrecision{T}; kw...) where T = MixedPrecision(T, adjust(o.rule; kw...))
_adjust_rule(f, kp, o::MixedPrecision{T}, args, nt) where T =
  MixedPrecision(T, _adjust_rule(f, kp, o.rule, args, nt))

# For a rule that starts with `AccumGrad`: whether this step completes the accumulation, and the
# state after only accumulating the gradient. Other rules give `nothing`. See `_update_or_accumulate!`.
_accumulation_done(rule, state) = nothing
_accumulation_done(o::AccumGrad, (_, counter)) = counter == o.n
_accumulation_done(o::OptimiserChain, states) =
  isempty(o.opts) ? nothing : _accumulation_done(first(o.opts), first(states))
_accumulation_done(o::MixedPrecision, (_, state)) = _accumulation_done(o.rule, state)

_accumulate(o::AccumGrad, state, dx) = first(apply!(o, state, nothing, dx))
_accumulate(o::OptimiserChain, states, dx) =
  (_accumulate(first(o.opts), first(states), dx), Base.tail(states)...)
_accumulate(o::MixedPrecision, (xT, state), dx) = (xT, _accumulate(o.rule, state, dx))
