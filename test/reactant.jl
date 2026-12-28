using Reactant, Optimisers
using BFloat16s: BFloat16

@testset "Eager Reactant setup: $(nameof(typeof(rule)))" for rule in (
        Adam(), RAdam(), AdaMax(), OAdam(), NAdam(), AdamW(), AdaBelief(),
    )
    rng = Random.MersenneTwister(0)
    p_cpu = randn(rng, 5)
    grads = [randn(rng, 5) for _ in 1:8]

    st_cpu = Optimisers.setup(rule, p_cpu)
    p_ra = Reactant.to_rarray(copy(p_cpu))
    st_ra = Optimisers.setup(rule, p_ra)
    @test st_ra.rule === rule
    step! = Reactant.@compile Optimisers.update!(st_ra, p_ra, Reactant.to_rarray(grads[1]))
    for g in grads
        st_cpu, p_cpu = Optimisers.update!(st_cpu, p_cpu, g)
        st_ra, p_ra = step!(st_ra, p_ra, Reactant.to_rarray(g))
        @test Array(p_ra) ≈ p_cpu
    end
    @test all(isapprox.(Float64.(st_ra.state[3]), st_cpu.state[3]))
end

@testset for opt in (Descent(0.011), Momentum(0.011), Adam(0.011), AdamW(0.011), RAdam(0.011))
    opt_ra = Reactant.to_rarray(opt; track_numbers=AbstractFloat)

    x_ra = Reactant.to_rarray((rand(3), rand(2)))
    gs_ra = Reactant.to_rarray((rand(3), rand(2)))

    st_opt = @jit Optimisers.setup(opt, x_ra)
    st_opt_ra = @jit Optimisers.setup(opt_ra, x_ra)

    @testset "out of place" begin
        hlo = @code_hlo Optimisers.update(st_opt, x_ra, gs_ra)
        @test length(findall("1.100000e-02>", repr(hlo))) == 2

        st_opt2, x_ra2 = @jit Optimisers.update(st_opt, x_ra, gs_ra)

        hlo = @code_hlo Optimisers.update(st_opt_ra, x_ra, gs_ra)
        @test !contains(repr(hlo), "1.100000e-02>")

        st_opt2_ra, x_ra2 = @jit Optimisers.update(st_opt_ra, x_ra, gs_ra)
    end

    @testset "in place" begin
        hlo = @code_hlo Optimisers.update!(st_opt, x_ra, gs_ra)
        @test length(findall("1.100000e-02>", repr(hlo))) == 2

        st_opt2, x_ra2 = @jit Optimisers.update!(st_opt, x_ra, gs_ra)

        hlo = @code_hlo Optimisers.update!(st_opt_ra, x_ra, gs_ra)
        @test !contains(repr(hlo), "1.100000e-02>")

        st_opt2_ra, x_ra2 = @jit Optimisers.update!(st_opt_ra, x_ra, gs_ra)
    end
end

@testset "RAdam parity with CPU" begin
    # Branch coverage: the rectification threshold `ρ > 4` is a
    # deterministic function of `β₂` and the step counter `t` (it does
    # not see the gradients at all — see Liu et al. 2019), and for any
    # reasonable `β₂` the warmup arm fires at t = 1..4 and the
    # rectified arm at t ≥ 5. Running 8 steps therefore exercises both
    # arms regardless of how `grads` are sampled. With the default
    # `β₂ = 0.999` used below: ρ ≈ {1.0, 2.0, 3.0, 4.0} at t = 1..4,
    # then ≈ {5.0, 6.0, 7.0, 8.0} at t = 5..8.
    rng = Random.MersenneTwister(0)
    p_cpu = randn(rng, Float32, 6)
    grads = [randn(rng, Float32, 6) for _ in 1:8]

    opt_cpu = RAdam(0.01f0, (0.9f0, 0.999f0))
    st_cpu = Optimisers.setup(opt_cpu, p_cpu)
    p_iter = copy(p_cpu)
    for g in grads
        st_cpu, p_iter = Optimisers.update(st_cpu, p_iter, g)
    end
    p_cpu_final = p_iter

    opt_ra = Reactant.to_rarray(opt_cpu; track_numbers=AbstractFloat)
    p_ra = Reactant.to_rarray(copy(p_cpu))
    st_ra = @jit Optimisers.setup(opt_ra, p_ra)

    p_outofplace = p_ra
    st_outofplace = st_ra
    for g in grads
        g_ra = Reactant.to_rarray(g)
        st_outofplace, p_outofplace = @jit Optimisers.update(st_outofplace, p_outofplace, g_ra)
    end
    @test Array(p_outofplace) ≈ p_cpu_final rtol=1e-5 atol=1e-6

    p_inplace = Reactant.to_rarray(copy(p_cpu))
    st_inplace = @jit Optimisers.setup(opt_ra, p_inplace)
    for g in grads
        g_ra = Reactant.to_rarray(g)
        st_inplace, p_inplace = @jit Optimisers.update!(st_inplace, p_inplace, g_ra)
    end
    @test Array(p_inplace) ≈ p_cpu_final rtol=1e-5 atol=1e-6
end

@testset "parity with CPU: $(opt)" for opt in (
        Rprop(),
        OptimiserChain(AccumGrad(3), Adam(0.1)),
        OptimiserChain(WeightDecay(), AccumGrad(2), Momentum()),
    )
    rng = Random.MersenneTwister(0)
    p = randn(rng, 6)
    grads = [randn(rng, 6) for _ in 1:7]

    st_cpu, p_cpu = Optimisers.setup(opt, p), copy(p)
    for g in grads
        st_cpu, p_cpu = Optimisers.update(st_cpu, p_cpu, g)
    end

    opt_ra = Reactant.to_rarray(opt; track_numbers=Number)
    p_ra = Reactant.to_rarray(copy(p))
    st_ra = @jit Optimisers.setup(opt_ra, p_ra)
    for g in grads
        st_ra, p_ra = @jit Optimisers.update!(st_ra, p_ra, Reactant.to_rarray(g))
    end
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
end

@testset "Muon parity with CPU, size $sz, nesterov = $nesterov, steps = $steps" for
    sz in ((6, 4), (4, 6)), nesterov in (true, false), steps in (4, 5)
    rng = Random.MersenneTwister(0)
    p = randn(rng, sz)
    grads = [randn(rng, sz) for _ in 1:3]
    coef = steps == 4 ? (3.0, -4.0, 2.0) : (3.4445, -4.7750, 2.0315)
    opt = Muon(0.011, 0.9, 0.1; nesterov, ns_coefficients = coef, ns_steps = steps)

    st_cpu, p_cpu = Optimisers.setup(opt, p), copy(p)
    for g in grads
        st_cpu, p_cpu = Optimisers.update(st_cpu, p_cpu, g)
    end

    opt_ra = Reactant.to_rarray(opt; track_numbers=AbstractFloat)
    p_ra = Reactant.to_rarray(copy(p))
    st_ra = @jit Optimisers.setup(opt_ra, p_ra)
    for g in grads
        st_ra, p_ra = @jit Optimisers.update!(st_ra, p_ra, Reactant.to_rarray(g))
    end
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
    @test Array(st_ra.state) ≈ st_cpu.state rtol=1e-6
end

# The checks made by `adjust` cannot branch on traced numbers.
@testset "Muon adjust! while tracing" begin
    function step!(st, p, g, kw)
        Optimisers.adjust!(st; kw...)
        return Optimisers.update!(st, p, g)
    end
    rng = Random.MersenneTwister(0)
    p, g = randn(rng, 6, 4), randn(rng, 6, 4)
    kw = (eta = 0.011, mu = 0.9, lambda = 0.1, epsilon = 0.2, ns_coefficients = (1.5, -0.5, 0.0))
    track(x) = Reactant.to_rarray(x; track_numbers=AbstractFloat)

    _, p_cpu = Optimisers.update(Optimisers.setup(Muon(; kw...), p), p, g)
    p_ra = Reactant.to_rarray(copy(p))
    st_ra = @jit Optimisers.setup(track(Muon()), p_ra)
    _, p_ra = @jit step!(st_ra, p_ra, Reactant.to_rarray(g), track(kw))
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
end

# A training loop compiles the step once and reuses it, so Adafactor's step counter must be a
# traced scalar, not a Julia Int that would be fixed at compile time.
@testset "Adafactor parity with CPU, compiled once, size $sz" for sz in ((7,), (6, 4), (3, 5, 2))
    rng = Random.MersenneTwister(0)
    p = randn(rng, sz)
    grads = [randn(rng, sz) for _ in 1:4]
    opt = Adafactor(0.1; lambda = 0.1, d = 1.5)

    st_cpu, p_cpu = Optimisers.setup(opt, p), copy(p)
    for g in grads
        st_cpu, p_cpu = Optimisers.update(st_cpu, p_cpu, g)
    end

    p_ra = Reactant.to_rarray(copy(p))
    st_ra = Optimisers.setup(opt, p_ra)
    step! = Reactant.@compile Optimisers.update!(st_ra, p_ra, Reactant.to_rarray(grads[1]))
    for g in grads
        st_ra, p_ra = step!(st_ra, p_ra, Reactant.to_rarray(g))
    end
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
    @test Int(st_ra.state[end]) == 5
end

@testset "Adafactor adjust! while tracing" begin
    function step!(st, p, g, kw)
        Optimisers.adjust!(st; kw...)
        return Optimisers.update!(st, p, g)
    end
    rng = Random.MersenneTwister(0)
    p, g = randn(rng, 6, 4), randn(rng, 6, 4)
    kw = (eta = 0.05, beta2_decay = -0.5, d = 1.5, lambda = 0.1)
    track(x) = Reactant.to_rarray(x; track_numbers=AbstractFloat)

    _, p_cpu = Optimisers.update(Optimisers.setup(Adafactor(; kw...), p), p, g)
    p_ra = Reactant.to_rarray(copy(p))
    st_ra = @jit Optimisers.setup(track(Adafactor()), p_ra)
    _, p_ra = @jit step!(st_ra, p_ra, Reactant.to_rarray(g), track(kw))
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
end

@testset "AdaHessian parity with CPU, compiled once, size $sz" for sz in ((7,), (6, 4), (3, 3, 2, 4))
    rng = Random.MersenneTwister(0)
    p = randn(rng, sz)
    grads = [(randn(rng, sz), randn(rng, sz)) for _ in 1:4]  # (gradient, Hessian-vector product)
    opt = AdaHessian(0.1; lambda = 0.1)

    st_cpu, p_cpu = Optimisers.setup(opt, p), copy(p)
    for (g, h) in grads
        st_cpu, p_cpu = Optimisers.update(st_cpu, p_cpu, g, h)
    end

    ra = Reactant.to_rarray
    p_ra = ra(copy(p))
    st_ra = Optimisers.setup(opt, p_ra)
    step! = Reactant.@compile Optimisers.update!(st_ra, p_ra, ra(grads[1][1]), ra(grads[1][2]))
    for (g, h) in grads
        st_ra, p_ra = step!(st_ra, p_ra, ra(g), ra(h))
    end
    @test Array(p_ra) ≈ p_cpu rtol=1e-6
end

@testset "AccumGrad" begin
    opt = OptimiserChain(AccumGrad(2), Descent(1.0))
    opt_ra = Reactant.to_rarray(opt; track_numbers=Number)

    x_ra = Reactant.to_rarray(rand(3))
    gs_ra = Reactant.to_rarray(rand(3))
    gs_ra2 = Reactant.to_rarray(rand(3))

    st_opt = @jit Optimisers.setup(opt_ra, x_ra)
    @test Int64(st_opt.state[1][2]) == 1

    st_opt, x_ra2 = @jit Optimisers.update(st_opt, x_ra, gs_ra)
    @test Int64(st_opt.state[1][2]) == 2
    @test Array(x_ra2) == Array(x_ra)

    st_opt, x_ra3 = @jit Optimisers.update(st_opt, x_ra2, gs_ra2)
    @test Int64(st_opt.state[1][2]) == 1
    @test Array(x_ra3) ≈ Array(x_ra) .- 0.5 .* Array(gs_ra) .- 0.5 .* Array(gs_ra2) rtol = 1e-2
end

@testset "BFloat16, $(nameof(typeof(opt)))" for opt in (Adam(), RAdam())
    # The traced rules compute in `TracedRNumber{Float32}`, as `BFloat16(0.999) == 1`.
    # Six steps reach RAdam's rectified branch.
    rng = Random.MersenneTwister(0)
    grads = [BFloat16.(randn(rng, Float32, 6) ./ 100) for _ in 1:6]
    st_cpu, p_cpu = Optimisers.setup(opt, zeros(6)), zeros(6)
    p_ra = Reactant.to_rarray(zeros(BFloat16, 6))
    st_ra = @jit Optimisers.setup(opt, p_ra)
    for g in grads
        st_cpu, p_cpu = Optimisers.update(st_cpu, p_cpu, Float64.(g))
        st_ra, p_ra = @jit Optimisers.update!(st_ra, p_ra, Reactant.to_rarray(g))
    end
    @test eltype(p_ra) == BFloat16
    @test Float64.(Array(p_ra)) ≈ p_cpu rtol = 0.05
end
