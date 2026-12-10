@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
using Test, ParameterHandling, KernelFunctions, Statistics, Random, Zygote
using SimulationStrategies, LinearAlgebra, Optim, StaticArrays
using SimulationStrategies: optimize_loss_analytic, X_to_svectors, prep_fit,
    gp_nll!, gp_nll_and_grad!, GPGradCache, analytic_penalized_nll,
    GPOptimBestCandidate, record_gp_candidate!, first_valid_candidate, kernel_hyperparameters_from_flat,
    snr_penalty, snr_penalty_gradient, sanitize_gradient!, analytic_objective!

## The objective and gradient optimize_loss_analytic hands Optim at the flat vector `flat`:
## the production function itself (analytic_objective!), not a copy of its assembly.
function optimizer_objective(X, y, unflatten, flat, K, v)
    G = similar(flat)
    value = analytic_objective!(G, GPGradCache(size(X, 1)), X, y, unflatten, flat, K, v)
    return value, G
end

## Fourth-order central differences of `f` at `u`, one coordinate at a time. Rounding noise in
## `f` enters as noise / h and depends on the CPU (OpenBLAS picks its routines by CPU type). The
## two-point formula needs a small h, and with a near-singular K its noise then exceeds the
## tolerance on some machines only. The error of this one is O(h⁴), which allows a larger h.
function central_differences(f, u; h=2e-3)
    return map(eachindex(u)) do i
        f_at(step) = f(u .+ step .* (eachindex(u) .== i))
        (8 * (f_at(h) - f_at(-h)) - (f_at(2h) - f_at(-2h))) / (12h)
    end
end

## Value and gradient at θ against AbstractGPs, Zygote and central differences; returns Zygote's.
function check_against_references(X, y, K, v, θ)
    n = size(X, 1)
    flat, unflatten = ParameterHandling.value_flatten(as_namedtuple(θ))
    flat = Float64.(flat)
    loss = make_gp_loss(X_to_svectors(X), y, K; known_noise_var=v) ∘ unflatten
    value, G = optimizer_objective(X, y, unflatten, flat, K, v)

    ## Every entry sums over the n points, so its rounding error, and atol, grow with n.
    ## 1e-8·n covers a near-singular K (ANCOVA grid, 243 points: 6e-7 apart).
    @test isapprox(value, loss(flat); rtol=1e-10, atol=1e-8 * n)
    G_zygote, G_differences = only(Zygote.gradient(loss, flat)), central_differences(loss, flat)
    for k in eachindex(G)   # one test per entry, so a failure prints both numbers
        @test isapprox(G[k], G_zygote[k]; rtol=1e-6, atol=1e-8 * n)
        @test isapprox(G[k], G_differences[k]; rtol=1e-4, atol=1e-7 * n)
    end
    return G_zygote
end

## The checks at θ_start and at the optimum find_hyperparameters reaches from it.
function check_fit(X, y, K, v, θ_start)
    θ_optimum = find_hyperparameters(X_to_svectors(X), y, [θ_start], K; known_noise_var=v).θ
    G_start = check_against_references(X, y, K, v, θ_start)
    G_optimum = check_against_references(X, y, K, v, θ_optimum)
    ## The optimizer must stop where Zygote's gradient is ~0. Mostly ≤ 4e-7 of the start's
    ## norm; 1.1e-4 on the ANCOVA grid, where the loss's rounding noise stops it early.
    @test norm(G_optimum) < 1e-3 * norm(G_start)
end

@testset "the analytic gradient matches Zygote and finite differences of the AbstractGPs loss" begin
    ## The independent reference: make_gp_loss builds the same objective from AbstractGPs'
    ## logpdf plus the SNR penalty, in the optimizer's log coordinates. Zygote differentiates
    ## it automatically, central differences numerically; neither shares code with
    ## gp_gradients.jl. Every kernel the analytic path knows, both noise models, small smooth
    ## problems in 2 to 4 dimensions, and three kinds of hyperparameters: the start values,
    ## random ones, and long lengthscales (nearly flat directions).
    Random.seed!(20240617)
    jitter = SimulationStrategies.GP_JITTER
    kernels = [SqExponentialKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel, Matern72Kernel]
    testfuns = [
        x -> sum(sin, 2π .* x),
        x -> prod(cos, x) + 0.5 * sum(abs2, x),
        x -> sum(xi -> tanh(3 * xi - 1), x),
    ]
    for K in kernels, (d, fn) in zip(2:4, testfuns)
        n = rand(15:30)
        X = rand(n, d)
        y = [fn(X[i, :]) for i in 1:n] .+ 0.05 .* randn(n)
        xs = X_to_svectors(X)
        thetas = [
            KernelHyperparameters(1.0, fill(0.5, d), 0.1),
            KernelHyperparameters(exp(randn()), exp.(randn(d)), exp(randn() - 2)),
            KernelHyperparameters(0.5, fill(20.0, d), 0.01),
        ]
        for v in (nothing, 0.001 .+ 0.02 .* rand(n)), θ in thetas
            flat, unflatten = ParameterHandling.value_flatten(as_namedtuple(θ))
            flat = Float64.(flat)
            loss = make_gp_loss(xs, y, K; jitter_term=jitter, known_noise_var=v) ∘ unflatten
            value, G = optimizer_objective(X, y, unflatten, flat, K, v)

            @test isapprox(value, loss(flat); rtol=1e-10)
            ## The value-only probe the line search uses agrees with the fused call.
            @test analytic_objective!(nothing, GPGradCache(n), X, y, unflatten, flat, K, v) == value
            ## Entry by entry, so that a small entry cannot hide behind a large one in a norm.
            G_zygote, G_differences = only(Zygote.gradient(loss, flat)), central_differences(loss, flat)
            @test all(isapprox.(G, G_zygote; rtol=1e-6, atol=1e-8))
            @test all(isapprox.(G, G_differences; rtol=1e-4, atol=1e-6))
        end
    end
end

@testset "the analytic gradient matches on each example's own training data" begin
    ## Small real training sets, built as step 2 builds them, with the known noise the
    ## production GP uses. Checked at the start values and at the optimum find_hyperparameters
    ## reaches from them, where real data run into flat directions (ANCOVA's unused factors
    ## end with lengthscales beyond 1e14) that the synthetic problems above do not reach.
    LinearAlgebra.BLAS.set_num_threads(1)
    examples_dir = joinpath(@__DIR__, "..", "..", "slurm", "julia_scripts", "examples")
    cases = [   # PowerT 27, 125 (also noise-free) and 512 (its largest) points, ANCOVA 32, 243 and 1024, Correlation 81 and 625
        ("PowerTExample", :restricted_noisy, 3, :random),
        ("PowerTExample", :restricted_noisy, 5, :lhs),
        ("PowerTExample", :restricted_noisy, 8, :grid_even),
        ("PowerTExample", :restricted_noise_free, 5, :random),   # nugget alone: K worst conditioned
        ("PowerANCOVAExample", :restricted_noisy, 2, :random),
        ("PowerANCOVAExample", :restricted_noisy, 3, :grid_uneven),
        ("PowerANCOVAExample", :restricted_noisy, 4, :random),
        ("CorrelationExample", :restricted_noisy, 3, :random),
        ("CorrelationExample", :restricted_noisy, 5, :lhs),
    ]

    @testset "$name, $n_per_dim levels, $DOE" for (name, tag, n_per_dim, DOE) in cases
        example = load_example(joinpath(examples_dir, "$name.jl"))
        config = only(c for (c, _) in Base.invokelatest(example.designs) if c.design_tag == tag)
        job = only(j for j in build_job_list(config) if j.dim_size == n_per_dim && j.run == 1 && j.DOE == DOE)
        training = Base.invokelatest(build_training_data_per_job, job, config,
            job_y_function(example.y_factory, job, config))
        prep = prep_fit(training, training, sample_hyperparameter_divs(FitGPConfig()))
        X, y, v = prep.train_s.X, prep.train_s.y, prep.known_noise_var
        @test (v === nothing) == (tag === :restricted_noise_free)   # known noise exactly where simulated
        for K in FitGPConfig().kernel_functions
            check_fit(X, y, K, v, first(prep.hyper_sets))
        end
    end
end

@testset "the analytic gradient on random functions with hundreds of points" begin
    ## Random smooth functions: sums of 5 sine waves with random directions, frequencies and phases.
    rng = Random.Xoshiro(31)
    for (n, d) in ((200, 2), (500, 5)), known_noise in (false, true)
        X = rand(rng, n, d)
        W, b, a = 3 .* randn(rng, 5, d), 2π .* rand(rng, 5), randn(rng, 5)
        y = [sum(a .* sin.(W * X[i, :] .+ b)) for i in 1:n] .+ 0.05 .* randn(rng, n)
        y .-= mean(y)
        v = known_noise ? 0.001 .+ 0.004 .* rand(rng, n) : nothing
        θ_start = KernelHyperparameters(var(y), fill(0.5, d), var(y) / 100)
        @testset "n = $n, d = $d, $(nameof(K)), known noise $known_noise" for K in FitGPConfig().kernel_functions
            check_fit(X, y, K, v, θ_start)
        end
    end
end

@testset "a fit with the analytic gradient converges, and find_hyperparameters picks it" begin
    ## A well-posed problem: the signal depends on every input, so every lengthscale is
    ## identified. And badly conditioned data (near-duplicate inputs) must still give a finite,
    ## non-increasing minimum.
    Random.seed!(2026)
    n, d = 30, 3
    X = rand(n, d)
    f(x) = sin(2π * x[1]) + 0.8 * cos(3 * x[2]) + 1.5 * x[3]^2
    y = [f(X[i, :]) for i in 1:n] .+ 0.05 .* randn(n)
    clustered = rand(3, d)[[mod1(i, 3) for i in 1:n], :] .+ 1e-3 .* randn(n, d)
    y_clustered = [f(clustered[i, :]) for i in 1:n] .+ 0.05 .* randn(n)
    θ_init = KernelHyperparameters(1.0, fill(0.5, d), 0.1)

    for K in (Matern32Kernel, Matern52Kernel, Matern72Kernel), (X_, y_) in ((X, y), (clustered, y_clustered))
        xs = X_to_svectors(X_)
        θ, result, fmin = optimize_loss_analytic(xs, y_, θ_init, K)
        @test isfinite(Optim.minimum(result))
        # The start is scored by Optim's minimum, which is the AbstractGPs objective there.
        @test fmin == Optim.minimum(result)
        @test isapprox(fmin, make_gp_loss(xs, y_, K)(as_namedtuple(θ)); rtol=1e-6)
        @test Optim.minimum(result) <= make_gp_loss(xs, y_, K)(as_namedtuple(θ_init)) + 1e-8
    end

    θ_best = find_hyperparameters(X_to_svectors(X), y, [θ_init], Matern52Kernel).θ
    @test θ_best isa KernelHyperparameters
    @test length(ParameterHandling.value.(θ_best.ℓ)) == d
end

@testset "optimizer coordinates are exactly log space (ε = 0), so the ×θ gradient is exact" begin

    ## The `×θ` factor of the analytic gradient (gp_nll_and_grad!) is the Jacobian d(value)/d(log-coord). It
    ## equals `value` exactly ONLY IF the constrained↔unconstrained map is pure exp/log, i.e.
    ##     value = exp(u),  u = log(value).
    ## `KernelHyperparameters` builds its Positives with `ParameterHandling.positive(x, exp, 0.0)`
    ## — ε is overridden to 0, so this holds. The library DEFAULT is ε = sqrt(eps), which would
    ## instead give value = exp(u) + ε  ⟹  Jacobian = value − ε, silently making the analytic
    ## gradient wrong (≈ ε/value, worst at small θ). The gradient's correctness depends on this,
    ## so we pin it here against the ACTUAL production transform (not a copy). A tiny value is
    ## included because a nonzero ε only shows up at small θ.
    vals = [1e-6, 0.15, 0.8, 3.0, 400.0]          # [σ2, ℓ_1, ℓ_2, ℓ_3, noise_var]
    θ = KernelHyperparameters(vals[1], vals[2:(end-1)], vals[end])
    flat, unflatten = ParameterHandling.value_flatten(as_namedtuple(θ))

    ## The optimizer's flat coordinate is EXACTLY log(value) (would be log(value − ε) if ε ≠ 0).
    @test isapprox(flat, log.(vals); rtol=1e-12)

    ## Round-trip recovers the values, and the transform Jacobian equals `value` to machine
    ## precision — the exact factor gp_nll_and_grad! uses to map the gradient into log space.
    allvals(u) = (nt=unflatten(u); vcat(nt.σ2, nt.ℓ..., nt.noise_var))
    @test isapprox(allvals(flat), vals; rtol=1e-12)

    h = 1e-6
    for i in eachindex(vals)
        up = copy(flat);
        up[i] += h
        dn = copy(flat);
        dn[i] -= h
        @test isapprox((allvals(up)[i] - allvals(dn)[i]) / (2h), vals[i]; rtol=1e-5)
    end
end

@testset "analytic guards: bad proposals → Inf value + sanitizable gradient" begin

    ## Same contract for the analytic kernel. gp_nll! (value only) returns Inf; gp_nll_and_grad!
    ## returns (Inf, NaN-sentinel) which the wrapper's sanitize_gradient! turns finite + nonzero.
    ## We also force a genuinely non-positive-definite covariance (two identical input rows, zero
    ## jitter) so the cholesky try/catch is exercised — the one failure mode `positive()` can never
    ## prevent, since it is a property of the whole matrix, not of any single hyperparameter.
    Random.seed!(12)
    X = rand(6, 3)
    y = rand(6)
    cache = GPGradCache(6)
    K = Matern52Kernel

    θ_good = (; σ2=1.0, ℓ=fill(0.5, 3), noise_var=0.1)
    nll_good, g_good = gp_nll_and_grad!(cache, X, θ_good, y, K)
    @test isfinite(nll_good) && all(isfinite, vcat(g_good.σ2, g_good.ℓ..., g_good.noise_var))

    bad_thetas = [
        ("σ2 = Inf", (; σ2=Inf, ℓ=fill(0.5, 3), noise_var=0.1)),
        ("σ2 = 0", (; σ2=0.0, ℓ=fill(0.5, 3), noise_var=0.1)),
        ("ℓ has a 0", (; σ2=1.0, ℓ=[0.0, 0.5, 0.5], noise_var=0.1)),
        ("noise = NaN", (; σ2=1.0, ℓ=fill(0.5, 3), noise_var=NaN)),
    ]

    for (name, θ) in bad_thetas
        @test gp_nll!(cache, X, θ, y, K) == Inf                 # value only: Inf, no throw ($name)

        nll, g = gp_nll_and_grad!(cache, X, θ, y, K)
        @test nll == Inf
        G = vcat(g.σ2, g.ℓ..., g.noise_var)                     # the NaN sentinel
        @test sanitize_gradient!(G)                             # flags the proposal as bad
        @test all(isfinite, G) && all(!iszero, G)               # finite + nonzero after sanitizing
    end

    ## Non-PD covariance: rows 1 and 2 identical ⇒ singular K; with jitter = 0 and noise ≈ 0 the
    ## cholesky cannot regularize it. The guard must turn the PosDefException into a clean Inf.
    Xdup = copy(X)
    Xdup[2, :] .= Xdup[1, :]
    θ_pd = (; σ2=1.0, ℓ=fill(0.5, 3), noise_var=floatmin(Float64))
    @test gp_nll!(cache, Xdup, θ_pd, y, K, 0.0) == Inf
    nll_pd, _ = gp_nll_and_grad!(cache, Xdup, θ_pd, y, K, 0.0)
    @test nll_pd == Inf
end

@testset "bad training data throws, instead of counting as a non-converged fit" begin
    ## Without the check, a NaN anywhere makes every proposal Inf, every start fails, and the fit
    ## would end as a FitFailure, which evaluation_or_failure records as non-convergence. These
    ## are ArgumentError / DimensionMismatch instead, which it rethrows.
    Random.seed!(5)
    n, d = 8, 2
    xs0 = X_to_svectors(rand(n, d))
    y0 = randn(n)
    v0 = fill(0.01, n)
    starts0 = [KernelHyperparameters(1.0, fill(0.5, d), 0.1)]
    fit_data(; xs=xs0, y=y0, v=v0, starts=starts0) = find_hyperparameters(xs, y, starts, Matern52Kernel; known_noise_var=v)
    xs, y, v = xs0, y0, v0

    @test fit_data().θ isa KernelHyperparameters                            # good data still fits
    @test_throws ArgumentError fit_data(y=[NaN; y[2:end]])
    @test_throws ArgumentError fit_data(y=[Inf; y[2:end]])
    @test_throws ArgumentError fit_data(xs=vcat([SVector(NaN, 0.5)], xs[2:end]))
    @test_throws ArgumentError fit_data(v=[NaN; v[2:end]])
    @test_throws ArgumentError fit_data(v=[-1e-3; v[2:end]])
    @test_throws DimensionMismatch fit_data(v=v[1:end-1])
    @test_throws DimensionMismatch fit_data(y=y[1:end-1])
    @test_throws DimensionMismatch fit_data(starts=[KernelHyperparameters(1.0, [0.5], 0.1)])

    ## Neither error type is swallowed as a failed fit.
    @test_throws ArgumentError SimulationStrategies.evaluation_or_failure(() -> fit_data(v=[NaN; v[2:end]]), Matern52Kernel)
end

@testset "analytic value-only probe returns clean Inf, never NaN" begin

    ## A degenerate value-only probe (e.g. unflatten([NaN, …]) ⇒ σ2 = NaN) makes gp_nll! return
    ## Inf, but snr_penalty(NaN) is NaN, so the old `gp_nll! + snr_penalty` returned Inf + NaN =
    ## NaN — which Optim's line search cannot order. `analytic_penalized_nll` guards this: it must
    ## return a finite-or-Inf value, never NaN. This pins the actual production value path.
    Random.seed!(99)
    X = rand(6, 3)
    yv = rand(6)
    cache = GPGradCache(6)
    K = Matern52Kernel

    ## Confirm the hazard is real: the raw penalty IS NaN on these proposals.
    bad_nts = [
        (; σ2=NaN, ℓ=fill(0.5, 3), noise_var=0.1),
        (; σ2=Inf, ℓ=fill(0.5, 3), noise_var=0.1),
        (; σ2=0.0, ℓ=fill(0.5, 3), noise_var=0.1),
        (; σ2=1.0, ℓ=[NaN, 0.5, 0.5], noise_var=0.1),
        (; σ2=1.0, ℓ=fill(0.5, 3), noise_var=NaN),
    ]
    for nt in bad_nts
        v = analytic_penalized_nll(cache, X, nt, yv, K, 1e-7)
        @test v == Inf            # clean, orderable rejection
        @test !isnan(v)           # explicitly: not the old NaN
    end

    ## A good proposal is unaffected: helper == gp_nll! + snr_penalty exactly.
    nt_good = (; σ2=1.0, ℓ=fill(0.5, 3), noise_var=0.1)
    v_good = analytic_penalized_nll(cache, X, nt_good, yv, K, 1e-7)
    @test isfinite(v_good)
    @test v_good == gp_nll!(cache, X, nt_good, yv, K, 1e-7) + snr_penalty(nt_good; jitter_term=1e-7)
end

@testset "analytic falls back to best finite candidate, not the initial point" begin

    ## The analytic wrapper records every finite proposal Optim evaluates and, if the final
    ## minimizer reconstructs to an invalid θ, falls back to the BEST finite candidate seen rather
    ## than the initial point (via GPOptimBestCandidate). Here we drive the record/fallback
    ## machinery directly so the contract is pinned without depending on Optim landing on a bad
    ## minimizer.
    θ_init = KernelHyperparameters(1.0, fill(0.5, 3), 0.1)
    flat_init, unflatten = ParameterHandling.value_flatten(as_namedtuple(θ_init))
    flat_init = Float64.(flat_init)

    best = GPOptimBestCandidate(flat_init)
    good_u = log.([2.0, 0.3, 0.7, 1.5, 0.05])   # a distinct, valid log-space point

    ## Non-finite values and non-improving values must be ignored; the good one must be kept.
    record_gp_candidate!(best, log.([9.0, 9.0, 9.0, 9.0, 9.0]), Inf)
    record_gp_candidate!(best, [NaN, 0.0, 0.0, 0.0, 0.0], 1.0)
    record_gp_candidate!(best, good_u, -42.0)
    record_gp_candidate!(best, log.([3.0, 3.0, 3.0, 3.0, 3.0]), 10.0)   # worse, ignored
    @test best.x == good_u
    @test best.value == -42.0

    ## With a BAD minimizer, reconstruction skips it and the initial, and picks the best candidate.
    θ_opt, chosen = first_valid_candidate(x -> kernel_hyperparameters_from_flat(unflatten, x),
        [NaN, 0.0, 0.0, 0.0, 0.0],   # the minimizer: invalid ⇒ rejected
        best.x,                      # the best finite candidate
        flat_init,                   # the start
    )
    @test chosen == 2
    @test isapprox(ParameterHandling.value(θ_opt.σ2), 2.0; rtol=1e-10)
    @test all(isapprox.(ParameterHandling.value.(θ_opt.ℓ), [0.3, 0.7, 1.5]; rtol=1e-10))
    @test isapprox(ParameterHandling.value(θ_opt.noise_var), 0.05; rtol=1e-10)
end

@testset "known per-point noise enters K only through the diagonal" begin

    ## Under :known_plus_nugget the covariance is
    ##     K_y = σ2·Kbase(ℓ) + diag(v) + (noise_var + jitter)·I
    ## with v the simulator-reported Monte Carlo variance. v is constant in every
    ## hyperparameter, so ∂K/∂θ is untouched and the whole gradient path is reused
    ## verbatim — these tests pin that down from both sides: a zero v must reproduce
    ## the homoscedastic value exactly, and a nonzero v must match K_y built by hand.
    Random.seed!(2024)
    n = 12
    xs = rand(n, 3)
    ℓ = [0.7, 1.3, 4.0]
    σ2 = 0.8
    noise_var = 0.05
    y = randn(n)
    θ = (; σ2, ℓ, noise_var)
    v = 0.001 .+ 0.05 .* rand(n)
    jitter = SimulationStrategies.GP_JITTER
    points = [xs[i, :] for i in 1:n]

    K = Matern32Kernel
    for K in [Matern32Kernel, Matern52Kernel, Matern72Kernel]

        ## No known noise and an all-zero known noise are the same model, so they must
        ## agree bit for bit.
        @test gp_nll!(GPGradCache(n), xs, θ, y, K, jitter, zeros(n)) ==
              gp_nll!(GPGradCache(n), xs, θ, y, K, jitter)

        ## Reference NLML of the explicitly assembled heteroscedastic K_y.
        Ky = σ2 .* kernelmatrix(with_lengthscale(K(), ℓ), points) .+
             Diagonal(v .+ (noise_var + jitter))
        C = cholesky(Symmetric(Ky))
        ref = 0.5 * dot(y, C \ y) + 0.5 * logdet(C) + n / 2 * log(2π)

        @test isapprox(gp_nll!(GPGradCache(n), xs, θ, y, K, jitter, v), ref; rtol=1e-12)

        ## The fused call must report the same value as the value-only probe.
        nll, _ = gp_nll_and_grad!(GPGradCache(n), xs, θ, y, K, jitter, v)
        @test isapprox(nll, ref; rtol=1e-12)
    end
end

@testset "SNR penalty reads the total noise, not the nugget alone" begin

    ## Under :known_plus_nugget the known noise is part of the noise the model assumes, so the
    ## ratio the penalty guards has to be formed against nugget + known noise. `noise_offset`
    ## must therefore be exactly equivalent to folding that mean into the nugget itself. 
    
    σ2, ℓ, nugget, offset = 2.0, [1.0], 1e-6, 5e-4

    with_offset = (; σ2, ℓ, noise_var=nugget)
    folded_in = (; σ2, ℓ, noise_var=nugget + offset)

    @test snr_penalty(with_offset; noise_offset=offset) == snr_penalty(folded_in)
    @test snr_penalty_gradient(with_offset; noise_offset=offset).noise_var ==
          snr_penalty_gradient(folded_in).noise_var
    @test snr_penalty_gradient(with_offset; noise_offset=offset).σ2 ==
          snr_penalty_gradient(folded_in).σ2

    ## A zero offset has to leave the homoscedastic penalty untouched.
    @test snr_penalty(with_offset; noise_offset=0.0) == snr_penalty(with_offset)

    ## More assumed noise is a lower SNR, so a smaller penalty.
    @test snr_penalty(with_offset; noise_offset=offset) < snr_penalty(with_offset; noise_offset=0.0)

    ## And the gradient still has to describe the value it penalizes: finite-difference the
    ## penalty in log(noise_var), the coordinate the optimizer actually moves.
    h = 1e-7
    pen(lnv) = snr_penalty((; σ2, ℓ, noise_var=exp(lnv)); noise_offset=offset)
    fd = (pen(log(nugget) + h) - pen(log(nugget) - h)) / (2h)
    g = snr_penalty_gradient(with_offset; noise_offset=offset)
    @test isapprox(g.noise_var * nugget, fd; rtol=1e-4)
end

@testset "K⁻¹ from potri is as accurate as C \\ I, also for an ill-conditioned K" begin
    ## The σ2 and noise entries of the gradient depend on K⁻¹ only. Reference: W = ααᵀ − K⁻¹ in
    ## BigFloat from the same K. Allowed: 10× the old C \ I's error, or n·cond(K)·eps.
    Random.seed!(7)
    n, d = 40, 3
    X = rand(n, d)
    y = sin.(2π .* X[:, 1]) .+ X[:, 2]
    jitter = SimulationStrategies.GP_JITTER
    for (ℓ, noise_var) in ((0.5, 0.1), (5.0, 1e-6), (50.0, 1e-7))   # cond(K) ≈ 2e2, 3e7, 2e8
        θ = (; σ2=1.0, ℓ=fill(ℓ, d), noise_var)
        _, g = gp_nll_and_grad!(GPGradCache(n), X, θ, y, Matern52Kernel, jitter)
        Kbase = kernelmatrix(with_lengthscale(Matern52Kernel(), θ.ℓ), RowVecs(X))
        K = Kbase + (noise_var + jitter) * I
        grads(W) = [-0.5 * dot(W, Kbase) * θ.σ2, -0.5 * tr(W) * noise_var]
        αb = big.(K) \ big.(y)
        ref = Float64.(grads(αb * αb' - inv(big.(K))))
        C = cholesky(Symmetric(K))
        α = C \ y
        old = grads(α * α' - C \ Matrix{Float64}(I, n, n))
        new = [g.σ2, g.noise_var]
        @test cond(K) > 1e6 || ℓ == 0.5
        @test all(abs.(new .- ref) .<= max.(10 .* abs.(old .- ref), n * cond(K) * eps() .* abs.(ref)))
    end
end
