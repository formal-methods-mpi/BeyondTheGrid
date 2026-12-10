@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
using SimulationStrategies: known_noise_var, prep_fit, find_sparse_hyperparameters, make_sparse_gp_loss, init_inducing_points, build_finite_gps, fit_sparse_gp_surrogate

@testset "fit_sparse_gp_surrogate predicts finite values and reuses the exact-GP downstream API" begin
    training_data = small_training_data()
    train_s = standardize(training_data)
    config = FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2, n_inducing=4)
    prep = prep_fit(training_data, training_data, sample_hyperparameter_divs(config))
    Xvec = X_to_svectors(prep.train_s.X)
    z_init = SimulationStrategies.init_inducing_points(Xvec, config.n_inducing, copy(config.inducing_seed))

    fit = fit_sparse_gp_surrogate(prep, Matern52Kernel, config, z_init)

    @test parameter_value(fit.θ.σ2) > 0
    @test parameter_value(fit.θ.noise_var) > 0
    @test all(parameter_value.(fit.θ.ℓ) .> 0)
    @test size(fit.z) == (config.n_inducing, size(Xvec[1], 1))

    predictions = predict_surrogate(fit.surrogate, Xvec)
    @test all(isfinite, predictions)

    ## Same evaluate_surrogate/predict_surrogate code path as the exact GP (no dispatch on
    ## FitSparseGPConfig anywhere downstream of the surrogate object itself).
    evaluation = evaluate_surrogate(fit.surrogate, training_data, train_s; return_surrogate=true)
    @test all(isfinite, evaluation.diff)
    @test evaluation.surrogate_obj === fit.surrogate
end

@testset "fit_and_evaluate(..., ::FitSparseGPConfig) wires into the standard dispatch" begin
    training_data = small_training_data()
    config = FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2, n_inducing=4,
        noise_model=:homoscedastic)

    results = fit_and_evaluate(training_data, training_data, config)

    @test length(results) == 1
    key = only(keys(results))
    @test endswith(String(key), "_sparse")
    evaluation = results[key]
    @test isfinite(error_metrics(evaluation).RMSE)
end

@testset "noise_model selects the covariance the sparse surrogate is built on" begin
    correlation_data, mcse = small_correlation_training_data()
    homoscedastic = FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2, n_inducing=4,
        noise_model=:homoscedastic)
    known = FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2, n_inducing=4,
        noise_model=:known_plus_nugget)
    prep = prep_fit(correlation_data, correlation_data, sample_hyperparameter_divs(homoscedastic))
    Xvec = X_to_svectors(prep.train_s.X)

    z_init = SimulationStrategies.init_inducing_points(Xvec, homoscedastic.n_inducing, copy(homoscedastic.inducing_seed))

    fit_homo = fit_sparse_gp_surrogate(prep, Matern52Kernel, homoscedastic, z_init)
    fit_known = fit_sparse_gp_surrogate(prep, Matern52Kernel, known, z_init)

    @test fit_homo.surrogate.Σy isa Real
    @test fit_known.surrogate.Σy ≈ mcse .^ 2 .+
          (parameter_value(fit_known.θ.noise_var) + SimulationStrategies.GP_JITTER)
end

@testset "init_inducing_points samples distinct training points within bounds" begin
    Xvec, _, n_dims = small_standardized_training_set()

    z = SimulationStrategies.init_inducing_points(Xvec, 4, Random.Xoshiro(3))
    @test size(z) == (4, n_dims)

    rows = [z[i, :] for i in axes(z, 1)]
    @test allunique(rows)
    @test all(row -> row in Vector.(Xvec), rows)
end

# Regression for the flat surface on the 8-D Sobol example: started from the exact GP's
# lengthscales (0.1-1 standardized units) every start of the sparse fit ended in the VFE
# bound's noise-only optimum -- σ² → 0, noise_var → var(y), converged in Optim's sense -- and
# the surrogate predicted the training mean everywhere. In ≥ 5 dimensions the inducing points
# are more than a unit apart, so the sparse starts have to be longer (hyperparameter_div_bounds).
@testset "sparse starts avoid the noise-only collapse in high dimensions" begin
    rng = Xoshiro(7)
    d, N, M = 8, 200, 16
    xs = [SVector{d,Float64}(sqrt(3) .* (2 .* rand(rng, d) .- 1)) for _ in 1:N]   # unit variance, like standardized inputs
    y = [sin(x[1]) + 0.5 * x[2]^2 + 0.3 * x[3] for x in xs]
    y .-= mean(y)
    Xmat = permutedims(reduce(hcat, xs))
    z = init_inducing_points(xs, M, Xoshiro(1))
    function prediction_sd(θ, z_fit)
        fx, fz = build_finite_gps(as_namedtuple(θ), Matern52Kernel, xs, z_fit)
        return std(mean(SimulationStrategies.posterior(SimulationStrategies.VFE(fz), fx, y), xs))
    end

    # A start from the exact GP's box (ℓ = sd / 4) collapses, and the fit says so.
    short_start = build_hyperparameter_sets(Xmat, y, [[4.0, 10.0]])
    θ_short, z_short, converged = @test_logs (:warn, r"noise-only solution") match_mode = :any find_sparse_hyperparameters(
        xs, y, short_start, Matern52Kernel, z; maxiter=300)
    @test SimulationStrategies.sparse_fit_collapsed(θ_short)
    @test !converged   # Optim may call it converged, the study does not
    @test prediction_sd(θ_short, z_short) < 1e-3 * std(y)

    # A start from the sparse box (ℓ = sd / 0.5 = 2 sd) does not. Whether it converges within
    # 300 iterations differs between machines (CI converges, others do not), so its
    # non-convergence warning is silenced, not tested.
    long_start = build_hyperparameter_sets(Xmat, y, [[0.5, 10.0]])
    θ_long, z_long = with_logger(NullLogger()) do
        find_sparse_hyperparameters(xs, y, long_start, Matern52Kernel, z; maxiter=300)
    end
    @test !SimulationStrategies.sparse_fit_collapsed(θ_long)
    @test prediction_sd(θ_long, z_long) > 0.5 * std(y)
end

# The whitened bound the fits optimize and AbstractGPs' own `elbo`, the reference built here,
# must be the same function of (θ, z): value and gradient.
import Zygote
# Through the package: AbstractGPs is a package dependency, not a test dependency.
using SimulationStrategies.AbstractGPs: logpdf

## The sparse objective of make_sparse_gp_loss with AbstractGPs' bound in place of the whitened
## one: -elbo(VFE(fz), fx, y) plus the same SNR penalty.
function reference_sparse_loss(xs, y, K; known_noise_var=nothing, jitter_term=SimulationStrategies.GP_JITTER)
    offset = known_noise_var === nothing ? 0.0 : mean(known_noise_var)
    return nt -> begin
        θ = (; σ2=nt.σ2, ℓ=nt.ℓ, noise_var=nt.noise_var)
        fx, fz = build_finite_gps(θ, K, xs, nt.z; jitter_term, known_noise_var)
        return -SimulationStrategies.elbo(SimulationStrategies.VFE(fz), fx, y) +
               SimulationStrategies.snr_penalty(θ; jitter_term, noise_offset=offset)
    end
end

@testset "whitened bound equals AbstractGPs' ELBO, with and without known noise" begin
    xs, y, d = small_standardized_training_set()
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    z = init_inducing_points(xs, 3, Xoshiro(4))
    nt = merge(as_namedtuple(θ), (; z))
    for known in (nothing, collect(range(0.001, 0.02; length=length(y))))
        # The full losses (bound + the shared SNR penalty) ...
        whitened = make_sparse_gp_loss(xs, y, Matern52Kernel; known_noise_var=known)
        reference = reference_sparse_loss(xs, y, Matern52Kernel; known_noise_var=known)
        @test whitened(nt) ≈ reference(nt) rtol = 1e-10
        # ... and the bare bounds, against AbstractGPs directly.
        fx, fz = build_finite_gps(as_namedtuple(θ), Matern52Kernel, xs, z; known_noise_var=known)
        v = known === nothing ? fill(parameter_value(θ.noise_var) + 1e-7, length(y)) :
            parameter_value(θ.noise_var) + 1e-7 .+ known
        @test SimulationStrategies.negative_elbo(fx, fz, xs, y, v) ≈
              -SimulationStrategies.elbo(SimulationStrategies.VFE(fz), fx, y) rtol = 1e-10
    end
end

@testset "whitened gradients match Zygote through AbstractGPs and finite differences" begin
    xs, y, d = small_standardized_training_set()
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    z = init_inducing_points(xs, 3, Xoshiro(4))
    packed, unpack = ParameterHandling.value_flatten(merge(as_namedtuple(θ), (; z)))
    objective = make_sparse_gp_loss(xs, y, Matern52Kernel) ∘ unpack
    gradient = only(Zygote.gradient(objective, packed))
    reference = only(Zygote.gradient(reference_sparse_loss(xs, y, Matern52Kernel) ∘ unpack, packed))
    # Same function, so the two reverse-mode gradients agree to rounding, entry by entry ...
    @test all(isapprox.(gradient, reference; rtol=1e-8, atol=1e-10))
    # ... and include the inducing coordinates (the last length(z) entries).
    @test any(!iszero, gradient[(end-length(z)+1):end])
    # Independent check of the whitened gradient: central differences on the packed loss.
    h = 1e-6
    finite_difference = map(eachindex(packed)) do i
        step = zeros(length(packed))
        step[i] = h
        (objective(packed + step) - objective(packed - step)) / (2h)
    end
    @test all(isapprox.(gradient, finite_difference; rtol=1e-4, atol=1e-6))
end

@testset "whitened bound recovers the exact marginal likelihood at Z = X" begin
    xs, y, d = small_standardized_training_set()
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    z = permutedims(reduce(hcat, xs))
    jitter = 1e-10
    fx, fz = build_finite_gps(as_namedtuple(θ), Matern52Kernel, xs, z; jitter_term=jitter)
    v = fill(parameter_value(θ.noise_var) + jitter, length(y))
    # With every training input as an inducing input, Q_ff = K_ff and the bound is tight.
    @test SimulationStrategies.negative_elbo(fx, fz, xs, y, v) ≈ -logpdf(fx, y) rtol = 1e-6
    # Away from that limit it is a bound: never below the exact negative log likelihood.
    # (fx and fz must come from one build_finite_gps call: AbstractGPs' cross-covariance
    # requires both finite GPs to share the same prior object.)
    small_z = init_inducing_points(xs, 3, Xoshiro(4))
    fx_small, fz_small = build_finite_gps(as_namedtuple(θ), Matern52Kernel, xs, small_z; jitter_term=jitter)
    @test SimulationStrategies.negative_elbo(fx_small, fz_small, xs, y, v) >= -logpdf(fx, y) - 1e-8
end

@testset "at Z = X the sparse posterior predicts as the exact one" begin
    xs, y, d = small_standardized_training_set()
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    jitter = 1e-10
    fx, fz = build_finite_gps(as_namedtuple(θ), Matern52Kernel, xs, permutedims(reduce(hcat, xs)); jitter_term=jitter)
    sparse = GPSurrogate(SimulationStrategies.posterior(SimulationStrategies.VFE(fz), fx, y), parameter_value(θ.noise_var) + jitter)
    exact = fit_single_gp_surrogate(xs, y, θ, Matern52Kernel; jitter_term=jitter)
    rng = Xoshiro(11)
    x_new = [SVector{d,Float64}(randn(rng, d)) for _ in 1:20]
    @test predict_surrogate(sparse, x_new) ≈ predict_surrogate(exact, x_new) rtol = 1e-5
    @test SimulationStrategies.predictive_var(sparse, x_new) ≈ SimulationStrategies.predictive_var(exact, x_new) rtol = 1e-5
end

@testset "a sparse GP with M = N - 1 inducing points fits like the exact GP" begin
    rng = Xoshiro(2026)
    function data(n)
        d, nn, α = 0.01 .+ 0.99 .* rand(rng, n), rand(rng, 10:200, n), 0.001 .+ 0.099 .* rand(rng, n)
        y = sin.(3 .* d) .+ 0.5 .* d .* nn ./ 100 .- 5 .* α
        return SimulationData(PowerTInput.(d, nn, α), SimulationStrategies.PowerTOutput.(y, nothing), SimulationJob(1, 2, 1, :random, :na))
    end
    training, test = data(60), data(200)
    exact = only(values(fit_and_evaluate(training, test, FitGPConfig(; kernel_functions=[Matern52Kernel]))))
    sparse = only(values(fit_and_evaluate(training, test, FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_inducing=59))))
    # The exact GP learns the surface (an NRMSE of 1 is the mean's), so that two equally broken
    # fits cannot pass, and the sparse one predicts within 5% of the truth's sd of it.
    @test error_metrics(exact).NRMSE < 0.2
    @test sqrt(mean(abs2, sparse.diff .- exact.diff)) / exact.sd_truth < 0.05
end

# The point checks above use one dataset, one θ, one z and one kernel. The identity between
# the two forms has to hold for every input, so sweep the things that could break it or its
# numerics: every kernel with an analytic exact-GP gradient, 1 <= M <= N, inducing points on
# and off the training inputs, scalar and wide-range known noise, jitter, and hyperparameters
# spanning several orders of magnitude. Trials that are numerically infeasible for either
# form (a Cholesky that fails, a nonfinite bound) are skipped and counted, not hidden.
@testset "whitened and AbstractGPs forms agree across random kernels, sizes and hyperparameters" begin
    rng = Xoshiro(2026)
    kernels = (RBFKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel, Matern72Kernel)
    n_trials, n_valid = 60, 0
    for trial in 1:n_trials
        N = rand(rng, 4:40)
        d = rand(rng, 1:4)
        M = rand(rng, (1, N, rand(rng, 1:N)))          # edge cases M=1 and M=N get a third of the draws
        K = rand(rng, kernels)
        xs = [SVector{d,Float64}(randn(rng, d)) for _ in 1:N]
        y = randn(rng, N) .* exp(randn(rng))            # random output scale
        θ = KernelHyperparameters(exp(1.5randn(rng)), exp.(0.7 .* randn(rng, d)), exp(randn(rng) - 3))
        z = init_inducing_points(xs, M, rng)
        rand(rng, Bool) && (z = z .+ 0.05 .* randn(rng, M, d))   # off the training inputs half the time
        known = rand(rng, Bool) ? nothing : exp.(2 .* randn(rng, N) .- 4)   # spans ~4 orders of magnitude
        jitter = 10.0^rand(rng, -8:-5)

        packed, unpack = ParameterHandling.value_flatten(merge(as_namedtuple(θ), (; z)))
        losses = (make_sparse_gp_loss(xs, y, K; known_noise_var=known, jitter_term=jitter),
                  reference_sparse_loss(xs, y, K; known_noise_var=known, jitter_term=jitter))
        results = map(losses) do sparse_loss
            loss = sparse_loss ∘ unpack
            try
                value, gradient = Zygote.withgradient(loss, packed)
                isfinite(value) && all(isfinite, only(gradient)) ? (value, only(gradient)) : nothing
            catch err
                err isa LinearAlgebra.PosDefException || err isa DomainError || rethrow()
                nothing
            end
        end
        # Both forms should agree on feasibility too: one failing while the other succeeds
        # would be a difference in the computation, not in the problem.
        @test (results[1] === nothing) == (results[2] === nothing)
        any(r -> r === nothing, results) && continue
        n_valid += 1
        (vw, gw), (vz, gz) = results
        @test vw ≈ vz rtol = 1e-8
        @test all(isapprox.(gw, gz; rtol=1e-6, atol=1e-8 * max(1.0, maximum(abs, gz))))
    end
    @test n_valid >= 0.9 * n_trials
end

@testset "a sparse fit lowers its bound" begin
    xs, y, d = small_standardized_training_set()
    set_single_blas_thread!()
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    z = init_inducing_points(xs, 3, Xoshiro(4))
    θ_fit, z_fit = @test_logs (:warn, r"did not converge") find_sparse_hyperparameters(
        xs, y, [θ], Matern52Kernel, z; maxiter=20)
    loss = make_sparse_gp_loss(xs, y, Matern52Kernel)
    @test loss(merge(as_namedtuple(θ_fit), (; z=z_fit))) < loss(merge(as_namedtuple(θ), (; z)))
end

@testset "a K_uu that is not positive definite rejects the proposal instead of ending the fit" begin
    xs, y, d = small_standardized_training_set()
    set_single_blas_thread!()
    z = init_inducing_points(xs, 3, Xoshiro(4))
    z[2, :] .= z[1, :]
    θ = KernelHyperparameters(1.0, ones(d), 0.05)
    @test make_sparse_gp_loss(xs, y, Matern52Kernel; jitter_term=0.0)(merge(as_namedtuple(θ), (; z))) == Inf
    ## From this start (K_uu ≈ σ2·ones, the jitter lost in rounding), a line-search probe fails the
    ## Cholesky; that used to throw a PosDefException out of the optimizer, ending both starts.
    θ_singular = KernelHyperparameters(1e12, fill(1e12, d), 0.05)
    fit = find_sparse_hyperparameters(xs, y, [θ_singular, θ], Matern52Kernel, init_inducing_points(xs, 3, Xoshiro(4)))
    @test fit.converged
end

@testset "whitened gradient memory stays linear in N" begin
    rng = Xoshiro(81)
    xs = [SVector{3,Float64}(randn(rng, 3)) for _ in 1:2000]
    y = randn(rng, length(xs))
    θ = KernelHyperparameters(1.0, ones(3), 0.05)
    z = init_inducing_points(xs, 8, Xoshiro(4))
    p, unpack = ParameterHandling.value_flatten(merge(as_namedtuple(θ), (; z)))
    objective = make_sparse_gp_loss(xs, y, Matern52Kernel) ∘ unpack
    # Equivalence at a realistic size, not just on the six-point fixture.
    reference = reference_sparse_loss(xs, y, Matern52Kernel) ∘ unpack
    value, gradient = Zygote.withgradient(objective, p)
    reference_value, reference_gradient = Zygote.withgradient(reference, p)
    @test value ≈ reference_value rtol = 1e-9
    @test only(gradient) ≈ only(reference_gradient) rtol = 1e-7
    bytes = @allocated Zygote.gradient(objective, p)
    # Measured 21 MiB for the whitened form versus 143 MiB through AbstractGPs' elbo at this N. One dense
    # 2000×2000 Float64 matrix is 30.5 MiB, so a bound below 21 + 30.5 catches a single
    # reintroduced N×N adjoint.
    @test bytes < 40 * 1024^2
end

#########################################################
## Hand-written kernel-matrix pullback (gradient=:analytic)
#########################################################
# The default sparse loss differentiates K_uu and K_uf by hand (`ard_kernelmatrix`). The tests
# above already compare that default against AbstractGPs' bound through Zygote. These check the
# pullback on its own, against Zygote through KernelFunctions and against central differences,
# and the two settings of `gradient` against each other at a Sobol-like size.

## Central differences of a scalar function of one array (vector or matrix), one entry at a time
## (linear order); gp_gradients_test.jl's `central_differences` takes vectors only.
function array_central_differences(f, x::AbstractArray; h=1e-6)
    return map(eachindex(x)) do i
        step = zero(x)
        step[i] = h
        (f(x + step) - f(x - step)) / (2h)
    end
end

@testset "hand-written kernel-matrix pullback matches Zygote and central differences" begin
    rng = Xoshiro(515)
    kernels = (RBFKernel, Matern12Kernel, Matern32Kernel, Matern52Kernel, Matern72Kernel)
    for K in kernels, on_points in (false, true)
        d, N = rand(rng, 1:7), rand(rng, 5:30)
        M = rand(rng, 2:min(12, N))
        xs = [SVector{d,Float64}(randn(rng, d)) for _ in 1:N]
        # On the training points, as every fit starts (init_inducing_points), or off them.
        z = on_points ? permutedims(reduce(hcat, xs[1:M])) : randn(rng, M, d)
        ℓ = exp.(0.5 .* randn(rng, d))
        # Asymmetric weights: the pullback must not assume a symmetric Δ.
        W_uf, W_uu = randn(rng, M, N), randn(rng, M, M)
        hand_uf = (ℓ, z) -> sum(W_uf .* SimulationStrategies.ard_kernelmatrix(K, ℓ, z, xs))
        hand_uu = (ℓ, z) -> sum(W_uu .* SimulationStrategies.ard_kernelmatrix(K, ℓ, z))
        ref_uf = (ℓ, z) -> sum(W_uf .* kernelmatrix(with_lengthscale(K(), ℓ), X_to_svectors(z), xs))
        ref_uu = (ℓ, z) -> sum(W_uu .* kernelmatrix(with_lengthscale(K(), ℓ), X_to_svectors(z)))
        for (hand, ref) in ((hand_uf, ref_uf), (hand_uu, ref_uu))
            # Same values: both are KernelFunctions' kernelmatrix.
            @test hand(ℓ, z) ≈ ref(ℓ, z) rtol = 1e-14
            g_hand = Zygote.gradient(hand, ℓ, z)
            g_ref = Zygote.gradient(ref, ℓ, z)
            @test g_hand[1] ≈ g_ref[1] rtol = 1e-9 atol = 1e-12
            @test g_hand[2] ≈ g_ref[2] rtol = 1e-9 atol = 1e-12
            # Independent of Zygote: central differences, where the kernel is smooth (Matérn-1/2
            # has a kink at r = 0, which the on-point case sits on).
            if !(on_points && K === Matern12Kernel)
                @test g_hand[1] ≈ array_central_differences(l -> hand(l, z), ℓ) rtol = 1e-5 atol = 1e-7
                @test vec(g_hand[2]) ≈ array_central_differences(zz -> hand(ℓ, zz), z) rtol = 1e-5 atol = 1e-7
            end
        end
    end
end

@testset "gradient=:analytic and :zygote give the same loss and gradient at a Sobol-like size" begin
    rng = Xoshiro(626)
    d, N, M = 7, 400, 24
    xs = [SVector{d,Float64}(2 .* rand(rng, d) .- 1) for _ in 1:N]
    y = [sin(3x[1]) + x[2]^2 + 0.5 * x[3] * x[4] for x in xs]
    y .-= mean(y)
    θ = KernelHyperparameters(0.8, fill(1.5, d), 0.01)
    z = init_inducing_points(xs, M, Xoshiro(5)) .+ 0.01 .* randn(rng, M, d)
    packed, unpack = ParameterHandling.value_flatten(merge(as_namedtuple(θ), (; z)))
    for K in (Matern12Kernel, Matern32Kernel, Matern52Kernel), known in (nothing, exp.(randn(rng, N) .- 5))
        analytic = make_sparse_gp_loss(xs, y, K; known_noise_var=known, gradient=:analytic) ∘ unpack
        zygote = make_sparse_gp_loss(xs, y, K; known_noise_var=known, gradient=:zygote) ∘ unpack
        value_analytic, gradient_analytic = Zygote.withgradient(analytic, packed)
        value_zygote, gradient_zygote = Zygote.withgradient(zygote, packed)
        @test value_analytic ≈ value_zygote rtol = 1e-12
        @test only(gradient_analytic) ≈ only(gradient_zygote) rtol = 1e-8
        # The point of the hand-written pullback: far less memory per gradient. One call each
        # first, so that compilation is not counted.
        Zygote.gradient(analytic, packed)
        Zygote.gradient(zygote, packed)
        bytes_analytic = @allocated Zygote.gradient(analytic, packed)
        bytes_zygote = @allocated Zygote.gradient(zygote, packed)
        @test bytes_analytic < bytes_zygote / 2
    end
end

@testset "gradient=:analytic matches entry by entry on Sobol's own data, at the start and after the fit" begin
    ## The smallest Sobol training set (3^7 = 2187 points), built as step 2 builds it, with the
    ## study's 768 inducing points, known noise and primary kernel.
    examples_dir = joinpath(@__DIR__, "..", "..", "slurm", "julia_scripts", "examples")
    example = load_example(joinpath(examples_dir, "SobolExample.jl"))
    config = only(c for (c, _) in Base.invokelatest(example.designs) if c.design_tag == :graded_noisy)
    job = only(j for j in build_job_list(config) if j.dim_size == 3 && j.run == 1 && j.DOE == :lhs)
    training = Base.invokelatest(build_training_data_per_job, job, config,
        job_y_function(example.y_factory, job, config))
    fit_config = FitSparseGPConfig()
    prep = prep_fit(training, training, sample_hyperparameter_divs(fit_config))
    xs, y, v = X_to_svectors(prep.train_s.X), prep.train_s.y, prep.known_noise_var
    N, K = length(xs), Matern52Kernel
    z_init = init_inducing_points(xs, fit_config.n_inducing, copy(fit_config.inducing_seed))
    θ_start = first(prep.hyper_sets)
    ## Capped at 500 iterations for time, so it warns that it did not converge; any point will do here.
    fit = with_logger(NullLogger()) do
        find_sparse_hyperparameters(xs, y, [θ_start], K, z_init; known_noise_var=v, maxiter=500)
    end

    rng, h = Xoshiro(7), 1e-4
    for (θ, z) in ((θ_start, z_init), (fit.θ, fit.z))
        packed, unpack = ParameterHandling.value_flatten(merge(as_namedtuple(θ), (; z)))
        analytic = make_sparse_gp_loss(xs, y, K; known_noise_var=v) ∘ unpack
        zygote = make_sparse_gp_loss(xs, y, K; known_noise_var=v, gradient=:zygote) ∘ unpack
        @test analytic(packed) ≈ zygote(packed) rtol = 1e-10
        G, G_zygote = only(Zygote.gradient(analytic, packed)), only(Zygote.gradient(zygote, packed))
        for k in eachindex(G)   # one test per entry, so a failure prints both numbers
            @test isapprox(G[k], G_zygote[k]; rtol=1e-6, atol=1e-8 * N)
        end
        ## Central differences of the loss: every hyperparameter and 20 random inducing-point coordinates.
        p = length(packed) - length(z)
        for k in [1:p; p .+ rand(rng, 1:length(z), 20)]
            step = h .* (eachindex(packed) .== k)
            fd = (analytic(packed .+ step) - analytic(packed .- step)) / (2h)
            @test isapprox(G[k], fd; rtol=1e-4, atol=1e-7 * N)
        end
    end
end

@testset "the gradient setting is checked and passed through" begin
    xs, y, d = small_standardized_training_set()
    @test FitSparseGPConfig().gradient === :analytic
    @test_throws ArgumentError make_sparse_gp_loss(xs, y, Matern52Kernel; gradient=:enzyme)
    # Both settings fit through the whole pipeline.
    training_data = small_training_data()
    for gradient in (:analytic, :zygote)
        config = FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=1, n_inducing=4,
            maxiter=50, gradient)
        results = with_logger(NullLogger()) do
            fit_and_evaluate(training_data, training_data, config)
        end
        @test all(isfinite, only(values(results)).diff)
    end
end
