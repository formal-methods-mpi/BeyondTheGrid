@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
@testset "invalid hyperparameters and bounds are rejected" begin
    xs = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    y = [0.5, 1.5, 2.5]
    xs_vec = X_to_svectors(xs)
    hyper_sets = build_hyperparameter_sets(xs, y, exact_gp_divs(3, 1))

    # KernelHyperparameters must be strictly positive.
    @test_throws ArgumentError KernelHyperparameters(1.0, [1.0, 1.0], 0.0)
    @test_throws ArgumentError KernelHyperparameters(-1.0, [1.0, 1.0], 1.0)
    @test_throws ArgumentError KernelHyperparameters(1.0, [1.0, Inf], 1.0)
    @test_throws ArgumentError KernelHyperparameters(xs, fill(1.0, length(y)))
    @test_throws ArgumentError KernelHyperparameters(fill(1.0, size(xs)), y)
    @test_throws ArgumentError KernelHyperparameters(xs, y; ℓ_div=0.0)
    @test_throws ArgumentError KernelHyperparameters(xs, y; noise_div=0.0)
end


@testset "make_gp_loss applies its penalty only at extreme SNR" begin
    xs_vec, y_s, n_dims = small_standardized_training_set()

    loss_no_jitter = make_gp_loss(xs_vec, y_s, Matern52Kernel; jitter_term=0.0)
    loss_jitter = make_gp_loss(xs_vec, y_s, Matern52Kernel; jitter_term=1e-7)

    # Collapsed noise: with jitter_term=0 the effective SNR ~ 1/√noise_var ≫ maxSNR, so the
    # penalty detonates. A jitter_term=1e-7 floors the denominator, capping SNR below maxSNR
    # and keeping the penalty dormant.
    θ_low_noise = as_namedtuple(KernelHyperparameters(1.0, fill(1.0, n_dims), 1e-12))
    @test loss_no_jitter(θ_low_noise) - loss_jitter(θ_low_noise) > 1e3

    # Moderate noise keeps SNR well below maxSNR, so the penalty stays dormant either way.
    θ_moderate = as_namedtuple(KernelHyperparameters(1.0, fill(1.0, n_dims), 1e-2))
    @test isapprox(loss_no_jitter(θ_moderate), loss_jitter(θ_moderate); rtol=1e-3)
end



# Optimizer parity and input validation

@testset "find_hyperparameters returns the lowest-loss of several starts" begin
    xs = [1.0 2.5; 3.1 4.0; 5.0 8.0]
    y = [0.5, 1.5, 2.5]
    xs_vec = X_to_svectors(xs)
    hyperparameter_sets = [
        KernelHyperparameters(xs, y, ℓ_div=5.0, noise_div=9.0),
        KernelHyperparameters(xs, y, ℓ_div=19.0, noise_div=2.0),
    ]

    loss = make_gp_loss(xs_vec, y, RBFKernel)
    objective(θ) = loss(as_namedtuple(θ))

    θ_best = find_hyperparameters(xs_vec, y, hyperparameter_sets, RBFKernel).θ

    # One ARD lengthscale per input dimension, whatever the data width is.
    @test length(parameter_value(θ_best.ℓ)) == size(xs, 2)

    # Optimizing each start on its own and keeping the better result must reproduce what the
    # multi-start call returns -- this exercises the argmin-over-starts selection itself,
    # rather than only checking that *some* start came back.
    per_start = [find_hyperparameters(xs_vec, y, [set], RBFKernel).θ for set in hyperparameter_sets]
    winner = argmin(i -> objective(per_start[i]), eachindex(per_start))

    @test objective(θ_best) ≈ objective(per_start[winner])
    @test objective(θ_best) <= minimum(objective, per_start) + 1e-8
end


@testset "best_start picks the lowest finite fit, and a failed start throws its own error" begin
    starts = [KernelHyperparameters(1.0, [1.0], noise) for noise in (0.1, 0.2, 0.3)]
    best(fit) = SimulationStrategies.best_start(start -> fit(findfirst(==(start), starts)), starts, Matern52Kernel)

    i, results = best(k -> (; fmin=(Inf, 0.2, 0.3)[k]))
    @test i == 2 && [r.fmin for r in results] == [Inf, 0.2, 0.3]
    @test_throws SimulationStrategies.FitFailure best(k -> (; fmin=Inf))
    # Not the task's TaskFailedException: evaluation_or_failure goes by the type.
    @test_throws PosDefException best(k -> k == 2 ? throw(PosDefException(1)) : (; fmin=1.0))
end


@testset "find_hyperparameters warns, and reports, when the chosen run does not converge" begin
    set_single_blas_thread!()

    xs_vec, y_s, _ = small_standardized_training_set()
    Xmat_s = permutedims(reduce(hcat, xs_vec))
    hyper_sets = build_hyperparameter_sets(Xmat_s, y_s, [[5.0, 10.0]])

    # A normal fit converges -> no warning.
    @test (@test_logs find_hyperparameters(xs_vec, y_s, hyper_sets, Matern52Kernel)).converged

    # maxiter=1 forces the chosen run to fail -> exactly one warning for it.
    @test !(@test_logs (:warn, r"did not converge") find_hyperparameters(
        xs_vec, y_s, hyper_sets, Matern52Kernel;
        label=(note="forced",), maxiter=1,
    )).converged
end
