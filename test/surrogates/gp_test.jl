@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
using SimulationStrategies: known_noise_var, prep_fit, fit_gp_surrogate, gp_noise_var, power_noise_var, outcome_noise_var
@testset "FitGPConfig stores every keyword argument" begin
    seed = Random.Xoshiro(9876)
    config = FitGPConfig(
        n_hyperparameter_starts=3,
        hyperparameter_seed=seed,
        kernel_functions=[RBFKernel, Matern32Kernel],
        return_surrogate=true,
        maxiter=17,
        noise_model=:known_plus_nugget,
        show_trace=true,
    )

    @test config.n_hyperparameter_starts == 3
    @test config.hyperparameter_seed === seed
    @test config.kernel_functions == [RBFKernel, Matern32Kernel]
    @test config.return_surrogate
    @test config.maxiter == 17
    @test config.noise_model == :known_plus_nugget
    @test config.show_trace
end

@testset "fit_single_gp_surrogate predicts in standardized and raw coordinates" begin
    training_data = small_training_data()
    train_s = standardize(training_data)
    Xmat_s, y_s = train_s.X, train_s.y
    xs_vec = X_to_svectors(Xmat_s)
    hyperparameters = KernelHyperparameters(Xmat_s, y_s; ℓ_div=2.0, noise_div=10.0)

    post = fit_single_gp_surrogate(xs_vec, y_s, hyperparameters, RBFKernel)
    standardized_predictions = predict_surrogate(post, xs_vec)
    raw_coordinate_predictions = SimulationStrategies.predict_surrogate(
        post, training_data.X, train_s.scale,
    )

    @test all(isfinite, standardized_predictions)
    @test raw_coordinate_predictions ≈ standardized_predictions
end

@testset "evaluate_surrogate reports per-point errors and exact summary statistics" begin
    training_data = small_training_data()
    train_s = standardize(training_data)
    Xmat_s, y_s = train_s.X, train_s.y
    xs_vec = X_to_svectors(Xmat_s)
    hyperparameters = KernelHyperparameters(Xmat_s, y_s; ℓ_div=2.0, noise_div=10.0)
    post = fit_single_gp_surrogate(xs_vec, y_s, hyperparameters, RBFKernel)

    evaluation = evaluate_surrogate(post, training_data, train_s; return_surrogate=true)
    predictions = predict_surrogate(post, xs_vec)
    expected_diff = predictions .- y_s

    # The errors are in the caller's original units, not the standardized ones the model
    # predicts in -- so the estimates are the raw-scale counterparts of `predictions`
    # (the errors themselves are unaffected: re-centering by mean_y cancels).
    @test evaluation.diff ≈ expected_diff
    @test pointwise_errors(evaluation, training_data).estimated ≈ predictions .+ train_s.scale.mean_y
    m = error_metrics(evaluation)
    @test m.MSE ≈ mean(abs2, expected_diff)
    @test m.RMSE ≈ sqrt(mean(abs2, expected_diff))
    @test m.NRMSE ≈ m.RMSE / std(outcome.(training_data.Y))
    @test m.MaxAbsError ≈ maximum(abs, expected_diff)
    @test m.MeanDiff ≈ mean(expected_diff)
    @test m.MAE ≈ mean(abs, expected_diff)
    @test m.SDError ≈ std(expected_diff)
    # A deterministic truth adds no variance: pred_sd is the GP's own predictive SD.
    @test evaluation.pred_sd ≈ sqrt.(max.(var(post.gp_posterior(xs_vec)), 0.0))
    @test m.MeanZ2 ≈ mean(abs2, expected_diff ./ evaluation.pred_sd)
    @test evaluation.surrogate_obj === post
    @test evaluate_surrogate(post, training_data, train_s).surrogate_obj === nothing
end


############
# End-to-end fitting pipeline

@testset "known_noise_var reads the simulator's own precision, or reports none" begin
    ## small_training_data() is built from a deterministic power variant (reps === nothing),
    ## so there is nothing to hand the GP and the fit has to stay homoscedastic.
    @test known_noise_var(small_training_data().Y) === nothing

    correlation_data, mcse = small_correlation_training_data()
    @test known_noise_var(correlation_data.Y) ≈ mcse .^ 2

    ## outcome_noise_var is a *variance*, and mcse_mse is a standard error.
    @test outcome_noise_var(correlation_data.Y[1]) == correlation_data.Y[1].mcse_mse^2

    ## A simulated power point reports its own precision from the rep count instead.
    simulated = SimulationStrategies.PowerTOutput(0.4, 500)
    @test outcome_noise_var(simulated) == power_noise_var(0.4, 500)
    @test known_noise_var([simulated, SimulationStrategies.PowerTOutput(0.6, 500)]) ≈
          [power_noise_var(0.4, 500), power_noise_var(0.6, 500)]

    ## One deterministic point among simulated ones leaves the whole design without a
    ## known-noise diagonal, rather than silently claiming that point is noise-free.
    @test known_noise_var([simulated, SimulationStrategies.PowerTOutput(0.6, nothing)]) === nothing
end

@testset "power_noise_var stays positive at the edges of the power surface" begin
    ## The raw plug-in p̂(1-p̂)/reps is exactly 0 at p̂ = 0 and p̂ = 1, which would tell the
    ## GP those points were observed without noise. The shrunk estimator must not.
    for reps in (2, 10, 1000)
        @test power_noise_var(0.0, reps) > 0
        @test power_noise_var(1.0, reps) > 0
    end

    ## Away from the boundary it still tracks the raw formula closely, and shrinks like 1/reps.
    @test isapprox(power_noise_var(0.5, 1000), 0.25 / 1000; rtol=0.01)
    @test power_noise_var(0.5, 4000) < power_noise_var(0.5, 1000)

    ## Widest at p = 1/2, narrowing toward either edge, as a Bernoulli variance should.
    @test power_noise_var(0.5, 200) > power_noise_var(0.2, 200) > power_noise_var(0.02, 200)
end

@testset "prep_fit carries the per-point noise on the fitted scale" begin
    ## standardize only centres y (it never divides by sd(y)), so the variances travel into
    ## the GP's coordinate system unchanged. If that ever stops being true this test fails
    ## and the noise has to be rescaled by sd(y)^2.
    correlation_data, mcse = small_correlation_training_data()
    divs = exact_gp_divs(11, 2)
    prep = prep_fit(correlation_data, correlation_data, divs)

    @test prep.known_noise_var ≈ mcse .^ 2
    @test prep_fit(small_training_data(), small_training_data(), divs).known_noise_var === nothing
end

@testset "noise_model selects the covariance the surrogate is built on" begin
    correlation_data, mcse = small_correlation_training_data()
    divs = exact_gp_divs(11, 2)
    prep = prep_fit(correlation_data, correlation_data, divs)

    homoscedastic = FitGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2,
        noise_model=:homoscedastic)
    known = FitGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2,
        noise_model=:known_plus_nugget)

    fit_homo = fit_gp_surrogate(prep, Matern52Kernel, homoscedastic)
    fit_known = fit_gp_surrogate(prep, Matern52Kernel, known)

    ## One nugget for everyone vs. diag(v) + nugget: AbstractGPs takes the vector as a
    ## diagonal covariance, so the difference is visible directly on Σy.
    @test fit_homo.surrogate.Σy isa Real
    @test fit_known.surrogate.Σy ≈ mcse .^ 2 .+
          (parameter_value(fit_known.θ.noise_var) + SimulationStrategies.GP_JITTER)

    ## Both fits have to be usable, and they must not be the same surrogate -- if the known
    ## noise were silently dropped the predictions would coincide.
    xs = X_to_svectors(prep.train_s.X)
    @test all(isfinite, predict_surrogate(fit_homo.surrogate, xs))
    @test all(isfinite, predict_surrogate(fit_known.surrogate, xs))
    @test !isapprox(predict_surrogate(fit_known.surrogate, xs), predict_surrogate(fit_homo.surrogate, xs), atol = 1e-3)
end

@testset ":known_plus_nugget falls back when the simulator reports no precision" begin
    ## The power examples opt in to nothing: asking for the known-noise model on outputs
    ## that carry no mcse must quietly give the homoscedastic fit rather than throwing.
    divs = exact_gp_divs(11, 2)
    prep = prep_fit(small_training_data(), small_training_data(), divs)
    config = FitGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=2,
        noise_model=:known_plus_nugget)

    @test fit_gp_surrogate(prep, Matern52Kernel, config).surrogate.Σy isa Real
end

@testset "gp_noise_var follows the noise model and rejects an unknown one" begin
    data = small_training_data()
    prep = prep_fit(data, data, exact_gp_divs(11, 2))

    @test gp_noise_var(FitGPConfig(noise_model=:homoscedastic), prep) === nothing
    @test gp_noise_var(FitGPConfig(noise_model=:known_plus_nugget), prep) === prep.known_noise_var
    @test_throws "noise_model must be" gp_noise_var(FitGPConfig(noise_model=:heteroscedastic), prep)
    @test_throws "noise_model must be" gp_noise_var(FitSparseGPConfig(noise_model=:heteroscedastic), prep)
end
