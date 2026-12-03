using Test
using DataFrames, KernelFunctions, LinearAlgebra
using Random, SimulationStrategies, StaticArrays, Statistics
using SimulationStrategies: prep_fit, fit_neural_surrogate, neural_model
using Flux

@testset "FitNeuralNetConfig stores neural network seed" begin
    seed = Random.Xoshiro(9876)
    config = FitNeuralNetConfig(
        neural_network_seed=seed,
        return_surrogate=true,
        n_epochs=17,
    )

    @test config.neural_network_seed === seed
    @test config.return_surrogate
    @test config.n_epochs == 17
end

####################################################################################################
## Minimal data for a neural surrogate fit ####
###############################################

## Same shape and seeds as xgboost_test.jl, so the two families are exercised on
## identical data. Deliberately tiny (one DOE, one run, 3^3 = 27 training points)
## and purely analytical, so nothing here depends on an empirical simulation.

const NN_LOWER = PowerTInput(0.01, 10, 0.001)
const NN_UPPER = PowerTInput(1.0, 200, 0.1)

nn_config = StudyConfig(
    lower_bounds=NN_LOWER,
    upper_bounds=NN_UPPER,
    n_per_dim=3:3,
    n_training_runs=1,
    n_emp=20,
    n_test_points=30,
    master_seed=1985,
    DOEs=[:random],
    design_tag=:neuralnet_minimal,
    y_kind=:analytical,
)

nn_y_function = power_t(:analytical)
nn_test_data = build_test_data(nn_config, nn_config.n_test_points, nn_y_function)

nn_job = SimulationJob(1, 3, 1, :random, :analytical)
nn_training_data_point = build_training_data_per_job(nn_job, nn_config, nn_y_function)

# Short run: these tests check wiring and the two shape pitfalls of the net, not accuracy.
# Early stopping gets its own testset below.
quick_nn_config(seed=1) = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(seed), n_epochs=2000, patience=100)
nn_fit_config = quick_nn_config()

####################################################################################################
## Fitting ####
###############

nn_fit_results = fit_and_evaluate(nn_training_data_point, nn_test_data, nn_fit_config)

@testset "Neural surrogate: fit_and_evaluate" begin
    # No kernel to vary, so exactly one evaluation, keyed by the surrogate family.
    @test collect(keys(nn_fit_results)) == [:neuralnet]

    evaluation = nn_fit_results[:neuralnet]
    @test evaluation isa SimulationStrategies.SurrogateEvaluation
    @test isfinite(error_metrics(evaluation).RMSE)
    @test error_metrics(evaluation).RMSE > 0
    @test length(evaluation.diff) == nn_config.n_test_points
    @test all(isfinite, evaluation.diff)
end

@testset "Neural surrogate: fit_neural_surrogate returns the net" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    # A neural prep has no kernel hyperparameter starts to carry.
    @test prep.hyper_sets === nothing

    fit = fit_neural_surrogate(prep, nn_fit_config)
    @test fit.surrogate isa Flux.Chain
    @test fit.scale === prep.train_s.scale

    # One prediction per test point, not one per feature: the Chain reads features down the
    # columns.
    preds = predict_surrogate(fit.surrogate, X_to_svectors(prep.test_s.X))
    @test length(preds) == nn_config.n_test_points
    @test all(isfinite, preds)
end

@testset "Neural surrogate: the whole design contributes to the fit" begin
    # Regression test for the `first`-in-the-Chain pitfall (see neuralNet.jl). With `first`
    # the batch collapses to one value, Flux.mse silently compares scalar-to-array, and the
    # net is trained on observation 1 alone -- which shows up as a near-constant surface
    # that is no better than predicting the mean.
    evaluation = nn_fit_results[:neuralnet]
    frame = pointwise_errors(evaluation, nn_test_data)
    estimated, analytical = frame.estimated, frame.analytical

    @test std(estimated) > 0.05
    # Beating the constant-mean baseline is a low bar; a degenerate fit misses it.
    @test error_metrics(evaluation).RMSE < sqrt(mean(abs2, analytical .- mean(analytical)))
end

@testset "Neural surrogate: fits are reproducible and independent" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    xs = X_to_svectors(prep.test_s.X)

    first_fit = fit_neural_surrogate(prep, nn_fit_config)
    second_fit = fit_neural_surrogate(prep, nn_fit_config)

    # `neural_network_seed` covers the Chain's initialisation, so the same config on the
    # same data repeats.
    @test predict_surrogate(first_fit.surrogate, xs) == predict_surrogate(second_fit.surrogate, xs)

    # Flux trains in place, so the config must hand out a fresh Chain per fit rather than
    # storing one -- otherwise a sweep's second design starts from the first design's weights.
    @test first_fit.surrogate !== second_fit.surrogate

    # The weights are drawn in the fit, from the config's seed, not from the global RNG.
    Random.seed!(7); rand()
    config_a = quick_nn_config()
    Random.seed!(99); rand()
    config_b = quick_nn_config()
    @test predict_surrogate(fit_neural_surrogate(prep, config_a).surrogate, xs) ==
          predict_surrogate(fit_neural_surrogate(prep, config_b).surrogate, xs)

    # ...and `neural_network_seed` is genuinely load-bearing, not inert: a different one
    # moves the fit.
    other_seed = quick_nn_config(2)
    @test predict_surrogate(fit_neural_surrogate(prep, other_seed).surrogate, xs) !=
          predict_surrogate(first_fit.surrogate, xs)
end

@testset "Neural surrogate: early stopping picks the epoch count from the validation split" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    xs = X_to_svectors(prep.test_s.X)
    # A cap far above what 22 points need, so the stop comes from the patience rule.
    config = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(1), n_epochs=20_000, patience=50)
    fit = fit_neural_surrogate(prep, config)
    es = fit.early_stopping

    @test es.n_validation == round(Int, 0.2 * 3^3)
    @test 1 <= es.budget < es.rounds_trained <= config.n_epochs
    @test es.rounds_trained == es.budget + config.patience
    @test isfinite(es.validation_loss)

    # The whole thing is a pure function of the config seeds: same seeds repeat, and the
    # validation seed is load-bearing.
    @test fit_neural_surrogate(prep, config).early_stopping == es
    other_split = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(1), n_epochs=20_000, patience=50, validation_seed=Random.Xoshiro(2))
    @test fit_neural_surrogate(prep, other_split).early_stopping != es
end

@testset "Neural surrogate: hitting the n_epochs cap warns, like the XGBoost fitter" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    # A cap this low is reached long before 20 stalled epochs can accumulate.
    config = FitNeuralNetConfig(n_epochs=5, patience=20)
    fit = @test_logs (:warn, r"reached the n_epochs cap") fit_neural_surrogate(prep, config)
    @test fit.early_stopping.rounds_trained == 5
    @test 1 <= fit.early_stopping.budget <= 5
    # ...and a fit that stops on the patience rule is quiet.
    @test_logs fit_neural_surrogate(prep, FitNeuralNetConfig(n_epochs=20_000, patience=20))

    # Only the latter converged.
    evaluate(config) = fit_and_evaluate(nn_training_data_point, nn_test_data, config)[:neuralnet]
    @test !(@test_logs (:warn, r"reached the n_epochs cap") evaluate(config)).converged
    @test evaluate(FitNeuralNetConfig(n_epochs=20_000, patience=20)).converged
end

@testset "Neural surrogate: model is sized to the input dimension" begin
    @test size(neural_model(3, Random.Xoshiro(1))[1].weight, 2) == 3
    @test size(neural_model(4, Random.Xoshiro(1))[1].weight, 2) == 4
end

@testset "A GP config never routes into the neural fitter" begin
    # Splitting FitConfig into one type per family makes the mismatch a MethodError at the
    # call boundary, instead of a missing-field error deep inside the fit.
    gp_config = FitGPConfig(n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel])
    prep = prep_fit(nn_training_data_point, nn_test_data)
    @test_throws MethodError fit_neural_surrogate(prep, gp_config)
end
