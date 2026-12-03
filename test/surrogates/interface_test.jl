@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
using SimulationStrategies: prep_fit, evaluation_or_failure, FitFailure

@testset "GP configs pass show_trace through the public fitting API" begin
    data = small_training_data()
    set_single_blas_thread!()
    @test !FitGPConfig().show_trace
    @test !FitSparseGPConfig().show_trace
    # The exact and the sparse GP, both enabled and quiet.
    for trace in (false, true), sparse in (false, true)
        config = sparse ?
            FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=1, n_inducing=4, maxiter=1, show_trace=trace) :
            FitGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=1, maxiter=1, show_trace=trace)
        mktemp() do path, io
            result = redirect_stdout(io) do
                @test_logs (:warn, r"did not converge") fit_and_evaluate(data, data, config)
            end
            flush(io)
            output = read(path, String)
            @test occursin("Function value", output) == trace
            @test occursin("Gradient norm", output) == trace
            @test occursin("Convergence measures", output) == trace
            @test occursin("Work counters", output) == trace
            @test isfinite(error_metrics(only(values(result))).RMSE)
            @test !only(values(result)).converged   # maxiter=1 stops the optimizer early
        end
    end
end
@testset "evaluation_or_failure keeps a numerical failure as a FitFailure, and rethrows a bug" begin
    @test evaluation_or_failure(() -> :evaluation, :xgboost) === :evaluation
    failure = @test_logs (:warn, r"counts as not converged") evaluation_or_failure(
        () -> throw(FitFailure("no finite start")), Matern52Kernel)
    @test failure isa FitFailure && failure.message == "no finite start"
    # A failed Cholesky factorization is numerical too.
    @test (@test_logs (:warn,) evaluation_or_failure(
        () -> SimulationStrategies.LinearAlgebra.cholesky([1.0 2.0; 2.0 1.0]), :neuralnet)) isa FitFailure
    @test_throws MethodError evaluation_or_failure(() -> sqrt("not a number"), :xgboost)
end

@testset "prep_fit puts training and test data in one coordinate system" begin
    config = ttest_config(DOEs=[:grid_uneven], n_test_points=25)
    training_data = build_training_data(config; y_function=power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    divs = exact_gp_divs(42, 2)
    dat = first(values(training_data))
    prep = prep_fit(dat, test_data, divs)

    # The training half matches a direct standardize() of the same dataset.
    train_s_direct = standardize(dat)
    @test prep.train_s.X == train_s_direct.X
    @test prep.train_s.y == train_s_direct.y

    # The test half is projected onto the *training* scale, not refit on the test data.
    @test prep.test_s.scale == prep.train_s.scale
    @test size(prep.test_s.X, 1) == length(test_data.X)
    @test prep.test_s.X == standardize(test_data, prep.train_s.scale).X

    # Hyperparameter starts are derived from the standardized training data (one set per div).
    Xmat_s, y_s = prep.train_s.X, prep.train_s.y
    expected_sets = build_hyperparameter_sets(Xmat_s, y_s, divs)
    @test length(prep.hyper_sets) == length(expected_sets) == length(divs)
    for (got, expected) in zip(prep.hyper_sets, expected_sets)
        @test parameter_value(got.σ2) ≈ parameter_value(expected.σ2)
        @test parameter_value.(got.ℓ) ≈ parameter_value.(expected.ℓ)
        @test parameter_value(got.noise_var) ≈ parameter_value(expected.noise_var)
    end
end


@testset "prep_fit leaves the shared test set untouched across conditions" begin
    config = ttest_config(DOEs=[:grid_uneven, :random], n_test_points=20)
    training_data = build_training_data(config; y_function=power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    divs = exact_gp_divs(11, 1)
    X_before = copy(test_data.X)
    y_before = outcome.(test_data.Y)

    preps = [prep_fit(dat, test_data, divs) for dat in values(training_data)]

    # The shared test set is read, never mutated, no matter how many conditions consume it.
    @test test_data.X == X_before
    @test outcome.(test_data.Y) == y_before

    # Each condition gets the test set in its own coordinate system (different training scales).
    @test length(unique(p.train_s.scale for p in preps)) == length(preps)
end


############
# Prediction and evaluation
@testset "fit_and_evaluate creates one evaluation per job and kernel" begin
    set_single_blas_thread!()

    config = ttest_config(
        n_per_dim=2:2,
        n_training_runs=1,
        n_emp=20,
        n_test_points=15,
        master_seed=9012,
        DOEs=[:grid_uneven, :random, :lhs],
    )

    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))
    y_function = power_t(:simulated; n_reps=config.n_emp)

    # The per-array-task granularity the Slurm scripts run on: one job at a time.
    jobs = [SimulationJob(i, 2, 1, doe, :simulated) for (i, doe) in enumerate(config.DOEs)]
    training_data = Dict(job.DOE => build_training_data_per_job(job, config, y_function) for job in jobs)

    # build_doe rounds integer-typed fields rather than throwing InexactError, and keeps every
    # drawn point inside the configured bounds.
    sampled = training_data[:random].X
    @test all(x -> TTEST_LOWER.n <= x.n <= TTEST_UPPER.n, sampled)
    @test all(x -> TTEST_LOWER.d <= x.d <= TTEST_UPPER.d, sampled)

    fit_config = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(20212),
        noise_model=:homoscedastic,
        kernel_functions=[Matern52Kernel, RBFKernel],
        return_surrogate=false,
    )

    for job in jobs
        fit_results = fit_and_evaluate(training_data[job.DOE], test_data, fit_config)

        @test fit_results isa Dict
        # One evaluation per kernel, keyed by the kernel type.
        @test Set(keys(fit_results)) == Set(fit_config.kernel_functions)
        @test all(v -> v isa SimulationStrategies.SurrogateEvaluation, values(fit_results))

        for evaluation in values(fit_results)
            @test isfinite(error_metrics(evaluation).RMSE)
            @test error_metrics(evaluation).RMSE >= 0
            @test length(evaluation.diff) == length(test_data.X)
            @test all(isfinite, evaluation.diff)
        end
    end
end


@testset "fit_and_evaluate does not advance FitGPConfig's RNG" begin
    set_single_blas_thread!()

    config = ttest_config(n_per_dim=2:2, n_training_runs=1, n_emp=20, n_test_points=12,
        master_seed=121982, DOEs=[:random])

    job = SimulationJob(1, 2, 1, :random, :simulated)
    training_data = build_training_data_per_job(job, config, power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    # The same FitGPConfig is deliberately reused: sampling the hyperparameter starts must not
    # advance the config's rng, or a second run would silently fit from different starts.
    fit_config = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(14347),
        noise_model=:homoscedastic,
        kernel_functions=[Matern52Kernel],
    )

    first_run = fit_and_evaluate(training_data, test_data, fit_config)
    second_run = fit_and_evaluate(training_data, test_data, fit_config)

    @test Set(keys(first_run)) == Set(keys(second_run))
    for key in keys(first_run)
        @test first_run[key].diff == second_run[key].diff
    end
end


############
# Optimizer parity and input validation
# End-to-end smoke test for the ANCOVA cluster pipeline
# (default_fit_configs, which slurm/julia_scripts/examples/PowerANCOVAExample.jl fits).
#
# Exercises the exact shape the production script runs:
#   build_training_data_per_job(job, config, power_ancova(:analytical))
#     -> fit_and_evaluate(training_data, test_data, fit_config)
#     -> tabulate_evaluations, joined with its jobs table
#
# Kept intentionally tiny so it stays a fast guard against the pipeline breaking
# (e.g. a symbol going missing after the plotting split, or tabulate_evaluations drifting
# from the SurrogateEvaluation fields). It is NOT a numerical-accuracy test against the
# truth function.

using Test
using DataFrames, KernelFunctions, LinearAlgebra, ParameterHandling, Random, SimulationStrategies

# Bounds are PowerAncovaInput values, not raw vectors: build_doe derives the parameter
# space from the struct's field order (G, n, δ², P, alpha), and the Int fields
# make the integer dimensions structural rather than something the caller rounds.
const PIPELINE_LOWER = PowerAncovaInput(2, 20, 0.01, 1, 0.001)
const PIPELINE_UPPER = PowerAncovaInput(6, 600, 0.9, 10, 0.1)
pipeline_config() = StudyConfig(
    lower_bounds=PIPELINE_LOWER,
    upper_bounds=PIPELINE_UPPER,
    n_per_dim=3:3,
    n_training_runs=1,
    n_emp=10,
    n_test_points=200,
    master_seed=1883331,
    DOEs=[:random],
    design_tag=:smoke,
)

pipeline_fit_config() = FitGPConfig(
    n_hyperparameter_starts=4,
    hyperparameter_seed=Random.Xoshiro(1917),
    noise_model=:homoscedastic,
    kernel_functions=[Matern52Kernel],
    return_surrogate=false,
)

# Fit the surrogates and return the long metric frame.
function pipeline_fit_df(job, training_data, test_data)
    fit_results = fit_and_evaluate(training_data, test_data, pipeline_fit_config())
    # The metric rows name their job; the jobs table adds its design coordinates.
    tables = tabulate_evaluations([(; training_data, fit_results)])
    return fit_results, innerjoin(tables.fit_results_df, tables.jobs_df; on=[:config_id, :job_id])
end

@testset "ANCOVA analytic pipeline (end-to-end smoke)" begin
    LinearAlgebra.BLAS.set_num_threads(1)

    config = pipeline_config()

    # Test inputs and their truth values now come from the config's master_seed
    # stream; the truth function is baked in here rather than passed to the fit.
    test_data = build_test_data(config, config.n_test_points, power_ancova(:analytical))

    # The per-array-task granularity the Slurm scripts run on: one job's training data.
    job = SimulationJob(1, first(config.n_per_dim), 1, :random, :analytical)
    training_data = build_training_data_per_job(job, config, power_ancova(:analytical))
    @test !isempty(training_data.X)

    fit_results, fit_df = pipeline_fit_df(job, training_data, test_data)
    @test !isempty(fit_results)

    @test fit_df isa DataFrame
    @test nrow(fit_df) > 0

    # The metric table is a long frame: one row per (fit, metric).
    @test issubset([:DOE, :kernel, :n_per_dim, :run, :metric, :value], Symbol.(names(fit_df)))

    metrics = Set(Symbol.(fit_df.metric))
    @test issubset([:MSE, :RMSE, :MAE, :MeanDiff, :SDError], metrics)

    # Every reported metric value must be a finite number.
    @test all(isfinite, fit_df.value)

    # Error magnitudes are non-negative by construction.
    nonneg = fit_df[in.(Symbol.(fit_df.metric), Ref([:MSE, :RMSE, :NRMSE, :MAE, :MaxAbsError, :SDError])), :]
    @test all(nonneg.value .>= 0)
end

@testset "homoscedastic and known-noise GP fits coexist in one merged result" begin
    set_single_blas_thread!()

    config = ttest_config(n_per_dim=3:3, n_training_runs=1, n_emp=50, n_test_points=15,
        master_seed=57231, DOEs=[:random])

    job = SimulationJob(1, 3, 1, :random, :simulated)
    training_data = build_training_data_per_job(job, config, power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    gp_config(noise_model) = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(57231),
        kernel_functions=[Matern12Kernel, Matern52Kernel],
        return_surrogate=false,
        noise_model=noise_model,
    )

    homo = fit_and_evaluate(training_data, test_data, gp_config(:homoscedastic))
    het = fit_and_evaluate(training_data, test_data, gp_config(:known_plus_nugget))
    merged = merge(homo, het)

    # The homoscedastic fit keeps the bare kernel type, so nothing indexing fit[Matern52Kernel]
    # has to learn about the new family.
    @test Set(keys(homo)) == Set([Matern12Kernel, Matern52Kernel])
    # Matern12Kernel is an alias for ExponentialKernel, and `surrogate_name` resolves it that
    # way for the homoscedastic rows too -- the tag has to follow, or the pair would not join.
    @test Set(keys(het)) == Set([:ExponentialKernel_het, :Matern52Kernel_het])
    @test length(merged) == 4

    # And the labels stay distinct once the summary tables collapse the keys to symbols.
    labels = SimulationStrategies.surrogate_name.(collect(keys(merged)))
    @test length(unique(labels)) == 4
    @test Set(labels) == Set([:ExponentialKernel, :Matern52Kernel,
        :ExponentialKernel_het, :Matern52Kernel_het])

    # The known-noise fit is a genuinely different surrogate: the simulated power carries a
    # per-point Monte Carlo variance, so the two must not land on identical predictions.
    @test het[:Matern52Kernel_het].diff != homo[Matern52Kernel].diff
    @test all(v -> all(isfinite, v.diff), values(merged))
end

@testset "gp_result_key only tags the known-noise fits" begin
    homo = FitGPConfig(kernel_functions=[Matern52Kernel], noise_model=:homoscedastic)
    het = FitGPConfig(kernel_functions=[Matern52Kernel], noise_model=:known_plus_nugget)

    @test gp_result_key(homo, Matern52Kernel) === Matern52Kernel
    @test gp_result_key(het, Matern52Kernel) === :Matern52Kernel_het
    # Alias-resolved, so it pairs with the homoscedastic row's own label.
    @test gp_result_key(het, Matern12Kernel) === :ExponentialKernel_het
    @test SimulationStrategies.surrogate_name(gp_result_key(homo, Matern12Kernel)) === :ExponentialKernel
end
