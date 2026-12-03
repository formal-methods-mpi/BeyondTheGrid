using Test
using Statistics, DataFrames, Random, StaticArrays
using SimulationStrategies, KernelFunctions
using SimulationStrategies: integer_fields, test_doe_rng, test_point_rngs, build_test_doe
using StatsBase: countmap

config_test = StudyConfig(
    lower_bounds=PowerTInput(0.01, 10, 0.001),
    upper_bounds=PowerTInput(1.0, 200, 0.1),
    n_per_dim=2:4,
    n_emp=100,
    n_training_runs=2,
    n_test_points=20,
    master_seed=2090,
    DOEs=[:grid_uneven],
    design_tag=:restricted,
)

@testset "build_test_data draws each run's points and outcomes from that run's streams" begin
    y = power_t(:simulated; n_reps=50)
    run_1 = build_test_data(config_test, 10, y)
    run_3 = build_test_data(config_test, 10, y; run=3)

    ## run 1 is the default, and its job names the run
    @test build_test_data(config_test, 10, y; run=1).X == run_1.X
    @test run_1.job.run == 1 && run_3.job.run == 3

    ## the points: run 1 starts purpose 2, each further run jumps 2^128 draws ahead
    @test test_doe_rng(config_test.master_seed) == Random.jump_192(Random.Xoshiro(config_test.master_seed), 2)
    X = build_random_doe(Random.jump_128(rng_purpose(config_test.master_seed, 2), 2),
                         config_test.lower_bounds, config_test.upper_bounds, 10)
    @test run_3.X == X && run_3.X != run_1.X
    @test build_test_doe(config_test, 10; run=3) == X

    ## the outcomes: each point from its own stream of purpose 3
    rngs = test_point_rngs(config_test.master_seed, 10; run=3)
    @test outcome.(run_3.Y) == [outcome(y(x; rng=copy(rng))) for (x, rng) in zip(X, rngs)]
end

@testset "build_test_doe draws every integer level equally often, edges included" begin
    ## Few levels per integer field (G, n, P), so edge levels drawn on a half-width bin
    ## (a continuous draw rounded afterwards) would fall far outside the tolerance.
    config = StudyConfig(
        lower_bounds=PowerAncovaInput(2, 20, 0.005, 1, 0.01),
        upper_bounds=PowerAncovaInput(6, 30, 0.1, 6, 0.05),
        n_per_dim=2:2, n_emp=10, n_training_runs=1, n_test_points=20_000,
        master_seed=314, DOEs=[:random], design_tag=:test,
    )
    N = config.n_test_points
    doe = build_test_doe(config, N)

    j = 4
    for j in integer_fields(PowerAncovaInput)
        levels = getfield(config.lower_bounds, j):getfield(config.upper_bounds, j)
        counts = countmap(getfield.(doe, j))
        @test sort(collect(keys(counts))) == collect(levels)

        ## each level's count within ±5% of the uniform expectation N / number_of_levels
        expected = N / length(levels)
        @test all(c -> 0.95 * expected <= c <= 1.05 * expected, values(counts))
    end
end

@testset "Check rng state advancement in high level function" begin
    y_sim = power_t(:simulated; n_reps=5)
    master_rng = Random.Xoshiro(config_test.master_seed)
    training_data = build_training_data(config_test, y_function=y_sim)

    dat = training_data[(n_per_dim=2, DOE=:grid_uneven, run=1)]

    ## keep order of the keys, so I can check against the job id down below
    training_keys = sort(collect(keys(training_data)); by=k -> training_data[k].job.job_id)

## Advance rng state manually for comparsion: 
    for i in 1:length(training_keys)
        key = training_keys[i]
        dat = training_data[key]

        ## rng can be built from the job id and master seed:
        rng_x, rng_y = job_rngs(dat.job, config_test.master_seed)

        ## manual advancement should agree:
        @test rng_x == Random.jump_128(Random.jump_192(master_rng, 0), i-1)
        @test rng_y == Random.jump_128(Random.jump_192(master_rng, 1), i-1)
        @test build_doe(dat.job.DOE, copy(rng_x), config_test.lower_bounds, config_test.upper_bounds, dat.job.dim_size) == dat.X
        @test outcome.(y_sim.(dat.X; rng=copy(rng_y))) == outcome.(dat.Y)
    end

end

@testset "Standardization of training data" begin
    X = [PowerTInput(1.0, 2, 0.1), PowerTInput(3.0, 4, 0.2), PowerTInput(5.0, 6, 0.3)]
    X_mat = [1.0 2.0 0.1; 3.0 4.0 0.2; 5.0 6.0 0.3]
    y_vec = [10.0, 20.0, 30.0]

    Xs, ys, std_params = standardize(X, y_vec)

    @test std_params.mean_X ≈ [3.0, 4.0, 0.2]
    @test std_params.sd_X == std(X_mat, dims=1) |> vec
    @test std_params.mean_y == 20.0
    @test Xs == (X_mat .- std_params.mean_X') ./ std_params.sd_X'
    @test ys == y_vec .- std_params.mean_y

    # standardize(x, scale) projects into an already-computed scale instead of fitting a fresh one
    @test standardize(X, std_params) == Xs
end

@testset "standardize with zero-variance column produces non-finite values" begin
    X = [PowerTInput(1.0, 2, 0.1), PowerTInput(1.0, 6, 0.3)]
    y_vec = [10.0, 20.0]

    Xs, _, std_params = standardize(X, y_vec)

    @test std_params.sd_X[1] == 0.0
    @test all(!isfinite, Xs[:, 1])
    @test all(isfinite, Xs[:, 2:end])
end

struct TestInput2 <: SimulationInput
    x1::Float64
    x2::Float64
end

struct TestOutput2 <: SimulationOutput
    y::Float64
end
SimulationStrategies.outcome(x::TestOutput2) = x.y

@testset "Build Training Data creates expected keys and metadata" begin
    y_fun = (x::TestInput2; rng) -> TestOutput2(x.x1 + x.x2)

    config = StudyConfig(
        lower_bounds=TestInput2(0.0, 10.0),
        upper_bounds=TestInput2(1.0, 20.0),
        n_per_dim=2:3,
        n_training_runs=2,
        n_emp=1,
        n_test_points=1,
        master_seed=11,
        DOEs=[:grid_even, :random],
        design_tag=:test,
    )

    training_data = build_training_data(config; y_function=y_fun)

    @test length(training_data) == 8 # 2 n_per_dim * 2 DOEs * 2 runs
    @test haskey(training_data, (n_per_dim=2, DOE=:grid_even, run=1))
    @test haskey(training_data, (n_per_dim=3, DOE=:grid_even, run=2))

    td = training_data[(n_per_dim=3, DOE=:grid_even, run=2)]

    @test outcome.(td.Y) == [x.x1 + x.x2 for x in td.X]
    @test td.job.DOE == :grid_even
    @test td.job.run == 2
    @test td.job.dim_size == 3
end

@testset "Prepare training data for fitting surrogates" begin
    config = StudyConfig(
        lower_bounds=PowerTInput(0.0, 20, 0.0),
        upper_bounds=PowerTInput(0.5, 150, 0.1),
        n_per_dim=3:5,
        n_training_runs=2,
        n_emp=1000,
        n_test_points=1,
        master_seed=2028,
        DOEs=[:grid_even, :random, :lhs],
        design_tag=:test,
    )

    training_data = build_training_data(config; y_function=power_t(:simulated; n_reps=1000))

    @test length(training_data[(n_per_dim=5, DOE=:random, run=1)].X) ==
        length(training_data[(n_per_dim=5, DOE=:grid_even, run=2)].X)

    # n rounds to an integer within bounds for the sampled (non-grid) DOEs
    random_run2 = training_data[(n_per_dim=5, DOE=:random, run=2)]
    @test all(x -> x.n == round(x.n) && 20 <= x.n <= 150, random_run2.X)

    # replaying power_t(:simulated) from the job's own y-stream reproduces the
    # exact same y-values that were recorded for this job
    test_run = training_data[(n_per_dim=5, DOE=:grid_even, run=1)]
    _, rng_y = job_rngs(test_run.job, config.master_seed)
    @test outcome.(power_t(:simulated; n_reps=1000).(test_run.X; rng=rng_y)) == outcome.(test_run.Y)
end

@testset "build_training_data creates keys for all DOEs" begin
    y_fun = (x::TestInput2; rng) -> TestOutput2(x.x1 + x.x2)

    config = StudyConfig(
        lower_bounds=TestInput2(0.0, 10.0),
        upper_bounds=TestInput2(1.0, 20.0),
        n_per_dim=2:2,
        n_training_runs=1,
        n_emp=1,
        n_test_points=1,
        master_seed=1,
        DOEs=[:grid_even, :random, :lhs],
        design_tag=:test,
    )

    training_data = build_training_data(config; y_function=y_fun)

    @test length(training_data) == 3
    @test haskey(training_data, (n_per_dim=2, DOE=:grid_even, run=1))
    @test haskey(training_data, (n_per_dim=2, DOE=:random, run=1))
    @test haskey(training_data, (n_per_dim=2, DOE=:lhs, run=1))
end

@testset "build_training_data_per_job reproduces the run_single_job.jl per-job path" begin
    ## the y-function run_job simulates a job's training data with, for an analytical and a
    ## simulated design
    for config in (config_test, StudyConfig(config_test; y_kind=:simulated)), job in build_job_list(config)
        y_fun = job_y_function(power_t, job, config)
        data = build_training_data_per_job(job, config, y_fun)

        @test data.job == job

        ## rebuilt by hand from the job's own streams: same X and same outcomes
        rng_x, rng_y = job_rngs(job, config.master_seed)
        @test build_doe(job.DOE, rng_x, config.lower_bounds, config.upper_bounds, job.dim_size) == data.X
        @test outcome.(y_fun.(data.X; rng=rng_y)) == outcome.(data.Y)
    end
end

@testset "X_to_svectors converts each matrix row without changing values" begin
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    svectors = X_to_svectors(X)
    @test length(svectors) == size(X, 1)
    @test all(sv -> length(sv) == size(X, 2), svectors)
    @test all(i -> svectors[i] == SVector{size(X, 2),Float64}(X[i, :]), 1:size(X, 1))
end

############
# Standardization and fitting preparation

@testset "standardize: all four methods against hand-computed values" begin

    X_train = [PowerTInput(1.0, 6, 0.2), PowerTInput(3.0, 2, 0.3), PowerTInput(5.0, 4, 0.1)]
    y_train = [10.0, 30.0, 20.0]

    ## X: (x - mean) / sd per factor. y: only centred, x - mean.
    Xs_train_expected = [-1.0  1.0  0.0;
                          0.0 -1.0  1.0;
                          1.0  0.0 -1.0]
    ys_train_expected = [-10.0, 10.0, 0.0]

    X_test = [PowerTInput(7.0, 4, 0.1), PowerTInput(2.0, 9, 0.35)]
    y_test = [40.0, 50.0]
    Xs_test_expected = [ 2.0  0.0 -1.0;
                        -0.5  2.5  1.5]
    ys_test_expected = [20.0, 30.0]

    ## 1. standardize(x, y): vectors in; matrix, vector and scale out
    Xs, ys, scale = standardize(X_train, y_train)
    @test Xs ≈ Xs_train_expected
    @test ys ≈ ys_train_expected
    @test scale.mean_X ≈ [3.0, 4.0, 0.2]
    @test scale.sd_X ≈ [2.0, 2.0, 0.1]
    @test scale.mean_y ≈ 20.0

    ## 2. standardize(x, scale): new inputs on an existing scale
    @test standardize(X_test, scale) ≈ Xs_test_expected

    ## 3. standardize(training_data): SimulationData in, SimulationDataStandardized out
    job = SimulationJob(1, 3, 1, :grid_even, :na)
    train_data = SimulationData(X_train, SimulationStrategies.PowerTOutput.(y_train, nothing), job)
    train_s = standardize(train_data)
    @test train_s.X ≈ Xs_train_expected
    @test train_s.y ≈ ys_train_expected

    ## 4. standardize(test_data, scale): the test set on the training scale, not its own
    test_data = SimulationData(X_test, SimulationStrategies.PowerTOutput.(y_test, nothing), job)
    test_s = standardize(test_data, train_s.scale)
    @test test_s.X ≈ Xs_test_expected
    @test test_s.y ≈ ys_test_expected
    @test test_s.scale === train_s.scale
end

@testset "build_test_data: per-point streams, so the result does not depend on the threads" begin
    config_cor = StudyConfig(
        lower_bounds=CorrelationInput(0.1, 30, 0.15, 5.0),
        upper_bounds=CorrelationInput(0.5, 150, 0.4, 30.0),
        n_per_dim=2:2, n_emp=10, n_training_runs=1, n_test_points=12,
        master_seed=991, DOEs=[:random], design_tag=:test, y_kind=:simulated,
    )
    y = correlation_mse(:simulated; n_reps=20)
    n = 12
    test_data = build_test_data(config_cor, n, y)
    @test test_data.X == build_test_doe(config_cor, n)

    ## Point i gets its own y-stream: the head of purpose 3, jumped 2^128 per point
    rngs = test_point_rngs(config_cor.master_seed, n)
    @test rngs[1] == rng_purpose(config_cor.master_seed, 3)
    @test all(i -> rngs[i] == Random.jump_128(rngs[1], i - 1), 1:n)

    ## Replayed one point at a time, in order, the outcomes are the same
    @test outcome.(test_data.Y) == [outcome(y(test_data.X[i]; rng=copy(rngs[i]))) for i in 1:n]
end

@testset "check transformation helpers" begin

    X = [PowerTInput(1.0, 2, 0.1), PowerTInput(3.0, 4, 0.2), PowerTInput(5.0, 6, 0.3)]
    expected_matrix = [1.0 2.0 0.1; 3.0 4.0 0.2; 5.0 6.0 0.3]

    @test inputs_to_matrix(X) == expected_matrix

    X_to_svectors(expected_matrix) == [SVector{3,Float64}(1.0, 2.0, 0.1),
        SVector{3,Float64}(3.0, 4.0, 0.2),
        SVector{3,Float64}(5.0, 6.0, 0.3)]
end