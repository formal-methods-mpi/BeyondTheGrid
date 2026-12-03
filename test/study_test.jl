using Test
using Random
using SimulationStrategies
using SimulationStrategies: test_doe_rng, test_point_rngs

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

struct TestOutput <: SimulationOutput
        y::Vector{Float64}
    end

@testset "StudyConfig id identifies the configuration" begin
    # A config built twice from the same values is the same study -> same id.
    same = StudyConfig(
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
    @test same.id == config_test.id

    # the stored id is exactly the hash of the config's own fields
    @test config_id(config_test) == config_test.id
    @test length(config_test.id) == 12
    @test all(c -> c in "0123456789abcdef", config_test.id)

    # every field that defines the study changes the id
    variants = (
        (; master_seed=2091),
        (; n_per_dim=2:5),
        (; n_training_runs=3),
        (; n_emp=101),
        (; n_test_points=21),
        (; DOEs=[:grid_uneven, :random]),
        (; DOEs=[:grid_even]),
        (; design_tag=:full),
        (; lower_bounds=PowerTInput(0.02, 10, 0.001)),
        (; upper_bounds=PowerTInput(1.0, 200, 0.2)),
        (; y_kind=:hole),
        (; n_emp=nothing, budget=1000),
        (; y_kwargs=(target_mcse=0.01, min_reps=2)),
    )
    base = (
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
    ids = [StudyConfig(; merge(base, v)...).id for v in variants]
    @test all(id -> id != config_test.id, ids)
    @test length(unique(ids)) == length(ids)

    # DOE order matters for job numbering (see build_job_list), so it must
    # matter for the id too
    @test StudyConfig(; merge(base, (; DOEs=[:grid_uneven, :random]))...).id !=
          StudyConfig(; merge(base, (; DOEs=[:random, :grid_uneven]))...).id

    # the fingerprint the id hashes is readable and names every field
    fp = config_fingerprint(config_test)
    @test all(f -> occursin("$f=", fp), setdiff(fieldnames(StudyConfig), (:id,)))
    @test config_id(fp) == config_test.id
end

@testset "StudyConfig(base; kwargs...) overrides only the given fields" begin
    derived = StudyConfig(config_test; design_tag=:hole, y_kind=:hole)

    @test derived.design_tag == :hole
    @test derived.y_kind == :hole

    # everything not overridden carries over from the base config
    @test derived.lower_bounds == config_test.lower_bounds
    @test derived.upper_bounds == config_test.upper_bounds
    @test derived.n_per_dim == config_test.n_per_dim
    @test derived.master_seed == config_test.master_seed

    # a config built with the same fields directly has the same id
    base_fields = NamedTuple(f => getfield(config_test, f) for f in fieldnames(StudyConfig) if f !== :id)
    direct = StudyConfig(; merge(base_fields, (; design_tag=:hole, y_kind=:hole))...)
    @test derived.id == direct.id
end

@testset "StudyConfig rejects a design that cannot run" begin
    @test_throws "lower_bounds.d must be ≤ upper_bounds.d" StudyConfig(config_test; lower_bounds=PowerTInput(2.0, 10, 0.001))

    # only :grid_even / :grid_uneven are grids; a bare :grid is no DOE_TYPE
    @test_throws "DOEs must be from" StudyConfig(config_test; DOEs=[:grid])

    # a grid needs its two endpoints, the other DOEs do not
    @test_throws "n_per_dim ≥ 2" StudyConfig(config_test; n_per_dim=1:4)
    @test StudyConfig(config_test; n_per_dim=1:4, DOEs=[:random, :lhs]).n_per_dim == 1:4

    # n in 10..12 holds 3 integers, so 4 distinct levels are impossible, on an even grid too
    narrow = PowerTInput(1.0, 12, 0.1)
    @test_throws "requests 4 unique levels" StudyConfig(config_test; upper_bounds=narrow)
    @test_throws "requests 4 unique levels" StudyConfig(config_test; upper_bounds=narrow, DOEs=[:grid_even])
    @test StudyConfig(config_test; upper_bounds=narrow, DOEs=[:random]).upper_bounds == narrow
end

@testset "a design sets its replications by n_emp or by budget, not both" begin
    @test_throws ArgumentError StudyConfig(config_test; budget=1000)
    budget = StudyConfig(config_test; y_kind=:simulated, n_emp=nothing, budget=1000)
    # budget ÷ n_per_dim^3 per point, rounded down so the budget is never exceeded
    @test [replications(budget, n) for n in 2:4] == [125, 37, 15]
    @test replications(config_test, 3) == config_test.n_emp
    @test replications(StudyConfig(config_test; n_emp=nothing), 3) === nothing
end

@testset "the config id reaches every object the pipeline produces" begin
    y_fun = (x::PowerTInput; rng) -> TestOutput([x.d])

    # jobs, training data and test data all name the config they came from
    @test all(j -> j.config_id == config_test.id, build_job_list(config_test))
    @test build_test_data(config_test, 5, y_fun).job.config_id == config_test.id

    training_data = build_training_data(config_test; y_function=y_fun)
    @test all(td -> td.job.config_id == config_test.id, values(training_data))

    job = first(build_job_list(config_test))
    @test build_training_data_per_job(job, config_test, y_fun).job.config_id == config_test.id

    # objects built without a config report unknown provenance rather than a
    # wrong id
    @test SimulationJob(1, 2, 1, :grid_uneven, :na).config_id === nothing
end

@testset "job_rngs assigns distinct, reproducible rng pairs per job" begin
    jobs = [SimulationJob(i, 1, 1, :grid_uneven, :na) for i in 1:10]

    rngs = [job_rngs(j, 1997) for j in jobs]

    @test length(rngs) == 10

    # every job gets its own rng_X/rng_y -- no two jobs share a stream
    @test length(Set(r[1] for r in rngs)) == 10
    @test length(Set(r[2] for r in rngs)) == 10

    # deterministic: same master_seed + same job_id -> identical rngs, every time
    @test [job_rngs(j, 1997) for j in jobs] == rngs

    # different master_seed -> different streams
    @test [job_rngs(j, 1998) for j in jobs] != rngs
end

@testset "Check rng state advancement" begin
    master_seed = 666

    jobs = [SimulationJob(i, 1, 1, :grid_uneven, :na) for i in 1:3]
    test_job_rngs = [job_rngs(j, master_seed) for j in jobs]

    start_rng_x = Random.Xoshiro(master_seed)
    start_rng_y = Random.jump_192(Random.Xoshiro(master_seed), 1)

    @test test_job_rngs[1][1] == start_rng_x
    @test test_job_rngs[2][1] == Random.jump_128(start_rng_x)
    @test test_job_rngs[3][1] == Random.jump_128(start_rng_x, 2)
    @test test_job_rngs[1][2] == start_rng_y
    @test test_job_rngs[2][2] == Random.jump_128(start_rng_y)
    @test test_job_rngs[3][2] == Random.jump_128(start_rng_y, 2)
end

@testset "build_job_list creates one job per dim_size x run x DOE combination" begin
    jobs = build_job_list(config_test)

    n_dim_sizes = length(config_test.n_per_dim)
    n_expected = n_dim_sizes * config_test.n_training_runs * length(config_test.DOEs)

    @test length(jobs) == n_expected

    # job_ids are unique, 1-based, and assigned in spec order
    @test [j.job_id for j in jobs] == 1:n_expected

    # every (dim_size, run, DOE) combination appears exactly once
    combos = [(dim_size=j.dim_size, run=j.run, DOE=j.DOE) for j in jobs]
    @test length(unique(combos)) == n_expected

    @test Set(j.y_kind for j in jobs) == Set([config_test.y_kind])
    @test Set(j.dim_size for j in jobs) == Set(config_test.n_per_dim)
    @test Set(j.DOE for j in jobs) == Set(config_test.DOEs)

    # spec order: dim_size outermost, then run, then DOE
    @test jobs[1].dim_size == first(config_test.n_per_dim)
    @test jobs[1].run == 1
    @test jobs[1].DOE == config_test.DOEs[1]
    @test jobs[2].run == 2
end

@testset "build_job_list gives only a simulated design's jobs replications" begin
    # An analytical design has no use for n_emp, even when the config sets one.
    @test all(j -> j.n_emp === nothing, build_job_list(config_test))

    simulated = StudyConfig(config_test; y_kind=:simulated)
    @test all(j -> j.n_emp == config_test.n_emp && j.y_kind == :simulated, build_job_list(simulated))

    # Under a budget, the replications per point follow the job's own design size.
    budget = StudyConfig(simulated; n_emp=nothing, budget=1000)
    @test all(j -> j.n_emp == replications(budget, j.dim_size), build_job_list(budget))

    # the y_kind is part of the id -- a config differing only in y_kind is a different study
    @test simulated.id != config_test.id
end

@testset "build_job_list gives every DOE every run, the even grid under a deterministic y too" begin
    config = StudyConfig(
        lower_bounds=PowerTInput(0.01, 10, 0.001),
        upper_bounds=PowerTInput(1.0, 200, 0.1),
        n_per_dim=2:3, n_training_runs=4, n_test_points=2,
        master_seed=1, DOEs=[:grid_even, :grid_uneven, :random, :lhs], design_tag=:t,
    )
    jobs = build_job_list(config)
    for doe in config.DOEs
        @test sort(unique(j.run for j in jobs if j.DOE == doe)) == 1:4
    end
    @test length(jobs) == 2 * 4 * 4
end

@testset "every run's test set has its own streams" begin
    master_seed = 666
    # the points: run 1 starts purpose 2, each further run jumps 2^128 draws ahead
    @test test_doe_rng(master_seed) == rng_purpose(master_seed, 2)
    @test test_doe_rng(master_seed, 3) == Random.jump_128(rng_purpose(master_seed, 2), 2)
    @test length(Set(test_doe_rng(master_seed, r) for r in 1:5)) == 5
    # the outcomes: one stream per point, run 2 continuing after run 1's last point
    run_1, run_2 = test_point_rngs(master_seed, 4), test_point_rngs(master_seed, 4; run=2)
    @test run_1[1] == rng_purpose(master_seed, 3)
    @test run_2[1] == Random.jump_128(run_1[4])
end
