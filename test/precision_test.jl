## Tests of src/precision.jl, in the same order as the file:
##   0. Helpers           fake designs and summary tables
##   1. Settings          an Example's precision settings
##   2. Cells             what each cell compares
##   3. RMSE lookup       reading the summary tables
##   4. Status            small helpers first, then whole designs
##   5. Next batch        job indices, sbatch commands, step 4 end to end

@isdefined(ttest_config) || include("test_helpers.jl")
using SimulationStrategies: GridCell, BudgetCell, design_cells, compared_jobs, needed_jobs, precision_status,
    deciding_fits, write_result_tables,
    ci_half_width, decide_status, runs_to_add,
    batch_indices, batch_commands, array_ranges

################
## 0. Helpers ##
################

# A normal design: one size (m = 3), the even grid and a random design, at most 100 runs.
# Analytical by default.
grid_design(; y_kind=:analytical, tag=:det) =
    StudyConfig(ttest_config(n_per_dim=3:3, n_training_runs=100, DOEs=[:grid_even, :random]);
        design_tag=tag, y_kind=y_kind)

# A budget design: sizes 2 to 4, the even grid and a random design, at most 100 runs.
budget_design() =
    StudyConfig(ttest_config(n_per_dim=2:4, n_training_runs=100, DOEs=[:grid_even, :random]);
        design_tag=:budget_100, y_kind=:simulated, n_emp=nothing, budget=100)

# A reproducible log-normal factor per job, with log-scale sd `σ`.
spread(σ, job) = exp(σ * randn(Random.Xoshiro(job.job_id)))

# RMSEs where the random design is 10% better than the grid, with noise `σ`.
# Only the jobs of `runs` have results.
better_by_10_percent(σ; runs=1:50) = job ->
    !(job.run in runs) ? nothing :
    job.DOE == :grid_even ? 0.1 : 0.09 * spread(σ, job)

# Summary tables as `load_results` returns them (only `jobs` and `fits`), plus the combined
# job list. `rmse(job)` is the RMSE of every surrogate's fit, or `nothing` for no result yet;
# `converged(job)` whether those fits converged.
function fake_results(configs, rmse; converged=job -> true,
                      kernels=[:Matern12Kernel_het, :Matern32Kernel_het, :Matern52Kernel_het, :xgboost])
    jobs = reduce(vcat, build_job_list.(configs))
    job_rows, fit_rows = NamedTuple[], NamedTuple[]
    for job in jobs
        value = rmse(job)
        value === nothing && continue
        push!(job_rows, (config_id=job.config_id, job_id=job.job_id, DOE=job.DOE, n_per_dim=job.dim_size, run=job.run))
        for kernel in kernels
            push!(fit_rows, (config_id=job.config_id, job_id=job.job_id, kernel=kernel, metric=:RMSE, value=value))
            push!(fit_rows, (config_id=job.config_id, job_id=job.job_id, kernel=kernel, metric=:MAE, value=value / 2))
            push!(fit_rows, (config_id=job.config_id, job_id=job.job_id, kernel=kernel, metric=:converged,
                value=Float64(converged(job))))
        end
    end
    return (jobs=DataFrame(job_rows), fits=DataFrame(fit_rows)), jobs
end

configs_of(designs...) = Dict(config.id => config for config in designs)
done_jobs(results) = Set(zip(results.jobs.config_id, results.jobs.job_id))

#################
## 1. Settings ##
#################

@testset "PrecisionSettings has the defaults of the Methods section" begin
    settings = PrecisionSettings()
    @test (settings.r_start, settings.batch, settings.level) == (50, 25, 0.95)
    @test settings.sesoi ≈ log(1.10) && settings.budget_m0 === nothing
    @test settings.surrogate == "Matern52Kernel_"   # the Matérn-5/2 GP decides
    @test settings.max_nonconverged == 0.10
    @test PrecisionSettings(budget_m0=3).budget_m0 == 3
    # A typo is an error, not a silently ignored setting.
    @test_throws MethodError PrecisionSettings(r_strat=10)
end

@testset "Example takes PrecisionSettings, with the defaults if none are given" begin
    example(; kwargs...) = Example(; designs=() -> [], y_factory=power_t, kwargs...)
    @test example().precision == PrecisionSettings()
    @test example(precision=PrecisionSettings(budget_m0=3)).precision.budget_m0 == 3
end

##############
## 2. Cells ##
##############

@testset "a normal design has one cell per size and DOE, compared with the grid" begin
    config = StudyConfig(grid_design(); n_per_dim=2:3, DOEs=[:grid_even, :random, :lhs])
    cells = design_cells(config, PrecisionSettings())
    @test all(cell -> cell isa GridCell, cells)
    @test [(cell.n_per_dim, cell.DOE) for cell in cells] == [(2, :random), (2, :lhs), (3, :random), (3, :lhs)]

    # Run 7 is compared with grid run 7, scored on the same test set.
    @test compared_jobs(cells[1], 7) == ((2, :random, 7), (2, :grid_even, 7))
    @test needed_jobs(cells[1], 7) == [(2, :random, 7), (2, :grid_even, 7)]

    # Without the grid there is nothing to compare with.
    @test_throws ArgumentError design_cells(StudyConfig(config; DOEs=[:random, :lhs]), PrecisionSettings())
end

@testset "a budget design has one cell per DOE, comparing m_max with m_0" begin
    cells = design_cells(budget_design(), PrecisionSettings(budget_m0=3))
    @test all(cell -> cell isa BudgetCell, cells)
    @test [cell.DOE for cell in cells] == [:grid_even, :random]

    # The ratio uses m_max = 4 and m_0 = 3; a run needs every size, m = 2 included.
    @test compared_jobs(cells[2], 7) == ((4, :random, 7), (3, :random, 7))
    @test needed_jobs(cells[2], 7) == [(2, :random, 7), (3, :random, 7), (4, :random, 7)]

    # m_0 must be set, and be one of the design's sizes.
    @test_throws ArgumentError design_cells(budget_design(), PrecisionSettings())
    @test_throws ArgumentError design_cells(budget_design(), PrecisionSettings(budget_m0=5))
end

####################
## 3. RMSE lookup ##
####################

@testset "deciding_fits reads the RMSE of the Matérn-5/2 GP only" begin
    config = grid_design()
    # :Matern52Kernel is the homoscedastic robustness check, which must not decide either.
    results, _ = fake_results([config], better_by_10_percent(0.0; runs=1:2);
        kernels=[:Matern12Kernel_het, :Matern32Kernel_het, :Matern52Kernel_het, :Matern52Kernel, :xgboost])
    # Give the other surrogates different RMSEs: they must not be read.
    others = (results.fits.kernel .!= :Matern52Kernel_het) .& (results.fits.metric .== :RMSE)
    results.fits.value[others] .= 99.0
    rmse = deciding_fits(results, PrecisionSettings()).rmse

    @test rmse[(config.id, 3, :grid_even, 1)] == 0.1   # its RMSE, not the MAE
    @test haskey(rmse, (config.id, 3, :random, 2))
    @test !haskey(rmse, (config.id, 3, :random, 3))   # not run yet

    # Another surrogate can decide instead.
    @test deciding_fits(results, PrecisionSettings(surrogate="Matern12Kernel")).rmse[(config.id, 3, :grid_even, 1)] == 99.0
    # Two matching surrogates per job would be ambiguous.
    @test_throws ErrorException deciding_fits(results, PrecisionSettings(surrogate="Matern"))
end

@testset "deciding_fits: a non-converged fit is tried, but has no RMSE" begin
    config = grid_design()
    random_2_fails = job -> !(job.DOE == :random && job.run == 2)
    results, _ = fake_results([config], better_by_10_percent(0.0; runs=1:2); converged=random_2_fails)
    fits = deciding_fits(results, PrecisionSettings())
    @test (config.id, 3, :random, 2) in fits.tried && !haskey(fits.rmse, (config.id, 3, :random, 2))
    @test haskey(fits.rmse, (config.id, 3, :random, 1))
    @test !((config.id, 3, :random, 3) in fits.tried)   # not run yet

    # Tables from before step 3 wrote the converged rows: every fit counts as converged.
    old = (jobs=results.jobs, fits=filter(row -> row.metric != :converged, results.fits))
    @test haskey(deciding_fits(old, PrecisionSettings()).rmse, (config.id, 3, :random, 2))
end

###############
## 4. Status ##
###############

@testset "ci_half_width is the t-based CI of the mean" begin
    # sd 1, n = 3: t(0.975, 2) / √3
    @test ci_half_width([1.0, 2.0, 3.0], 0.95) ≈ 4.302652729911275 / sqrt(3)
    @test ci_half_width([1.0], 0.95) == Inf
end

@testset "decide_status: done, at the cap, or more" begin
    settings = PrecisionSettings()   # target half-width log(1.10) / 2 ≈ 0.048
    @test decide_status(50, 0.01, 50, 100, settings) == :done
    @test decide_status(49, 0.01, 49, 100, settings) == :more     # precise, but fewer than r_start runs
    @test decide_status(50, 0.10, 50, 100, settings) == :more     # not precise yet
    @test decide_status(100, 0.10, 100, 100, settings) == :at_max
    @test decide_status(90, 0.10, 100, 100, settings) == :at_max  # every run tried, 10 did not converge
end

@testset "runs_to_add: up to r_start first, then one batch, from the runs not tried yet" begin
    settings = PrecisionSettings()   # r_start 50, batch 25
    @test runs_to_add(0, Int[], 100, settings) == 1:50
    @test runs_to_add(50, 1:50, 100, settings) == 51:75
    @test runs_to_add(49, setdiff(1:50, 7), 100, settings) == [7]   # a job that has not run is run first
    @test runs_to_add(49, 1:50, 100, settings) == [51]   # a run lost to non-convergence is replaced
    @test runs_to_add(95, 1:95, 100, settings) == 96:100   # never past R_max
end

@testset "precision_status of a design compared with a deterministic grid" begin
    config = grid_design()
    status_of(rmse; converged=job -> true, precision=PrecisionSettings()) =
        only(eachrow(precision_status(first(fake_results([config], rmse; converged)), configs_of(config); precision)))

    # Little noise: done after the first batch.
    status = status_of(better_by_10_percent(0.01))
    @test (status.comparison, status.DOE, status.n_per_dim) == ("DOE / grid", :random, 3)
    @test (status.R, status.R_max, status.status) == (50, 100, :done)
    @test (status.nonconverged, status.evaluable) == (0, true)
    @test !hasproperty(status, :ratio)   # the stopping rule stays blind to the effect
    @test status.half_width <= status.target == log(1.10) / 2
    @test isempty(status.next_runs) && isempty(status.next_jobs)

    # Much noise: one more batch, 25 runs.
    status = status_of(better_by_10_percent(0.3))
    @test (status.status, status.next_runs) == (:more, collect(51:75))

    # Still imprecise at R_max: stops anyway.
    @test status_of(better_by_10_percent(0.3; runs=1:100)).status == :at_max

    # A gap from a job that has not run is filled first.
    status = status_of(better_by_10_percent(0.01; runs=setdiff(1:50, 7)))
    @test (status.R, status.status, status.next_runs) == (49, :more, [7])

    # A run whose random fit did not converge is replaced by a new run.
    lost(runs) = job -> !(job.DOE == :random && job.run in runs)
    status = status_of(better_by_10_percent(0.01); converged=lost([7]))
    @test (status.R, status.nonconverged, status.evaluable) == (49, 1, true)
    @test (status.status, status.next_runs) == (:more, [51])
    # Up to 10% of the tried runs may be lost; more leaves the cell not evaluable.
    @test status_of(better_by_10_percent(0.01); converged=lost(1:5)).evaluable
    @test !status_of(better_by_10_percent(0.01); converged=lost(1:6)).evaluable
    # Once every run has been tried, the cell is at R_max with fewer complete runs.
    status = status_of(better_by_10_percent(0.3; runs=1:100); converged=lost([7]))
    @test (status.R, status.status) == (99, :at_max)

    # An example's settings replace the defaults.
    @test status_of(better_by_10_percent(0.01; runs=1:20)).status == :more
    @test status_of(better_by_10_percent(0.01; runs=1:20); precision=PrecisionSettings(r_start=20)).status == :done
end

@testset "precision_status with a noisy grid, and a design without results" begin
    noisy = grid_design(y_kind=:simulated, tag=:noisy)
    unrun = StudyConfig(noisy; design_tag=:unrun, master_seed=7)
    # Only the noisy design has results, runs 1 to 50; its grid varies between runs too.
    rmse = job -> job.config_id != noisy.id || job.run > 50 ? nothing :
                  (job.DOE == :grid_even ? 0.1 : 0.09) * spread(0.2, job)
    results, _ = fake_results([noisy, unrun], rmse)
    status = precision_status(results, configs_of(noisy, unrun))

    @test status.design_tag == ["noisy", "unrun"]
    @test status.status == [:more, :more]
    @test status.R == [50, 0]
    # The design without results starts with its first batch.
    @test status.next_runs == [collect(51:75), collect(1:50)]
    # The design without results has no precision yet.
    @test isinf(status.half_width[2])
end

@testset "precision_status of a budget design compares m_max with m_0" begin
    budget = budget_design()
    settings = PrecisionSettings(budget_m0=3)
    # m_max = 4 is 20% better than m_0 = 3. m = 2 is far off and very noisy, but not in the
    # ratio. `missing_job` = (size, run) of one job without results.
    rmse(missing_job=nothing) = job ->
        job.run > 50 || (job.dim_size, job.run) == missing_job ? nothing :
        job.dim_size == 2 ? 5 * spread(3.0, job) :
        job.dim_size == 4 ? 0.08 * spread(0.01, job) : 0.1 * spread(0.01, job)

    status = precision_status(first(fake_results([budget], rmse())), configs_of(budget); precision=settings)
    @test all(==("m_max / m_0"), status.comparison) && all(ismissing, status.n_per_dim)
    @test status.DOE == [:grid_even, :random]
    @test all(==(:done), status.status) && all(==(50), status.R)

    # A missing m = 2 job makes run 5 incomplete, although m = 2 is not in the ratio.
    status = precision_status(first(fake_results([budget], rmse((2, 5)))), configs_of(budget); precision=settings)
    @test all(==(:more), status.status) && all(==(49), status.R)
    @test all(==([5]), status.next_runs)
end

###################
## 5. Next batch ##
###################

@testset "array_ranges writes consecutive indices as ranges" begin
    @test array_ranges([1, 2, 3, 7, 9, 10]) == "1-3,7,9-10"
    @test array_ranges([5]) == "5"
end

@testset "batch_commands submits the indices as one array, or in offset chunks" begin
    script = "slurm/bash_scripts/2_run_jobs.sh PowerTExample"
    @test batch_commands(Int[], script) == String[]
    # One array may run 100 jobs at once.
    @test batch_commands([1, 2, 3, 7, 9, 10], script; sbatch_flags=Returns("--mem=8G")) ==
          ["sbatch --mem=8G --export=ALL,JOB_OFFSET=0 --array=1-3,7,9-10%100 $script"]
    # Jobs with other flags (more memory for the largest size, say) get their own array, which
    # shares the cap.
    @test batch_commands([1, 2, 3, 7, 9, 10], script; sbatch_flags=i -> i <= 3 ? "--mem=8G" : "--mem=64G") == [
        "sbatch --mem=8G --export=ALL,JOB_OFFSET=0 --array=1-3%50 $script",
        "sbatch --mem=64G --export=ALL,JOB_OFFSET=0 --array=7,9-10%50 $script",
    ]
    # Past index 2000: one chunk per 2000 indices, each with its own JOB_OFFSET.
    # The three arrays share the cap of 100: 33 each.
    @test batch_commands([1999, 2000, 2001, 4003], script) == [
        "sbatch --export=ALL,JOB_OFFSET=0 --array=1999-2000%33 $script",
        "sbatch --export=ALL,JOB_OFFSET=2000 --array=1%33 $script",
        "sbatch --export=ALL,JOB_OFFSET=4000 --array=3%33 $script",
    ]
    # Never below one running job per array.
    @test endswith(only(batch_commands([1], script; max_running=0)), "--array=1%1 $script")
end

@testset "batch_indices picks the jobs of the next runs that have not run yet" begin
    # The grid runs 51 to 75 are added too, so every pair is complete.
    config = grid_design()
    results, jobs = fake_results([config], better_by_10_percent(0.3))
    status = precision_status(results, configs_of(config))
    batch = jobs[batch_indices(jobs, status, done_jobs(results))]
    @test Set((job.DOE, job.run) for job in batch) == Set((DOE, r) for DOE in (:grid_even, :random) for r in 51:75)

    # Budget design with one failed job: only that job is rerun, for both DOEs.
    budget = budget_design()
    rmse_budget = job -> job.run > 50 || (job.dim_size, job.run) == (2, 5) ? nothing : 0.1 * spread(0.01, job)
    results, jobs = fake_results([budget], rmse_budget)
    status = precision_status(results, configs_of(budget); precision=PrecisionSettings(budget_m0=3))
    batch = jobs[batch_indices(jobs, status, done_jobs(results))]
    @test Set((job.dim_size, job.DOE, job.run) for job in batch) == Set([(2, :grid_even, 5), (2, :random, 5)])

    # A run lost to non-convergence is not run again: its replacement is.
    results, jobs = fake_results([config], better_by_10_percent(0.01); converged=job -> job.run != 7)
    status = precision_status(results, configs_of(config))
    batch = jobs[batch_indices(jobs, status, done_jobs(results))]
    @test Set((job.DOE, job.run) for job in batch) == Set([(:grid_even, 51), (:random, 51)])
end

@testset "the marginally random grid has no cell: it gets the runs of the cells of its size" begin
    config = StudyConfig(grid_design(); DOEs=[:grid_even, :grid_uneven, :random])
    @test [cell.DOE for cell in design_cells(config, PrecisionSettings())] == [:random]

    # The random design needs another batch, and the marginally random grid gets it too.
    results, jobs = fake_results([config], better_by_10_percent(0.3))
    status = precision_status(results, configs_of(config))
    batch = jobs[batch_indices(jobs, status, done_jobs(results))]
    @test Set((job.DOE, job.run) for job in batch) ==
          Set((DOE, r) for DOE in (:grid_even, :grid_uneven, :random) for r in 51:75)

    # Once the random design is done, only a job of the marginally random grid without a file runs again.
    rmse = job -> (job.DOE, job.run) == (:grid_uneven, 7) ? nothing : better_by_10_percent(0.01)(job)
    results, jobs = fake_results([config], rmse)
    status = precision_status(results, configs_of(config))
    @test only(status.status) == :done
    @test [(job.DOE, job.run) for job in jobs[batch_indices(jobs, status, done_jobs(results))]] == [(:grid_uneven, 7)]
end

@testset "next_batch (step 4) saves precision.csv and returns the status" begin
    config = grid_design()
    results, jobs = fake_results([config], better_by_10_percent(0.3))
    mktempdir() do root
        # The files step 1 and step 3 would have written.
        mkpath(joinpath(root, "jobs"))
        SimulationStrategies.JLD2.jldsave(joinpath(root, "jobs", "all_jobs.jld2"); jobs, configs=configs_of(config))
        summary_dir = write_result_tables(joinpath(root, "results_summary");
            designs=DataFrame(config_id=[config.id], design_tag=["det"]), jobs=results.jobs, fits=results.fits)

        status = next_batch(root, Example(; designs=() -> [], y_factory=power_t, sbatch="--mem=1G"))
        @test only(status.status) == :more

        saved_table = SimulationStrategies._read_table(joinpath(summary_dir, "precision.csv"))
        saved = only(eachrow(saved_table))
        @test (saved.design_tag, saved.config_id, saved.DOE, saved.n_per_dim) == ("det", config.id, :random, 3)
        @test (saved.R, saved.R_max, saved.status) == (50, 100, :more)
        @test saved.half_width ≈ only(status.half_width)
        @test (saved.r_start, saved.batch, saved.level) == (50, 25, 0.95) && saved.sesoi ≈ log(1.10)
        @test String(saved.surrogate) == "Matern52Kernel_" && saved.max_nonconverged == 0.10
        @test (saved.nonconverged, saved.evaluable) == (0, true)
        @test !hasproperty(saved_table, :next_runs)   # internal columns stay out
    end
end
