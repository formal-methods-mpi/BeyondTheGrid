@isdefined(ttest_config) || include("test_helpers.jl")
using SimulationStrategies: compute_sobol_indices, anova_sobol_indices, Distributed

# Small analytical designs of one size each; they draw the same test points (same box, seed
# and test-set size). Each run draws its own test set of the analytical power (`cell_example`).
cell(n) = StudyConfig(ttest_config(n_per_dim=n:n, DOEs=[:grid_even, :random, :lhs]); design_tag=Symbol("cell_$n"))

cheap_gp(training_data) = FitConfig[FitGPConfig(noise_model=:homoscedastic, n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel], maxiter=1000)]
cell_example(configs...) = Example(; designs=() -> [config => power_t(:analytical) for config in configs],
    y_factory=power_t, fit_configs=cheap_gp)
## A prebuilt test set's truth returns its output under the set's name.
cells_truth(y_function) = (x; rng) -> (cells=y_function(x; rng),)

@testset "write_design and write_job_list lay out every design's jobs as one array" begin
    mktempdir() do root
        write_design(root, cell(3))
        write_design(root, cell(2))

        @test write_job_list(root, [cell(3), cell(2)]; runs=1:1) == 6
        jobs, configs = SimulationStrategies.JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs", "configs")
        @test jobs == vcat(build_job_list(cell(3)), build_job_list(cell(2)))
        @test Set(keys(configs)) == Set([cell(3).id, cell(2).id])

        # One config file per design, and the jobs only as the one array: no test sets.
        @test load_config(root, "cell_2").id == cell(2).id
        @test readdir(joinpath(root, "jobs")) == ["all_jobs.jld2"]

        # Two designs with one tag would share a config file.
        @test_throws ErrorException write_job_list(root, [cell(2), cell(2)]; runs=1:1)
    end
end

@testset "step 2's sbatch flags can depend on the training size" begin
    @test Example(; designs=() -> [], y_factory=power_t, sbatch="--mem=1G").sbatch(5) == "--mem=1G"
    @test Example(; designs=() -> [], y_factory=power_t, sbatch=m -> "--mem=$(m)G").sbatch(5) == "--mem=5G"
    mktempdir() do root
        commands = mktemp() do path, io
            redirect_stdout(() -> write_job_list(root, [cell(3), cell(2)]; runs=1:1, sbatch=m -> "--mem=$(m)G"), io)
            flush(io)
            readlines(path)
        end
        @test length(commands) == 2
        @test startswith(commands[1], "sbatch --mem=3G ") && occursin("--array=1-3%50 ", commands[1])
        @test startswith(commands[2], "sbatch --mem=2G ") && occursin("--array=4-6%50 ", commands[2])
    end
end

@testset "step 2 gets a CPU per GP fit: 4 with known noise, 3 without" begin
    noisy = StudyConfig(cell(2); design_tag=:noisy, y_kind=:simulated)
    unreported = StudyConfig(noisy; design_tag=:unreported, y_kwargs=(known_noise=false,))
    for config in (cell(2), noisy, unreported)
        ## The rule against the fits run_job would make of the design's data.
        job = first(build_job_list(config))
        training_data = build_training_data_per_job(job, config, job_y_function(power_t, job, config))
        n_gps = sum(length(c.kernel_functions) for c in default_fit_configs(training_data) if c isa FitGPConfig)
        @test SimulationStrategies.step2_flags(Returns("--mem=1G"), 2, config) == "--mem=1G --cpus-per-task=$n_gps"
        @test SimulationStrategies.step2_flags(Returns(""), 2, config) == "--cpus-per-task=$n_gps"
    end
    mktempdir() do root
        commands = mktemp() do path, io
            redirect_stdout(() -> write_job_list(root, [cell(2), noisy, unreported]; runs=1:1), io)
            flush(io)
            readlines(path)
        end
        @test length(commands) == 2
        @test startswith(commands[1], "sbatch --cpus-per-task=3 ") && occursin("--array=1-3,7-9%50 ", commands[1])
        @test startswith(commands[2], "sbatch --cpus-per-task=4 ") && occursin("--array=4-6%50 ", commands[2])
    end
end

@testset "CPUs beyond one per GP fit run its optimizer starts in parallel, with the same result" begin
    @test SimulationStrategies.step2_flags(Returns("--cpus-per-task=8 --mem=1G"), 2, cell(2)) == "--cpus-per-task=8 --mem=1G"

    set_single_blas_thread!()
    mktempdir() do root
        config = cell(2)
        write_design(root, config)
        write_job_list(root, [config]; runs=1:1)
        example = Example(; designs=() -> [config => power_t(:analytical)], y_factory=power_t,
            fit_configs=training_data -> FitConfig[FitGPConfig(kernel_functions=[Matern52Kernel], n_hyperparameter_starts=3)])
        fit(n_cpus) = withenv(() -> SimulationStrategies.JLD2.load(run_job(root, 1, example), "fit_results"),
            "SLURM_CPUS_PER_TASK" => n_cpus)[:Matern52Kernel_het]
        one, three = fit("1"), fit("3")
        worker = only(Distributed.workers())
        @test worker != 1 && Distributed.remotecall_fetch(Threads.nthreads, worker) == 3
        Distributed.rmprocs(worker)
        @test three.diff == one.diff
    end
end

@testset "run_job fits each GP kernel on its own, as the whole family would" begin
    set_single_blas_thread!()
    mktempdir() do root
        config = cell(2)
        write_design(root, config)
        write_job_list(root, [config]; runs=1:1)
        two_kernels = FitGPConfig(noise_model=:homoscedastic, n_hyperparameter_starts=2,
            kernel_functions=[Matern32Kernel, Matern52Kernel], maxiter=1000)
        example = Example(; designs=() -> [config => power_t(:analytical)], y_factory=power_t,
            fit_configs=training_data -> FitConfig[two_kernels])
        split = SimulationStrategies.JLD2.load(run_job(root, 1, example))
        family = fit_and_evaluate(split["training_data_point"],
            build_test_data(config, config.n_test_points, power_t(:analytical); run=1), two_kernels)
        @test Set(keys(split["fit_results"])) == Set(keys(family))
        @test all(K -> split["fit_results"][K].diff == family[K].diff, keys(family))
    end
end

@testset "run_job fits one array task and summarize_results tabulates every design" begin
    set_single_blas_thread!()
    mktempdir() do root
        # A budget of 100 replications per training set: 100 ÷ 2^3 = 12 per point at
        # n_per_dim = 2, and 100 ÷ 3^3 = 3 at n_per_dim = 3.
        budget = StudyConfig(ttest_config(n_per_dim=2:3, DOEs=[:grid_even, :random, :lhs]);
            design_tag=:budget_100, y_kind=:simulated, n_emp=nothing, budget=100)
        configs = [budget, cell(2)]
        foreach(config -> write_design(root, config), configs)
        n = write_job_list(root, configs; runs=1:1)
        jobs = reduce(vcat, build_job_list.(configs))
        @test [j.n_emp for j in jobs if j.config_id == budget.id] == [12, 12, 12, 3, 3, 3]
        @test all(j -> j.n_emp === nothing, filter(j -> j.config_id == cell(2).id, jobs))

        example = cell_example(configs...)
        files = [run_job(root, i, example) for i in 1:n]
        @test all(isfile, files)
        @test count(contains("jobs_budget_100_results"), files) == 6

        # The job file holds the task's own job, its training data simulated with the job's
        # replications, and one evaluation per fitted surrogate.
        result = SimulationStrategies.JLD2.load(files[4])
        @test result["training_data_point"].job == jobs[4]
        @test all(y -> y.reps == 3, result["training_data_point"].Y)
        @test result["config_id"] == budget.id
        @test collect(keys(result["fit_results"])) == [Matern52Kernel]
        @test result["fit_results"][Matern52Kernel].sobol === nothing
        # And how long the fit took; without a SobolConfig, no Sobol time.
        @test result["fit_results"][Matern52Kernel].fit_seconds > 0
        @test result["fit_results"][Matern52Kernel].sobol_seconds === nothing

        # A job is a pure function of its array index: rerunning it reproduces the file.
        rerun = run_job(root, 4, example)
        @test rerun == files[4]
        @test SimulationStrategies.JLD2.load(rerun, "fit_results")[Matern52Kernel].diff ==
              result["fit_results"][Matern52Kernel].diff

        # The benchmark: one row per design, size and surrogate, pooled over the three DOEs. No
        # column holds a test error, a DOE or a task's index, which would give its DOE away.
        sacct = """
            7_1|COMPLETED|00:01:30|
            7_1.batch|COMPLETED|00:01:30|512M
            7_2|TIMEOUT|1-00:30:00|
            7_2.batch|CANCELLED|1-00:30:01|2097152K
            7_2.extern|COMPLETED|1-00:30:00|0
            7_4|COMPLETED|00:00:36|
            7_4.batch|COMPLETED|00:00:36|
            7_[5-9]|PENDING|00:00:00|
            """
        benchmark = SimulationStrategies._read_table(summarize_benchmark(root, IOBuffer(sacct)))
        @test names(benchmark) == ["design_tag", "n_per_dim", "surrogate", "fits", "not_converged", "max_fit_seconds", "max_sobol_seconds"]
        @test benchmark.design_tag == ["budget_100", "budget_100", "cell_2"] && benchmark.n_per_dim == [2, 3, 2]
        @test all(benchmark.surrogate .== :Matern52Kernel) && all(benchmark.fits .== 3)
        fits_of_size_3 = [SimulationStrategies.JLD2.load(file, "fit_results")[Matern52Kernel] for file in files[4:6]]
        @test benchmark.not_converged[2] == count(fit -> !fit.converged, fits_of_size_3)
        @test benchmark.max_fit_seconds[2] == maximum(fit.fit_seconds for fit in fits_of_size_3)
        @test all(ismissing, benchmark.max_sobol_seconds)
        tasks = SimulationStrategies._read_table(joinpath(root, "results_summary", "benchmark_tasks.csv"))
        @test names(tasks) == ["design_tag", "n_per_dim", "tasks", "completed", "max_hours", "max_gb"]
        @test tasks.tasks == [3, 3, 3] && tasks.completed == [1, 1, 0]
        @test tasks.max_hours == [24.5, 0.01, 0] && tasks.max_gb == [2, 0, 0]

        summary_dir = summarize_results(root)
        # No SobolConfig, so no sobol.csv. benchmark.csv is summarize_benchmark's, from above.
        @test Set(readdir(summary_dir)) == Set(["designs.csv", "jobs.csv", "fits.csv", "local_comparison.csv", "benchmark.csv", "benchmark_tasks.csv"])

        # One row per design and per job; every fit row belongs to a job, every job to a design.
        results = load_results(summary_dir)
        @test Set(results.designs.config_id) == Set([budget.id, cell(2).id])
        @test Set(results.designs.design_tag) == Set(["budget_100", "cell_2"])
        @test nrow(results.jobs) == n
        @test nrow(innerjoin(results.fits, results.jobs; on=[:config_id, :job_id])) == nrow(results.fits)
        @test issubset(results.jobs.config_id, results.designs.config_id)
        fit_results = results_by_design(results).fit_results
        @test Set(keys(fit_results)) == Set(["budget_100", "cell_2"])
        @test Set(fit_results["budget_100"].n_per_dim) == Set([2, 3])

        # The simulated design's jobs carry their replications and MCSE; the analytical one has none.
        budget_jobs = filter(r -> r.config_id == budget.id, results.jobs)
        @test sort(unique(budget_jobs.n_emp)) == [3, 12]
        @test all(r -> r.actual_budget == r.n_emp * r.n_per_dim^3, eachrow(budget_jobs))
        @test all(isfinite, budget_jobs.mean_mcse_training)
        @test !hasproperty(fit_results["cell_2"], :n_emp)

        # One comparison row per random and LHS fit (one kernel, one run), each naming its own
        # job and the grid job of the same design and size it is compared against.
        doe_of = Dict((j.config_id, j.job_id) => j.DOE for j in eachrow(results.jobs))
        @test nrow(results.local_comparison) == 2 * 2 + 2
        @test all(doe_of[(r.config_id, r.job_id_grid)] == :grid_even for r in eachrow(results.local_comparison))
        local_budget = results_by_design(results).local_results["budget_100"]
        @test Set(zip(local_budget.DOE, local_budget.n_per_dim)) == Set([(:random, 2), (:random, 3), (:lhs, 2), (:lhs, 3)])

        # Job files of a config that is no longer the design's current one are refused.
        config_file = joinpath(root, "configs", "config_budget_100.jld2")
        SimulationStrategies.JLD2.jldsave(config_file; config=StudyConfig(budget; budget=99))
        @test_throws ErrorException summarize_results(root)
    end
end

@testset "every run is scored on its own test set" begin
    set_single_blas_thread!()
    mktempdir() do root
        truth = power_t(:analytical)
        per_run = StudyConfig(cell(2); n_training_runs=2, design_tag=:per_run)
        write_design(root, per_run)
        write_job_list(root, [per_run]; runs=1:2)
        jobs = build_job_list(per_run)
        grid_job(run) = only(j for j in jobs if j.DOE == :grid_even && j.run == run)
        run_2_test = build_test_data(per_run, per_run.n_test_points, truth; run=2)
        @test run_2_test.X != build_test_data(per_run, per_run.n_test_points, truth).X

        # Under the deterministic y, the two grid runs fit the same data, but are scored on
        # their own test points.
        diff(job) = SimulationStrategies.JLD2.load(
            run_job(root, findfirst(==(job), jobs), cell_example(per_run)),
            "fit_results")[Matern52Kernel].diff
        training = build_training_data_per_job(grid_job(2), per_run, truth)
        expected = fit_and_evaluate(training, run_2_test, only(cheap_gp(training)))
        @test diff(grid_job(2)) == expected[Matern52Kernel].diff
        @test diff(grid_job(1)) != diff(grid_job(2))
    end
end

@testset "summarize_results needs result directories" begin
    mktempdir() do root
        mkpath(joinpath(root, "results_large"))
        @test_throws ErrorException summarize_results(root)
    end
end

@testset "default_fit_configs fits the exact GPs, then XGBoost and the net" begin
    configs = default_fit_configs(small_training_data())
    @test length(configs) == 3
    # The config defaults are the study's settings: a change here changes every fit.
    gp = configs[1]
    @test gp isa FitGPConfig && gp.noise_model === :known_plus_nugget
    @test gp.n_hyperparameter_starts == 5
    @test gp.kernel_functions == [Matern12Kernel, Matern32Kernel, Matern52Kernel]
    @test configs[2] isa FitXGBoostConfig
    @test (configs[2].num_round, configs[2].patience, configs[2].eta) == (10_000, 20, 0.1)
    @test configs[3] isa FitNeuralNetConfig
    @test (configs[3].n_epochs, configs[3].patience) == (100_000, 100)
    # With known noise, the homoscedastic Matérn-5/2 joins as the noise model's robustness check.
    noisy = default_fit_configs(first(small_correlation_training_data()))
    @test length(noisy) == 4 && noisy[1].noise_model === :known_plus_nugget
    @test noisy[2] isa FitGPConfig && noisy[2].noise_model === :homoscedastic
    @test noisy[2].kernel_functions == [Matern52Kernel]
    # An example with other GPs swaps only the GPs.
    sparse = FitSparseGPConfig()
    @test (sparse.n_hyperparameter_starts, sparse.n_inducing, sparse.noise_model) == (3, 768, :known_plus_nugget)
    @test sparse.kernel_functions == gp.kernel_functions
    swapped = default_fit_configs(small_training_data(); gps=[sparse])
    @test length(swapped) == 3 && swapped[1] === sparse
end

@testset "an Example drives the three steps" begin
    set_single_blas_thread!()
    mktempdir() do root
        example = Example(;
            designs=() -> [cell(3) => power_t(:analytical), cell(2) => power_t(:analytical)],
            y_factory=power_t,
            fit_configs=cheap_gp,
            sbatch="--mem=1G",
        )
        n = prepare_jobs(root, example)
        @test n == 6
        @test load_config(root, "cell_2").id == cell(2).id

        files = [run_job(root, i, example) for i in 1:n]
        @test all(isfile, files)

        summary_dir = summarize_results(root)
        @test Set(load_results(summary_dir).designs.design_tag) == Set(["cell_2", "cell_3"])
    end
end

@testset "prebuilt test sets: step 0 builds them, step 1 reads them back" begin
    mktempdir() do root
        # Both designs draw the same test points, so they can share one prebuilt set. They
        # have one run each, so step 0 builds one set.
        cells = PrebuiltTestSet(cell(2); truth=cells_truth(power_t(:analytical)), settings=(version=1,))
        example = Example(;
            designs=() -> [cell(2) => :cells, cell(3) => :cells],
            y_factory=power_t, fit_configs=cheap_gp, test_sets=(cells=cells,))

        @test_throws ErrorException prepare_jobs(root, example)               # before step 0
        @test_throws ErrorException build_prebuilt_test_set(root, example, 2)  # only one set
        file = only(build_prebuilt_test_set(root, example, 1))
        saved = SimulationStrategies.JLD2.load(file, "fingerprint")
        @test saved == (family=:cells, lower_bounds=cell(2).lower_bounds, upper_bounds=cell(2).upper_bounds,
                        master_seed=cell(2).master_seed, n_test_points=cell(2).n_test_points, version=1)
        # Built with the current settings, so a second run keeps the file.
        modified = mtime(file)
        @test build_prebuilt_test_set(root, example, 1) == [file] && mtime(file) == modified

        @test prepare_jobs(root, example) == 6
        # Step 2 reads the set step 0 built, for the job's design and run.
        test_data = SimulationStrategies.example_test_set(root, example, cell(3), 1)
        @test test_data.X == SimulationStrategies.JLD2.load(file, "test_data").X
        @test test_data.job.config_id == cell(3).id

        # A set built with other settings is refused, and so is a design drawing other points.
        rebuilt = PrebuiltTestSet(cell(2); truth=cells_truth(power_t(:analytical)), settings=(version=2,))
        @test_throws ErrorException prepare_jobs(root,
            Example(; designs=example.designs, y_factory=power_t, test_sets=(cells=rebuilt,)))
        @test_throws ErrorException prepare_jobs(root,
            Example(; designs=() -> [StudyConfig(cell(2); master_seed=99) => :cells],
                    y_factory=power_t, test_sets=(cells=cells,)))
        # A design with more runs than the set is built for is refused.
        @test_throws ErrorException prepare_jobs(root,
            Example(; designs=() -> [StudyConfig(cell(2); n_training_runs=2) => :cells],
                    y_factory=power_t, test_sets=(cells=cells,)))
    end
end

@testset "prebuilt test sets drawn per run: step 0 builds one per run, as the batches need them" begin
    set_single_blas_thread!()
    mktempdir() do root
        # A Monte Carlo truth, as CorrelationExample's, so that its error is reported in step 3.
        truth = power_t(:simulated; n_reps=1000)
        per_run(n) = StudyConfig(cell(n); n_training_runs=3)
        cells = PrebuiltTestSet(per_run(2); truth=cells_truth(truth), settings=(version=1,))
        example = Example(;
            designs=() -> [per_run(2) => :cells, per_run(3) => :cells],
            y_factory=power_t, fit_configs=cheap_gp, test_sets=(cells=cells,),
            precision=PrecisionSettings(r_start=2))
        step_0_array(err) = match(r"--array=(\S+) ", err.msg).captures[1]

        # One step 0 task per run; step 1 needs the sets of its first r_start runs.
        @test SimulationStrategies.prebuilt_tasks(example) == [([:cells], 1), ([:cells], 2), ([:cells], 3)]
        err = try prepare_jobs(root, example) catch e e end
        @test err isa ErrorException && step_0_array(err) == "1-2"
        files = [only(build_prebuilt_test_set(root, example, task)) for task in 1:2]
        @test basename.(files) == ["test_data_cells_run_1.jld2", "test_data_cells_run_2.jld2"]
        @test prepare_jobs(root, example) == 2 * 3 * 3   # two designs, three runs, three DOEs

        # A job of run 2 is scored on the set step 0 built for run 2.
        run_2 = SimulationStrategies.example_test_set(root, example, per_run(3), 2)
        built = build_test_data(per_run(2), per_run(2).n_test_points, truth; run=2)
        @test run_2.X == built.X && outcome.(run_2.Y) == outcome.(built.Y)
        @test run_2.X != SimulationStrategies.example_test_set(root, example, per_run(3), 1).X   # run 1's
        jobs = SimulationStrategies.JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs")
        @test isfile(run_job(root, findfirst(j -> j.run == 2, jobs), example))
        # The benchmark reports what each step 0 task cost.
        step_0 = SimulationStrategies._read_table(joinpath(dirname(summarize_benchmark(root, IOBuffer())), "benchmark_step0.csv"))
        @test step_0.file == basename.(files) && all(==("test set"), step_0.step)
        @test all(step_0.seconds .> 0) && all(step_0.threads .== Threads.nthreads()) && all(step_0.peak_gb .> 0)

        # Step 3 reports the reference NRMSE of the set of run 2 only, the run with results.
        test_sets = load_results(summarize_results(root)).test_sets
        @test test_sets.test_set == ["cells"] && test_sets.run == [2]
        noise_var = [SimulationStrategies.power_noise_var(y.power, y.reps) for y in run_2.Y]
        @test only(test_sets.reference_nrmse) ≈ sqrt(mean(noise_var)) / std(outcome.(run_2.Y))

        # Run 3 is not built yet: a batch with it stops at the step 0 command of its task.
        err = try SimulationStrategies.require_prebuilt_test_sets(root, example, example.designs(), config -> 3:3) catch e e end
        @test err isa ErrorException && step_0_array(err) == "3"
    end
end

@testset "Sobol references: step 0 builds one per prebuilt test set, true_sobol_indices reads it" begin
    mktempdir() do root
        # Both designs share the set, and so its Sobol sample. With the analytical power as
        # the set's truth, the reference must equal the indices computed directly.
        sobol = c -> SobolConfig(c; n_samples=2^6)
        set(truth, version) = (cells=PrebuiltTestSet(cell(2); truth=cells_truth(truth), settings=(version=version,)),)
        designs() = [cell(2) => :cells, cell(3) => :cells]
        example = Example(; designs, y_factory=power_t, sobol, test_sets=set(power_t(:analytical), 1))

        @test_throws ErrorException true_sobol_indices(example, cell(3); root)   # before step 0
        @test_throws ErrorException build_sobol_reference(root, example, 2)      # only one set
        @test SimulationStrategies.JLD2.load(only(build_sobol_reference(root, example, 1)), "cost").seconds > 0
        @test_throws ArgumentError true_sobol_indices(example, cell(3))   # no example folder
        reference = true_sobol_indices(example, cell(3); root)
        direct = compute_sobol_indices(xs -> [calc_power_t(x.d, x.n, x.n, x.alpha) for x in xs], sobol(cell(3)))
        @test reference.S1 == direct.S1 && reference.ST == direct.ST

        # A reference built with other settings is refused.
        @test_throws ErrorException true_sobol_indices(
            Example(; designs, y_factory=power_t, sobol, test_sets=set(power_t(:analytical), 2)), cell(3); root)

        # A Monte Carlo truth simulates each point of the sample on its own stream, however the
        # threads run: the head of purpose 5, jumped 2^128 draws per point.
        truth = power_t(:simulated; n_reps=100)
        built = SimulationStrategies.JLD2.load(only(build_sobol_reference(root,
            Example(; designs, y_factory=power_t, sobol, test_sets=set(truth, 3)), 1)), "indices")
        head = rng_purpose(cell(2).master_seed, 5)
        expected = compute_sobol_indices(xs -> [outcome(truth(x; rng=Random.jump_128(head, i - 1))) for (i, x) in enumerate(xs)], sobol(cell(2)))
        @test built.S1 == expected.S1 && built.ST == expected.ST
    end
end

@testset "prebuilt test sets that share a truth: one step 0 task builds them from one simulation" begin
    mktempdir() do root
        power, calls = power_t(:analytical), Threads.Atomic{Int}(0)
        truth(x; rng) = (Threads.atomic_add!(calls, 1); (a=power(x; rng), b=power(x; rng)))
        sets = (a=PrebuiltTestSet(cell(2); truth), b=PrebuiltTestSet(cell(3); truth))
        example = Example(; designs=() -> [cell(2) => :a, cell(3) => :b], y_factory=power_t, test_sets=sets,
            sobol=c -> SobolConfig(c; n_samples=2^6))

        @test SimulationStrategies.prebuilt_tasks(example) == [([:a, :b], 1)]
        files = build_prebuilt_test_set(root, example, 1)
        @test basename.(files) == ["test_data_a_run_1.jld2", "test_data_b_run_1.jld2"]
        @test calls[] == cell(2).n_test_points   # one simulation for both sets
        a, b = SimulationStrategies.JLD2.load.(files)
        @test a["test_data"].X == b["test_data"].X && b["test_data"].job.config_id == cell(3).id
        @test haskey(a, "cost") && !haskey(b, "cost")   # the benchmark counts the task once

        # The Sobol references too: one task, one simulation of the sample for both sets.
        calls[] = 0
        @test length(build_sobol_reference(root, example, 1)) == 2
        @test calls[] == 2^6 * (2 * fieldcount(PowerTInput) + 2)

        # The sets of a shared truth must draw the same points.
        @test_throws ArgumentError Example(; designs=example.designs, y_factory=power_t,
            test_sets=(a=sets.a, b=PrebuiltTestSet(StudyConfig(cell(3); master_seed=99); truth)))
    end
end

example_file(name) = joinpath(@__DIR__, "..", "slurm", "julia_scripts", "examples", "$name.jl")

@testset "the example files reproduce the config ids of their results" begin
    # The ids the examples' job and result files carry. A design whose id changes no longer
    # matches its files: update an id here only together with rerunning that design.
    expected = Dict(
        "PowerTExample" => Dict(
            "restricted_noise_free" => "6e97a3b99f15",
            "restricted_noisy" => "f8057b8e92aa",
            "hole" => "e66991a2b0ca",
            "jump" => "39cb583f6347",
            "extended_noisy" => "71cd1f2aa0c6",
            "four" => "3fd3df0934cd",
            "budget_512" => "155686fd1ca3",
            "budget_67527" => "e3d58de0c591",
            "adaptive_budget" => "7d6e590de040",
        ),
        "PowerANCOVAExample" => Dict(
            "extended_noise_free" => "1e7dc31a65e6",
            "extended_noisy" => "3a39d7f04432",
            "restricted_noise_free" => "36bfeb7b38b6",
            "restricted_noisy" => "3caa8514a40d",
            "budget_7776" => "0313c78688aa",
            "budget_243000" => "91082ac2b512",
        ),
        "CorrelationExample" => Dict(
            "budget_81000" => "889584758bcc",
            "budget_4096" => "92621d68a57a",
            "extended_noise_free" => "4f09df0ee726",
            "extended_noisy" => "9c4bc3e9de85",
            "kendall_vs_pearson_budget_81000" => "4480ba84d5d5",
            "kendall_vs_pearson_budget_4096" => "39ec7a93e8b0",
            "kendall_vs_pearson_extended_noise_free" => "c22be811daa6",
            "kendall_vs_pearson_extended_noisy" => "577f78a01cd5",
            "kendall_vs_pearson_restricted_noise_free" => "3ff50a98cacd",
            "kendall_vs_pearson_restricted_noisy" => "c1f88d36f45e",
            "kendall_vs_spearman_budget_81000" => "2021de231e24",
            "kendall_vs_spearman_budget_4096" => "bfbada2bb9dc",
            "kendall_vs_spearman_extended_noise_free" => "9d5638a54ea3",
            "kendall_vs_spearman_extended_noisy" => "4b291cc7fd7f",
            "kendall_vs_spearman_restricted_noise_free" => "50f1c88df3b7",
            "kendall_vs_spearman_restricted_noisy" => "3adcce95f503",
            "restricted_noise_free" => "02f28bfe3d33",
            "restricted_noisy" => "d8c217728401",
            "spearman_vs_pearson_budget_81000" => "fe0d9476836d",
            "spearman_vs_pearson_budget_4096" => "9b7bff9737cb",
            "spearman_vs_pearson_extended_noise_free" => "4e33f0e7cbd1",
            "spearman_vs_pearson_extended_noisy" => "7745f2589391",
            "spearman_vs_pearson_restricted_noise_free" => "5bd439f95682",
            "spearman_vs_pearson_restricted_noisy" => "85f83e8762b3",
        ),
    )
    for (name, ids) in expected
        example = load_example(example_file(name))
        # load_example defined `designs` after this testset started running.
        designs = Base.invokelatest(example.designs)
        @test length(designs) == length(ids)
        @test Dict(String(config.design_tag) => config.id for (config, _) in designs) == ids
    end
end

@testset "a pilot runs every design of its example once, with other seeds and config ids" begin
    study, pilot_example = load_example(example_file("PowerANCOVAExample")), load_example(example_file("PowerANCOVAPilot"))
    designs, pilot_designs = Base.invokelatest(study.designs), Base.invokelatest(pilot_example.designs)
    @test length(pilot_designs) == length(designs)
    for ((config, _), (once, _)) in zip(designs, pilot_designs)
        @test once.design_tag == config.design_tag && once.id != config.id
        @test once.n_training_runs == 1 && once.master_seed > SimulationStrategies.PILOT_SEED
    end
    # Fixed seeds: the same, whatever the study's seeds are, and shared where the study's are.
    study_seeds = [config.master_seed for (config, _) in designs]
    pilot_seeds = [once.master_seed for (once, _) in pilot_designs]
    @test sort(unique(pilot_seeds)) == SimulationStrategies.PILOT_SEED .+ (1:length(unique(study_seeds)))
    @test [a == b for a in study_seeds, b in study_seeds] == [a == b for a in pilot_seeds, b in pilot_seeds]
    @test pilot_example.precision.r_start == 1 && pilot_example.precision.budget_m0 == study.precision.budget_m0

    # Prebuilt test sets move with their designs, or step 1 would refuse them.
    correlation = load_example(example_file("CorrelationPilot"))
    for (config, name) in Base.invokelatest(correlation.designs)
        @test SimulationStrategies.check_prebuilt_set(correlation, name, config)   # throws for a mismatch
    end
    @test all(set -> set.config.n_training_runs == 1, values(correlation.test_sets))
end

@testset "a pilot's job file holds what the benchmark reads, but no result" begin
    set_single_blas_thread!()
    mktempdir() do root
        example = pilot(Example(; designs=() -> [cell(2) => power_t(:analytical)], y_factory=power_t,
            fit_configs=cheap_gp, sobol=c -> SobolConfig(c; n_samples=2^6)))
        config = first(only(example.designs()))
        write_design(root, config)
        write_job_list(root, [config]; runs=1:1)
        fit = SimulationStrategies.JLD2.load(run_job(root, 1, example), "fit_results")[Matern52Kernel]
        @test isempty(fit.diff) && fit.pred_sd === nothing && fit.sobol === nothing && fit.surrogate_obj === nothing
        @test fit.fit_seconds > 0 && fit.sobol_seconds > 0
        @test only(SimulationStrategies._read_table(summarize_benchmark(root, IOBuffer())).not_converged) == !fit.converged
    end
end

@testset "SobolExample defines uniquely tagged designs and fits the sparse GP" begin
    example = load_example(example_file("SobolExample"))
    designs = Base.invokelatest(example.designs)
    @test length(designs) == 4 * 2 + 2   # presets x y_kinds, and one design per budget
    @test allunique(config.design_tag for (config, _) in designs)
    fits = Base.invokelatest(example.fit_configs, small_training_data())
    @test fits[1] isa FitSparseGPConfig && fits[2] isa FitXGBoostConfig && fits[3] isa FitNeuralNetConfig
    # With known noise, the homoscedastic sparse Matérn-5/2 joins, as in default_fit_configs.
    noisy = Base.invokelatest(example.fit_configs, first(small_correlation_training_data()))
    @test length(noisy) == 4 && all(fit -> fit isa FitSparseGPConfig, noisy[1:2])
    @test noisy[2].noise_model === :homoscedastic && noisy[2].kernel_functions == [Matern52Kernel]
    @test noisy[2].n_inducing == noisy[1].n_inducing == length(first(small_correlation_training_data()).X) - 1
    # Step 4 decides on the heteroscedastic sparse fit alone; a prefix matching both would throw.
    keys = [gp_result_key(fit, Matern52Kernel) for fit in noisy[1:2]]
    @test count(key -> startswith(String(key), example.precision.surrogate), keys) == 1

    # Only the designs with the graded preset reach the largest size, where the primary GP is the
    # only one, with a CPU per optimizer start.
    for (config, _) in designs
        graded = config.y_kwargs.a == SOBOL_G_A_PRESETS.graded
        @test config.n_per_dim == (graded ? (3:5) : (3:4))
        graded || continue
        job = only(j for j in build_job_list(config) if j.dim_size == 5 && j.run == 1 && j.DOE == :random)
        training_data = Base.invokelatest(build_training_data_per_job, job, config, job_y_function(example.y_factory, job, config))
        gp, others... = Base.invokelatest(example.fit_configs, training_data)
        @test gp_result_key(gp, only(gp.kernel_functions)) == Symbol(example.precision.surrogate)
        @test gp.n_inducing == FitSparseGPConfig().n_inducing && typeof.(others) == [FitXGBoostConfig, FitNeuralNetConfig]
        @test occursin("--cpus-per-task=$(gp.n_hyperparameter_starts) ", SimulationStrategies.step2_flags(example.sbatch, 5, config))
    end
end

@testset "SobolExactExample refits the study's own graded jobs with the exact GP" begin
    study, exact = load_example(example_file("SobolExample")), load_example(example_file("SobolExactExample"))
    study_designs = Dict(config.design_tag => config for (config, _) in Base.invokelatest(study.designs))
    designs = Base.invokelatest(exact.designs)
    @test [config.design_tag for (config, _) in designs] == [:graded_noise_free, :graded_noisy]
    for (config, _) in designs
        study_config = study_designs[config.design_tag]
        @test config.n_per_dim == 3:4 && config.id != study_config.id
        # The same jobs under the same ids, which seed the training data.
        cells(c) = [(job.job_id, job.dim_size, job.run, job.DOE, job.n_emp) for job in build_job_list(c)]
        @test cells(config) == first(cells(study_config), length(cells(config)))
        # The first and the last run of the smaller size, and the first of the larger one.
        n = length(config.DOEs) * config.n_training_runs
        for id in (1, n, n + 1)
            data(example, c) = (job = build_job_list(c)[id];
                Base.invokelatest(build_training_data_per_job, job, c, job_y_function(example.y_factory, job, c)))
            a, b = data(exact, config), data(study, study_config)
            @test a.X == b.X && outcome.(a.Y) == outcome.(b.Y)
            @test SimulationStrategies.known_noise_var(a.Y) == SimulationStrategies.known_noise_var(b.Y)
        end
        @test SimulationStrategies.test_points(config) == SimulationStrategies.test_points(study_config)
    end

    # One exact fit with the sparse GP's noise model and number of starts. Step 4 decides on it.
    fit = only(Base.invokelatest(exact.fit_configs, small_training_data()))
    @test fit isa FitGPConfig && fit.kernel_functions == [Matern52Kernel]
    sparse = first(Base.invokelatest(study.fit_configs, small_training_data()))
    @test (fit.n_hyperparameter_starts, fit.noise_model) == (sparse.n_hyperparameter_starts, sparse.noise_model) == (3, :known_plus_nugget)
    @test startswith(String(gp_result_key(fit, Matern52Kernel)), exact.precision.surrogate)
    @test occursin("--cpus-per-task=3 ", exact.sbatch(4)) && occursin("--cpus-per-task=1 ", exact.sbatch(3))
end

@testset "CorrelationExample scores every design on prebuilt test sets of its points, one per run" begin
    example = load_example(example_file("CorrelationExample"))
    test_points(c) = (c.lower_bounds, c.upper_bounds, c.master_seed, c.n_test_points)
    for (config, name) in Base.invokelatest(example.designs)
        @test name isa Symbol && haskey(example.test_sets, name)
        @test test_points(config) == test_points(example.test_sets[name].config)
    end
    # The y variants of a seed share one truth, so one step 0 task builds their four sets.
    groups = SimulationStrategies.prebuilt_groups(example.test_sets)
    @test length(groups) == 5 && all(names -> length(names) == 4, groups)
    @test all(names -> allequal(example.test_sets[name].config.master_seed for name in names), groups)
    # The fingerprint the test sets are saved with: a change makes step 0 rebuild them all.
    @test SimulationStrategies.prebuilt_fingerprint(:budget, example.test_sets.budget) == (
        family=:budget,
        lower_bounds=CorrelationInput(0.1, 30, 0.15, 2.1),
        upper_bounds=CorrelationInput(0.5, 150, 0.4, 15.0),
        master_seed=991,
        n_test_points=10_000,
        n_reps=100_000,
        correlation_type=:pearson,
    )
end

@testset "anova_sobol_rows and true_sobol_indices rebuild a design's grid ANOVA and its truth" begin
    config = cell(3)
    example = Example(; designs=() -> [config => power_t(:analytical)], y_factory=power_t,
                      sobol=c -> SobolConfig(c; n_samples=2^6))
    jobs = build_job_list(config)
    grid = filter(job -> job.DOE === :grid_even, jobs)

    # Only the grid jobs among the ids, each on the training data run_job simulated.
    rows = anova_sobol_rows(example, config, Set(job.job_id for job in jobs))
    td = build_training_data_per_job(first(grid), config, job_y_function(power_t, first(grid), config))
    expected = DataFrame(sobol_result_rows(training_data_key(td), :ANOVA, anova_sobol_indices(td.X, outcome.(td.Y))))
    @test nrow(rows) == length(grid) * nrow(expected)
    @test all(rows.kernel .== :ANOVA) && all(rows.DOE .== :grid_even)
    @test rows.value[1:nrow(expected)] == expected.value

    # The truth is the design's test-set function on the example's Sobol sample.
    truth = true_sobol_indices(example, config)
    direct = compute_sobol_indices(xs -> [calc_power_t(x.d, x.n, x.n, x.alpha) for x in xs], SobolConfig(config; n_samples=2^6))
    @test truth.S1 == direct.S1 && truth.ST == direct.ST
end
