## The shared bodies of the Slurm steps (slurm/julia_scripts/), from step 0 (prebuilt test
## sets) to step 4 (the next batch), and the `Example` each example file ends with. Every step
## takes the example's data folder `root`; the README shows its layout.

"""
    datadir(parts...) -> String

A path under the repository's `data/` folder, which holds one folder per example
(`datadir("<Example>")`, the `root` every step takes). Anchored to the package's own folder,
so it resolves the same in the cluster image (`/opt/project`), from the docs environment
and from a local checkout.
"""
datadir(parts...) = joinpath(pkgdir(@__MODULE__), "data", parts...)

#################
## The example ##
#################
"""
    Example(; designs, y_factory, fit_configs=default_fit_configs,
            sobol=config -> nothing, sbatch="", test_sets=(;), precision=PrecisionSettings())

What the Slurm steps need of one example. `slurm/julia_scripts/examples/<name>.jl` ends with
one, and the steps work in `datadir("<name>")`. `designs()` returns `config => truth` pairs,
`truth` a y-function or the name of one of the `PrebuiltTestSet`s in `test_sets`, which step 0
builds. `y_factory(y_kind; kwargs...)` makes the training y-function, `fit_configs(training_data)`
the surrogates and `sobol(config)` a `SobolConfig` or `nothing`. `sbatch` holds the `--mem` and
`--time` flags of step 2: one string, or a function of a job's training size `m` (levels per
factor) that returns them; the CPUs follow from the design (`step2_flags`), unless the flags set
them. `precision` is the stopping rule. Only `pilot` sets `blind`.
"""
struct Example
    designs::Function
    y_factory::Function
    fit_configs::Function
    sobol::Function
    sbatch::Function
    test_sets::NamedTuple
    precision::PrecisionSettings
    blind::Bool
end

function Example(; designs::Function, y_factory::Function,
                 fit_configs::Function=default_fit_configs, sobol::Function=config -> nothing,
                 sbatch::Union{AbstractString,Function}="", test_sets::NamedTuple=(;),
                 precision::PrecisionSettings=PrecisionSettings())
    all(set -> set isa PrebuiltTestSet, test_sets) ||
        throw(ArgumentError("Every entry of test_sets must be a PrebuiltTestSet."))
    for names in prebuilt_groups(test_sets)
        allequal((test_points(test_sets[name].config)..., test_sets[name].config.n_training_runs) for name in names) ||
            throw(ArgumentError("The test sets $(join(names, ", ")) share a truth, so step 0 builds them together, " *
                                "but they differ in box, master_seed, n_test_points or n_training_runs."))
    end
    return Example(designs, y_factory, fit_configs, sobol, sbatch isa Function ? sbatch : Returns(String(sbatch)),
                   test_sets, precision, false)
end

"""
    load_example(file) -> Example

Evaluate an example file in a module of its own and return the `Example` it ends with.
The module keeps the names one example file defines (`n_emp`, `designs`, ...) apart from
every other example's and from the caller's.
"""
function load_example(file::AbstractString)
    name = splitext(basename(file))[1]
    example = Base.include(Module(Symbol(name)), file)
    example isa Example || error("$file must end with an Example, but evaluates to a $(typeof(example)).")
    return example
end

## The seeds of a pilot: PILOT_SEED + 1, + 2, ..., fixed, so that a pilot keeps its seeds when
## the study's are drawn later.
const PILOT_SEED = 20_261_112

"""
    pilot(example::Example) -> Example

The pilot of `example`, for testing and timing the pipeline before the study runs: every
design once (one run), with fixed seeds of its own. The k-th distinct seed of the study's
designs becomes `PILOT_SEED + k`, so designs that share a seed (and a prebuilt test set) still
do, whatever the study's seeds are; the config ids differ, so a pilot shares no file with the
study. It is `blind`: its job files hold no test error and no Sobol estimate. An example file
that ends with `pilot(load_example(...))` runs through the same steps as any other.
"""
function pilot(example::Example)
    ## invokelatest: `pilot(load_example(...))` is one statement, so `designs` is newer than this call.
    seeds = unique(config.master_seed for (config, _) in Base.invokelatest(example.designs))
    pilot_seed = Dict(seed => PILOT_SEED + k for (k, seed) in enumerate(seeds))
    once(config) = StudyConfig(config; master_seed=pilot_seed[config.master_seed], n_training_runs=1)
    precision = PrecisionSettings(; (f => getfield(example.precision, f) for f in fieldnames(PrecisionSettings))..., r_start=1)
    return Example(() -> [once(config) => truth for (config, truth) in example.designs()],
        example.y_factory, example.fit_configs, example.sobol, example.sbatch,
        map(set -> PrebuiltTestSet(once(set.config), set.truth, set.settings), example.test_sets), precision, true)
end

################################
## Step 0: prebuilt test sets ##
################################
"""
    PrebuiltTestSet(config; truth, settings=(;))

A test set too expensive for step 1, e.g. because its `truth` is itself a large Monte Carlo
simulation. Step 0 builds one per run, its points drawn as `config` draws them, and saves it
with `settings`: what `truth` depends on beyond `config` (e.g. its replications), so that a
set built with other settings is refused. `truth(x; rng)` returns a NamedTuple: the output of
every set that shares this `truth`, under the set's name. Step 0 builds such sets together,
from one simulation (`prebuilt_groups`).
"""
struct PrebuiltTestSet
    config::StudyConfig
    truth::Function
    settings::NamedTuple
end

PrebuiltTestSet(config::StudyConfig; truth::Function, settings::NamedTuple=(;)) =
    PrebuiltTestSet(config, truth, settings)

## Where step 0 saves run `run` of the prebuilt test set `name`, under the example folder `root`.
prebuilt_test_set_file(root::AbstractString, name::Symbol, run::Integer) =
    joinpath(root, "test_data", "test_data_$(name)_run_$(run).jld2")

## What the test points a config draws for each of its runs depend on.
test_points(config::StudyConfig) = (config.lower_bounds, config.upper_bounds, config.master_seed, config.n_test_points)

## What a prebuilt test set is built from, saved next to it. A saved set whose fingerprint
## differs from the current one is stale.
prebuilt_fingerprint(name::Symbol, set::PrebuiltTestSet) = (
    family=name,
    lower_bounds=set.config.lower_bounds,
    upper_bounds=set.config.upper_bounds,
    master_seed=set.config.master_seed,
    n_test_points=set.config.n_test_points,
    set.settings...,
)

## Whether step 0 has saved run `run` of the prebuilt test set `name` with the current settings.
function prebuilt_is_current(root::AbstractString, example::Example, name::Symbol, run::Integer)
    file = prebuilt_test_set_file(root, name, run)
    return isfile(file) && JLD2.load(file, "fingerprint") == prebuilt_fingerprint(name, example.test_sets[name])
end

## The names of the prebuilt test sets in `test_sets` that share a truth, one vector per truth.
## Step 0 builds each group in one task per run, from one simulation; `Example` checks that the
## sets of a group draw the same points.
prebuilt_groups(test_sets::NamedTuple) =
    [[name for (name, set) in pairs(test_sets) if set.truth === truth] for truth in unique(set.truth for set in test_sets)]

## The array tasks of step 0, one `(names, run)` per group of prebuilt test sets
## (`prebuilt_groups`) and run. Sorted by run, so that the tasks of the first runs come first.
function prebuilt_tasks(example::Example)
    tasks = [(names, run) for names in prebuilt_groups(example.test_sets)
             for run in 1:example.test_sets[first(names)].config.n_training_runs]
    return sort(tasks; by=last)
end

## The step 0 command that builds the prebuilt test sets `needed` (`(name, run)` pairs) of `example`.
function step_0_command(root::AbstractString, example::Example, needed)
    indices = findall(((names, run),) -> any(name -> (name, run) in needed, names), prebuilt_tasks(example))
    return "sbatch --array=$(array_ranges(indices)) slurm/bash_scripts/0_build_test_sets.sh $(basename(root))"
end

"""
    build_prebuilt_test_set(root, example::Example, task_id) -> Vector{String}

Step 0: build and save the prebuilt test sets of array task `task_id` (one group of sets that
share a truth, and one run), threaded over `Threads.nthreads()`, unless they are already saved
with the current settings. Returns their files.
"""
function build_prebuilt_test_set(root::AbstractString, example::Example, task_id::Integer)
    tasks = prebuilt_tasks(example)
    1 <= task_id <= length(tasks) || error(
        "Array task $task_id is out of range: $(basename(root)) has $(length(tasks)) step 0 tasks. Submit with: " *
        "sbatch --array=1-$(length(tasks)) slurm/bash_scripts/0_build_test_sets.sh $(basename(root))")
    names, run = tasks[task_id]
    files = [prebuilt_test_set_file(root, name, run) for name in names]
    stale = filter(name -> !prebuilt_is_current(root, example, name, run), names)
    isempty(stale) && return files

    (; config, truth) = example.test_sets[first(names)]
    n = config.n_test_points
    elapsed = @elapsed begin
        X = build_test_doe(config, n; run)
        rngs = test_point_rngs(config.master_seed, n; run)
        outputs = Vector{NamedTuple}(undef, n)
        Threads.@threads :dynamic for i in 1:n
            outputs[i] = truth(X[i]; rng=rngs[i])
        end
    end
    # The task's cost goes with its first set only, so that the benchmark counts each task once.
    cost = (seconds=elapsed, threads=Threads.nthreads(), peak_gb=Sys.maxrss() / 2^30)
    for name in stale
        set = example.test_sets[name]
        test_data = SimulationData(X, [output[name] for output in outputs], test_job(set.config, n; run))
        file = prebuilt_test_set_file(root, name, run)
        JLD2.jldsave(joinpath(mkpath(dirname(file)), basename(file)); test_data,
            fingerprint=prebuilt_fingerprint(name, set), (name == first(stale) ? (; cost) : (;))...)
    end
    return files
end

## Where step 0 saves the Sobol reference of the prebuilt test set `name`: in results_summary/,
## which git tracks, since the plots read it.
sobol_reference_file(root::AbstractString, name::Symbol) =
    joinpath(root, "results_summary", "sobol_reference_$(name).jld2")

## What the Sobol reference of the prebuilt test set `name` is built from: the set's truth and
## the Sobol sample of its config. A saved reference whose fingerprint differs is stale.
sobol_reference_fingerprint(example::Example, name::Symbol) = (
    prebuilt_fingerprint(name, example.test_sets[name])...,
    n_sobol_samples=example.sobol(example.test_sets[name].config).n_samples,
)

"""
    build_sobol_reference(root, example::Example, task_id) -> Vector{String}

Step 0 with `sobol`: the Sobol indices of the truth of each set of the `task_id`-th group of
prebuilt test sets (`prebuilt_groups`), on the Sobol sample of their config (`example.sobol`),
which their designs' surrogates share. Threaded over `Threads.nthreads()`; saved for
`true_sobol_indices`, unless already saved with the current settings. Returns their files.
"""
function build_sobol_reference(root::AbstractString, example::Example, task_id::Integer)
    groups = prebuilt_groups(example.test_sets)
    1 <= task_id <= length(groups) || error(
        "Array task $task_id is out of range: $(basename(root)) has $(length(groups)) groups of prebuilt test " *
        "sets that share a truth, one task each. Submit with --array=1-$(length(groups)).")
    names = groups[task_id]
    files = [sobol_reference_file(root, name) for name in names]
    stale = [name for (name, file) in zip(names, files)
             if !(isfile(file) && JLD2.load(file, "fingerprint") == sobol_reference_fingerprint(example, name))]
    isempty(stale) && return files

    # One y-stream per point, as for the test points: the head of purpose 5, jumped 2^128 draws
    # per point, so the result does not depend on the number of threads.
    (; config, truth) = example.test_sets[first(names)]
    function simulate(xs)
        rngs = [rng_purpose(config.master_seed, 5)]
        for _ in 2:length(xs)
            push!(rngs, Random.jump_128(last(rngs)))
        end
        outputs = Vector{NamedTuple}(undef, length(xs))
        Threads.@threads :dynamic for i in eachindex(xs)
            outputs[i] = truth(xs[i]; rng=rngs[i])
        end
        return outputs
    end
    # gsa passes the whole sample in one call, the same for every set of the group: the first
    # set's call simulates it, the others read it back.
    simulated = Dict{Vector,Vector{NamedTuple}}()
    y_of(name) = xs -> [outcome(output[name]) for output in get!(() -> simulate(xs), simulated, xs)]
    sobol = example.sobol(config)
    elapsed = @elapsed indices = [compute_sobol_indices(y_of(name), sobol) for name in stale]
    # The task's cost goes with its first reference only, so that the benchmark counts each task once.
    cost = (seconds=elapsed, threads=Threads.nthreads(), peak_gb=Sys.maxrss() / 2^30)
    for (name, set_indices) in zip(stale, indices)
        file = sobol_reference_file(root, name)
        JLD2.jldsave(joinpath(mkpath(dirname(file)), basename(file)); indices=set_indices,
            fingerprint=sobol_reference_fingerprint(example, name), (name == first(stale) ? (; cost) : (;))...)
    end
    return files
end

## Throws unless `example` has the prebuilt test set `name` and design `config` draws its test
## points (box, `master_seed`, `n_test_points`) for each of its runs.
function check_prebuilt_set(example::Example, name::Symbol, config::StudyConfig)
    haskey(example.test_sets, name) ||
        error("Design $(config.design_tag) uses the test set :$name, which is not in the example's test_sets.")
    set = example.test_sets[name]
    test_points(config) == test_points(set.config) || error(
        "Design $(config.design_tag) does not draw the test points of test set :$name " *
        "(box, master_seed or n_test_points differ).")
    config.n_training_runs <= set.config.n_training_runs || error(
        "Design $(config.design_tag) has $(config.n_training_runs) runs, but test set :$name is " *
        "built for $(set.config.n_training_runs).")
end

"""
    require_prebuilt_test_sets(root, example::Example, designs, runs_of)

Throw unless step 0 has built, with the current settings, the prebuilt test set of every run
`runs_of(config)` of `designs` (`config => truth` pairs). The error gives the step 0
command that builds the missing ones. Steps 1 and 4 call this before they print the
commands of step 2.
"""
function require_prebuilt_test_sets(root::AbstractString, example::Example, designs, runs_of::Function)
    needed = Tuple{Symbol,Int}[]
    for (config, truth) in designs
        truth isa Symbol || continue
        check_prebuilt_set(example, truth, config)
        append!(needed, (truth, run) for run in intersect(runs_of(config), 1:config.n_training_runs))
    end

    missing_sets = [(name, run) for (name, run) in unique(needed) if !prebuilt_is_current(root, example, name, run)]
    isempty(missing_sets) && return nothing
    error("$(length(missing_sets)) prebuilt test sets are missing or were built with other settings than " *
          "the example file's. Build them first (step 0), then rerun this step: $(step_0_command(root, example, missing_sets))")
end

"""
    load_prebuilt_test_set(root, example::Example, name, config; run=1) -> SimulationData

Run `run`'s prebuilt test set `name` of `example`, as design `config` uses it. Steps 1 and 4
have checked that step 0 built it with the current settings and that `config` draws its test
points (`require_prebuilt_test_sets`).
"""
function load_prebuilt_test_set(root::AbstractString, example::Example, name::Symbol, config::StudyConfig; run::Int=1)
    test_data = JLD2.load(prebuilt_test_set_file(root, name, run), "test_data")
    return SimulationData(test_data.X, test_data.Y, test_job(config, config.n_test_points; run))
end

## The reference NRMSE of a prebuilt test set whose truth is a Monte Carlo estimate: the root
## mean Monte Carlo variance of the truth (`outcome_noise_var`) over the truth's standard
## deviation, the NRMSE's scale. The truth's error raises a surrogate's test NRMSE by at most
## about this much, and shrinks the differences between designs.
reference_nrmse(test_data::SimulationData) =
    sqrt(mean(outcome_noise_var.(test_data.Y))) / std(outcome.(test_data.Y))

######################################
## Step 1: the designs and the jobs ##
######################################
"""
    write_design(root, config) -> String

Save one design's config to `configs/config_<tag>.jld2`, and return that file.
"""
function write_design(root::AbstractString, config::StudyConfig)
    config_file = joinpath(mkpath(joinpath(root, "configs")), "config_$(config.design_tag).jld2")
    JLD2.jldsave(config_file; config)
    @info "Wrote $config_file (config id $(config.id))."
    return config_file
end

"""
    write_job_list(root, configs; runs, sbatch=Returns(""), max_running=DEFAULT_MAX_RUNNING) -> Int

Save the jobs of all designs in `configs` as one array to `jobs/all_jobs.jld2` (a job's
position is its step 2 array index), and print the `sbatch` commands of step 2 for the jobs
of `runs`, the first batch, each with its `step2_flags`. Returns the number of jobs. Throws if
two designs share a `design_tag`, since they would write the same config file.
"""
function write_job_list(root::AbstractString, configs::AbstractVector{StudyConfig};
                        runs, sbatch::Function=Returns(""),
                        max_running::Integer=DEFAULT_MAX_RUNNING)
    tags = [config.design_tag for config in configs]
    allunique(tags) || error("Several designs are tagged $(join(unique(filter(t -> count(==(t), tags) > 1, tags)), ", ")).")

    jobs = reduce(vcat, build_job_list.(configs); init=SimulationJob[])
    jobs_dir = mkpath(joinpath(root, "jobs"))
    configs_by_id = Dict(config.id => config for config in configs)
    JLD2.jldsave(joinpath(jobs_dir, "all_jobs.jld2"); jobs, configs=configs_by_id)
    n = length(jobs)

    indices = [i for (i, job) in enumerate(jobs) if job.run in runs]
    @info "$n jobs in $(length(configs)) designs, $(length(indices)) of them in runs $runs. " *
          "Submit them as step 2 from the repo root with:"
    # Plain lines, so they copy without the log's frame.
    foreach(println, batch_commands(indices, "slurm/bash_scripts/2_run_jobs.sh $(basename(root))";
        sbatch_flags=i -> step2_flags(sbatch, jobs[i].dim_size, configs_by_id[jobs[i].config_id]), max_running))
    return n
end

## The Slurm flags of a step 2 job: the example's for its training size `m`, and, unless they set
## the CPUs themselves, a CPU per GP fit, so that none waits for another (`run_job` runs one fit
## per CPU). Such a job fits three GP kernels; known noise adds the homoscedastic check
## (`default_fit_configs`).
function step2_flags(sbatch::Function, m::Integer, config::StudyConfig)
    flags = sbatch(m)
    occursin("--cpus-per-task", flags) && return String(flags)
    return String(lstrip("$flags --cpus-per-task=$(reports_noise(config) ? 4 : 3)"))
end

## Whether a design's training data carry their Monte Carlo noise (`known_noise_var`), read from
## the config alone, as the data do not exist yet in steps 1 and 4.
reports_noise(config::StudyConfig) =
    config.y_kind in (:simulated, :adaptive) && get(config.y_kwargs, :known_noise, true)

"""
    prepare_jobs(root, example::Example; max_running=DEFAULT_MAX_RUNNING) -> Int

Step 1: save every design of `example` and their job list, and print the `sbatch` commands
of the first `r_start` runs, at most `max_running` of them at once. Returns the number of
jobs.
"""
function prepare_jobs(root::AbstractString, example::Example; max_running::Integer=DEFAULT_MAX_RUNNING)
    designs = example.designs()
    first_runs = 1:example.precision.r_start
    require_prebuilt_test_sets(root, example, designs, config -> first_runs)

    configs = first.(designs)
    for config in configs
        design_cells(config, example.precision)   # throws now, not after the first batch
        write_design(root, config)
    end
    return write_job_list(root, configs; sbatch=example.sbatch, runs=first_runs, max_running)
end


#####################
## Step 2: one job ##
#####################
"""
    job_y_function(y_factory, job, config)

The y-function a job's training data is simulated with: `y_factory(job.y_kind; kwargs...)`
with the design's `y_kwargs`, plus `n_reps` when the job has a replication count
(`job.n_emp`, see `build_job_list`).
"""
job_y_function(y_factory::Function, job::SimulationJob, config::StudyConfig) =
    job.n_emp === nothing ? y_factory(job.y_kind; config.y_kwargs...) :
                            y_factory(job.y_kind; n_reps=job.n_emp, config.y_kwargs...)

"""
    run_job(root, array_task_id, example::Example) -> String

Step 2: simulate the training data of job `array_task_id`, fit the surrogates of
`example.fit_configs`, score them on the test set of the job's run (`example_test_set`), and save
the evaluations to `results_large/jobs_<tag>_results/job_<id>.jld2`, which it returns. The fits run
in parallel, one per CPU (`SLURM_CPUS_PER_TASK`, 1 outside Slurm) and the GPs first, so that each GP
has a CPU of its own (`step2_flags`) and XGBoost and the net take the first ones to free up; CPUs
beyond one per GP run each GP's optimizer starts in parallel (`best_start`).
"""
function run_job(root::AbstractString, array_task_id::Integer, example::Example)
    jobs_dir = joinpath(root, "jobs")
    jobs, configs = JLD2.load(joinpath(jobs_dir, "all_jobs.jld2"), "jobs", "configs")
    job = jobs[array_task_id]
    config = configs[job.config_id]
    test_data = example_test_set(root, example, config, job.run)

    training_data = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
    # One fit per GP kernel, so that a family's kernels run side by side. Every kernel starts
    # from copies of its config's seeds, so splitting the family leaves the fits unchanged.
    fits = reduce(vcat, [hasfield(typeof(c), :kernel_functions) ?
        [typeof(c)(; (f => getfield(c, f) for f in fieldnames(typeof(c)))..., kernel_functions=[K]) for K in c.kernel_functions] :
        [c] for c in example.fit_configs(training_data)])
    sobol_config = example.sobol(config)

    # Single-threaded BLAS in every process: BLAS threads speed a fit up less than parallel starts
    # do, and their rounding changes the sparse fits slightly.
    LinearAlgebra.BLAS.set_num_threads(1)
    n_cpus = parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1"))
    if n_cpus > 1
        n_workers = min(n_cpus, count(c -> hasfield(typeof(c), :kernel_functions), fits))
        Distributed.addprocs(n_workers; exeflags=`--threads=$(n_cpus ÷ n_workers)`)
        # Not `@everywhere using`: that is a syntax error inside a function.
        Distributed.remotecall_eval(Main, Distributed.workers(),
            :(using SimulationStrategies; SimulationStrategies.LinearAlgebra.BLAS.set_num_threads(1)))
    end

    evaluations = Distributed.pmap(fits) do fit_config
        fit_and_evaluate(training_data, test_data, fit_config; sobol=sobol_config)
    end
    fit_results = merge(evaluations...)
    # Blind: keep only what the benchmark reads, so that a pilot of a preregistered test case
    # shows no result before the study runs.
    if example.blind
        fit_results = Dict(key => fit isa SurrogateEvaluation ? SurrogateEvaluation(Float64[], NaN, nothing,
            fit.converged, nothing, nothing, fit.fit_seconds, fit.sobol_seconds) : fit for (key, fit) in fit_results)
    end

    outdir = mkpath(joinpath(root, "results_large", "jobs_$(config.design_tag)_results"))
    file = joinpath(outdir, "job_$(job.job_id).jld2")
    JLD2.jldsave(file; training_data_point=training_data, fit_results, config_id=config.id)
    return file
end

## The test set of run `run` of design `config`, from the truth `example.designs()` pairs
## with it: computed from that y-function, or the prebuilt test set of that name step 0 built.
function example_test_set(root::AbstractString, example::Example, config::StudyConfig, run::Integer)
    truths = [truth for (design, truth) in example.designs() if design.id == config.id]
    isempty(truths) && error(
        "$(basename(root)) has no design with the config id $(config.id) of design $(config.design_tag): " *
        "its example file has changed since step 1. Rerun step 1.")
    truth = only(truths)
    truth isa Symbol && return load_prebuilt_test_set(root, example, truth, config; run)
    return build_test_data(config, config.n_test_points, truth; run)
end

"""
    anova_sobol_rows(example, config, job_ids) -> DataFrame

The Sobol rows (`sobol_result_rows`, kernel `:ANOVA`) of a full-factorial ANOVA on the
training data of each `grid_even` job in `job_ids`, rebuilt as `run_job` built it: the
classical alternative to a surrogate, which has no fit for step 2 to store.
"""
function anova_sobol_rows(example::Example, config::StudyConfig, job_ids)
    jobs = filter(job -> job.DOE === :grid_even && job.job_id in job_ids, build_job_list(config))
    rows = map(jobs) do job
        td = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
        sobol_result_rows(training_data_key(td), :ANOVA, anova_sobol_indices(td.X, outcome.(td.Y)))
    end
    return DataFrame(reduce(vcat, rows))
end

"""
    true_sobol_indices(example, config; root=nothing) -> SobolIndices

Sobol indices of the truth `example.designs()` pairs with `config`, on the Sobol sample
`example.sobol(config)` the surrogates' indices use: computed here for a y-function, read from
the example folder `root` for a prebuilt test set, whose reference step 0 builds
(`build_sobol_reference`).
"""
function true_sobol_indices(example::Example, config::StudyConfig; root::Union{AbstractString,Nothing}=nothing)
    truth = only(t for (design, t) in example.designs() if design.id == config.id)
    truth isa Symbol || return compute_sobol_indices(xs -> [outcome(truth(x)) for x in xs], example.sobol(config))
    root === nothing && throw(ArgumentError(
        "The truth of design $(config.design_tag) is the prebuilt test set :$truth, whose Sobol reference " *
        "step 0 saved: pass the example folder, e.g. root=datadir(\"CorrelationExample\")."))
    file = sobol_reference_file(root, truth)
    isfile(file) && JLD2.load(file, "fingerprint") == sobol_reference_fingerprint(example, truth) || error(
        "The Sobol reference of test set :$truth is missing from $root or was built with other settings " *
        "than the example file's. Build it on the cluster, then push results_summary/: sbatch " *
        "--array=1-$(length(prebuilt_groups(example.test_sets))) --cpus-per-task=32 --mem=16G " *
        "slurm/bash_scripts/0_build_test_sets.sh $(basename(root)) sobol")
    return JLD2.load(file, "indices")
end

"""
    default_fit_configs(training_data; gps) -> Vector{FitConfig}

The surrogate families an example fits by default: the GPs in `gps`, then XGBoost and the
neural net, each with the defaults of its config, which are the study's settings. Their caps
only bound the budget, since the job list spans training sets of very different sizes. The
default `gps` are the exact GP and, if the simulator reports its noise, the robustness check of
the primary Matérn-5/2's noise model: a homoscedastic nugget alone. Without known noise the two
are the same fit. An example that fits other GPs passes them as `gps`, e.g. a `FitSparseGPConfig`.
"""
function default_fit_configs(training_data::SimulationData; gps::Vector{<:FitConfig}=
        known_noise_var(training_data.Y) === nothing ? FitConfig[FitGPConfig()] : FitConfig[FitGPConfig(),
            FitGPConfig(noise_model=:homoscedastic, kernel_functions=[KernelFunctions.Matern52Kernel])])
    return FitConfig[gps..., FitXGBoostConfig(), FitNeuralNetConfig()]
end

## Slurm durations ([D-]HH:MM:SS) in hours, and memory sizes (e.g. 512K, 16G) in GB: 0 for an
## empty one, as of a task too short for Slurm to sample its memory.
function slurm_hours(s)
    days, clock = occursin('-', s) ? split(s, '-') : ("0", s)
    seconds = foldl((total, part) -> 60total + parse(Float64, part), split(clock, ':'); init=0.0)
    return parse(Int, days) * 24 + seconds / 3600
end
function slurm_gb(s)
    m = match(r"^([\d.]+)([KMGT]?)", s)
    m === nothing && return 0.0
    return parse(Float64, m[1]) * Dict("" => 1024.0^-3, "K" => 1024.0^-2, "M" => 1 / 1024, "G" => 1.0, "T" => 1024.0)[m[2]]
end

"""
    summarize_benchmark(root, sacct) -> String

What the jobs under `root/results_large/` cost, pooled over DOEs, without reading a test error.
Writes to `root/results_summary/`, per design and size (`n_per_dim`), `benchmark_tasks.csv` (from
`sacct`, the lines of Slurm's accounting that 5_benchmark.sh passes) and, also per surrogate,
`benchmark.csv`, whose path it returns. For an example with prebuilt test sets, also
`benchmark_step0.csv`: the wall seconds, threads and peak memory of each saved step 0 task.
"""
function summarize_benchmark(root::AbstractString, sacct)
    jobs, configs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs", "configs")
    summary_dir = mkpath(joinpath(root, "results_summary"))
    # The tables name no task either: the order of the job list would give its DOE away.
    condition(job) = (design_tag=configs[job.config_id].design_tag, n_per_dim=job.dim_size)

    tasks = [(; condition(job)..., completed=false, hours=0.0, gb=0.0) for job in jobs]
    for line in eachline(sacct)
        id, state, elapsed, max_rss = split(line, '|')
        task = match(r"^\d+_(\d+)(\.batch)?$", id)
        task === nothing && continue   # a task that never started, or another step than .batch
        i = parse(Int, task[1])
        # The line of the .batch step carries MaxRSS.
        tasks[i] = task[2] === nothing ? (; tasks[i]..., completed=(state == "COMPLETED"), hours=slurm_hours(elapsed)) :
                                         (; tasks[i]..., gb=slurm_gb(max_rss))
    end
    CSV.write(joinpath(summary_dir, "benchmark_tasks.csv"),
        combine(groupby(DataFrame(tasks), [:design_tag, :n_per_dim]; sort=true), nrow => :tasks,
            :completed => count => :completed, :hours => maximum => :max_hours, :gb => maximum => :max_gb))

    fits = NamedTuple[]
    for dir in readdir(joinpath(root, "results_large"); join=true), file in readdir(dir; join=true)
        result = JLD2.load(file)
        for (key, fit) in result["fit_results"]
            timed = fit isa SurrogateEvaluation
            push!(fits, (; condition(result["training_data_point"].job)..., surrogate=surrogate_name(key),
                converged=timed && fit.converged, fit_seconds=timed ? fit.fit_seconds : missing,
                sobol_seconds=timed ? something(fit.sobol_seconds, missing) : missing))
        end
    end
    test_data_dir = joinpath(root, "test_data")
    step_0_files = [(isdir(test_data_dir) ? readdir(test_data_dir; join=true) : String[]);
                    filter(contains(r"^sobol_reference_.+\.jld2$") ∘ basename, readdir(summary_dir; join=true))]
    step_0 = NamedTuple[]
    for file in step_0_files
        cost = get(JLD2.load(file), "cost", nothing)   # only in the first file a step 0 task saved
        cost === nothing || push!(step_0,
            (; step=startswith(basename(file), "sobol") ? "Sobol reference" : "test set", file=basename(file), cost...))
    end
    isempty(step_0) || CSV.write(joinpath(summary_dir, "benchmark_step0.csv"), DataFrame(step_0))

    longest(seconds) = all(ismissing, seconds) ? missing : maximum(skipmissing(seconds))
    file = joinpath(summary_dir, "benchmark.csv")
    CSV.write(file, combine(groupby(DataFrame(fits), [:design_tag, :n_per_dim, :surrogate]; sort=true), nrow => :fits,
        :converged => (c -> count(!, c)) => :not_converged, :fit_seconds => longest => :max_fit_seconds,
        :sobol_seconds => longest => :max_sobol_seconds))
    return file
end

############################
## Step 3: summary tables ##
############################
"""
    summarize_results(root) -> String

Step 3: reduce the job files under `root/results_large/` to the linked tables `designs` (one
row per design, every config field as text), `jobs`, `fits`, `sobol`, `local_comparison` and
`binned_errors` (see `tabulate_evaluations`), plus `test_sets`, the `reference_nrmse` of each prebuilt test
set and run with results, written as CSV to `root/results_summary/`, which it returns.
Throws when a job file comes from a config that is no longer the design's current one.
"""
function summarize_results(root::AbstractString)
    results_large_dir = joinpath(root, "results_large")
    result_dirs = filter(
        d -> isdir(d) && occursin(r"^jobs_.*_results$", basename(d)),
        readdir(results_large_dir; join=true),
    )
    isempty(result_dirs) && error("No jobs_*_results directories found in $results_large_dir")

    # One design at a time: the pointwise errors of a design's fits are only held in memory
    # while its local comparison is computed.
    design_rows = NamedTuple[]
    jobs, fits, sobol, local_comparison, binned = DataFrame[], DataFrame[], DataFrame[], DataFrame[], DataFrame[]
    for dir in result_dirs
        design_tag = replace(basename(dir), r"^jobs_" => "", r"_results$" => "")
        config = load_config(root, design_tag)
        fields = (f => fingerprint_value(getfield(config, f)) for f in fieldnames(StudyConfig) if !(f in (:id, :design_tag)))
        push!(design_rows, (; config_id=config.id, design_tag, fields...))
        summary = tabulate_evaluations([dir]; config)
        if summary === nothing
            @warn "No job results found, skipping" design_tag dir
            continue
        end
        push!(jobs, summary.jobs_df)
        push!(fits, summary.fit_results_df)
        summary.sobol_df === nothing || push!(sobol, summary.sobol_df)
        nrow(summary.local_df) == 0 || push!(local_comparison, summary.local_df)
        summary.binned_df === nothing || push!(binned, summary.binned_df)
    end
    designs = DataFrame(design_rows)
    stack_tables(dfs) = isempty(dfs) ? nothing : reduce(vcat, dfs; cols=:union)
    jobs = stack_tables(jobs)

    if jobs !== nothing
        outdated = setdiff(unique(jobs.config_id), designs.config_id)
        isempty(outdated) || error(
            "Job files in $results_large_dir were produced by configs that are no longer in " *
            "$(joinpath(root, "configs")): $(join(outdated, ", ")). Rerun their jobs, or move them out of results_large/.")
    end

    # The prebuilt test sets (step 0) of the runs with results, picked by the run in their file
    # names (`prebuilt_test_set_file`), so that the sets of other runs are never loaded.
    test_data_dir = joinpath(root, "test_data")
    result_runs = jobs === nothing ? Set{Int}() : Set(jobs.run)
    test_sets = NamedTuple[]
    for file in (isdir(test_data_dir) ? readdir(test_data_dir; join=true) : String[])
        m = match(r"^test_data_(.+)_run_(\d+)\.jld2$", basename(file))
        run = parse(Int, m[2])
        run in result_runs || continue
        push!(test_sets, (test_set=String(m[1]), run, reference_nrmse=reference_nrmse(JLD2.load(file, "test_data"))))
    end

    return write_result_tables(joinpath(root, "results_summary");
        designs, jobs, fits=stack_tables(fits), sobol=stack_tables(sobol),
        local_comparison=stack_tables(local_comparison),
        test_sets=isempty(test_sets) ? nothing : DataFrame(test_sets),
        binned_errors=stack_tables(binned))
end

## The keys each table of summarize_results is sorted by before it is written, so that
## rerunning step 3 on the same job files writes the same files.
const RESULT_TABLE_KEYS = (
    designs=[:config_id],
    jobs=[:config_id, :job_id],
    fits=[:config_id, :job_id, :kernel, :metric],
    sobol=[:config_id, :job_id, :kernel, :index, :factor, :factor2],
    local_comparison=[:config_id, :job_id, :kernel],
    test_sets=[:test_set, :run],
    binned_errors=[:config_id, :kernel, :DOE, :n_per_dim, :factor, :factor2, :x, :y],
)

"""
    write_result_tables(summary_dir; designs, jobs, fits, sobol=nothing, local_comparison=nothing,
                        test_sets=nothing, binned_errors=nothing) -> String

Write the tables of `summarize_results` to `<summary_dir>/<table>.csv`, each sorted by its
key, and return `summary_dir`. A table that is `nothing` has its file removed, so a
summary never mixes in a table left from an earlier run. `load_results` reads them back.
"""
function write_result_tables(summary_dir::AbstractString; designs, jobs, fits, sobol=nothing, local_comparison=nothing,
                             test_sets=nothing, binned_errors=nothing)
    mkpath(summary_dir)
    tables = (; designs, jobs, fits, sobol, local_comparison, test_sets, binned_errors)
    for (name, df) in pairs(tables)
        file = joinpath(summary_dir, "$name.csv")
        if df === nothing
            rm(file; force=true)
        else
            CSV.write(file, sort(df, intersect(RESULT_TABLE_KEYS[name], propertynames(df))))
        end
    end
    return summary_dir
end

############################
## Step 4: the next batch ##
############################
"""
    next_batch(root, example::Example; max_running=DEFAULT_MAX_RUNNING) -> DataFrame

Step 4, after each step 3: check every cell (`precision_status`), save the status and the
settings to `results_summary/precision.csv`, and print the `sbatch` commands of the next
batch, at most `max_running` running at once (none once every cell is done or at R_max).
Returns the status table. Run it after the last step 3 too, so the file shows the final runs.
"""
function next_batch(root::AbstractString, example::Example; max_running::Integer=DEFAULT_MAX_RUNNING)
    jobs, configs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs", "configs")
    results = load_results(joinpath(root, "results_summary"))
    status = precision_status(results, configs; precision=example.precision)
    done = Set(zip(results.jobs.config_id, results.jobs.job_id))
    indices = batch_indices(jobs, status, done)

    table = select(status, Not([:next_runs, :next_jobs]))
    for setting in (:r_start, :batch, :sesoi, :level, :surrogate, :max_nonconverged)
        table[!, setting] .= getfield(example.precision, setting)
    end
    CSV.write(joinpath(root, "results_summary", "precision.csv"), table)

    show(stderr, select(status, :design_tag, :comparison, :DOE, :n_per_dim, :R, :nonconverged, :evaluable,
            :half_width, :status);
        allrows=true, allcols=true, summary=false, eltypes=false)
    println(stderr)
    n_done, n_at_max, n_more = (count(==(s), status.status) for s in (:done, :at_max, :more))

    # Every run of the batch needs its prebuilt test set, if its design uses one (step 0).
    batch_runs(config) = unique(jobs[i].run for i in indices if jobs[i].config_id == config.id)
    require_prebuilt_test_sets(root, example, example.designs(), batch_runs)

    if !isempty(indices)
        @info "Next batch: $(length(indices)) jobs. Submit them as step 2 from the repo root with:" n_done n_at_max n_more
        foreach(println, batch_commands(indices, "slurm/bash_scripts/2_run_jobs.sh $(basename(root))";
            sbatch_flags=i -> step2_flags(example.sbatch, jobs[i].dim_size, configs[jobs[i].config_id]), max_running))
    elseif n_more > 0
        @warn "$n_more cells need more runs, but every job they need has a result: some lack a fit of the " *
              "surrogate \"$(example.precision.surrogate)\". Check those jobs' files." n_done n_at_max
    else
        @info "No further batch: every cell is done or at R_max." n_done n_at_max
    end
    return status
end
