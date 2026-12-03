## Usage: set the three values below and step through in a session of the repo's project, or
## from the repo root: julia --project=. [-p <n>] slurm/julia_scripts/run_local.jl <Example> <max m> <runs>
## Steps 0 to 3 without a cluster, on the jobs of runs 1 to <runs> with at most <max m> levels
## per factor. See README.md, "Running locally".

using Distributed

example_name = "PowerTExample"
max_m = 3 ## levels per factor
runs = 2 ## replications per design cell
# Arguments from the command line replace the values above.
isempty(ARGS) || ((example_name, max_m, runs) = (ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])))

@everywhere using Distributed, SimulationStrategies
using SimulationStrategies: JLD2, prebuilt_tasks
using Logging

example_file = joinpath(pkgdir(SimulationStrategies), "slurm", "julia_scripts", "examples", "$example_name.jl")
# Not data/<Example>/, whose summary tables are the cluster's.
root = datadir("local", example_name)


## Prepare nodes for multithreading
@everywhere begin
    const example = load_example($example_file)
    myid() == 1 || Distributed.default_worker_pool!(WorkerPool([myid()]))
    run_local_job(i) = run_job($root, i, example)
end ## returns the number of jobs saved to jobs/all_jobs.jld2

# Step 1: every design and the whole job list, so that the job ids are the cluster's.
# They get saved in their own local directory, so the cluster configs are not overwritten. 
# Note that the whole joblist is saved to preserve the job position on the cluster. It's cheap, and the above settings can then be used for filtering. 
configs = first.(example.designs())
foreach(config -> write_design(root, config), configs)
redirect_stdout(devnull) do   # silences the sbatch commands it prints
    with_logger(() -> write_job_list(root, configs; runs=1:runs), NullLogger())
end

jobs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs")
## Now we filter the jobs fitting our above settings: 
indices = findall(job -> job.run <= runs && job.dim_size <= max_m, jobs)
# Checked before step 0, which can take hours.
isempty(indices) && error("No job of $example_name is in runs 1 to $runs with at most $max_m levels per factor; " *
                          "its smallest training sets have $(minimum(job -> job.dim_size, jobs)) levels per factor.")

# Step 0, only for an example with prebuilt test sets: those of the runs, threaded over `-t`.
# This only concerns the CorrelationExample right now. 
for task_id in findall(task -> last(task) <= runs, prebuilt_tasks(example))
    build_prebuilt_test_set(root, example, task_id)
end

@info "Step 2: $(length(indices)) of the $(length(jobs)) jobs, on $(nworkers()) processes."

## Results get written into local/ExampleName/results_large. Check there to see if the jobs are running. 
pmap(run_local_job, indices)

## Reads from results_large in local, summarizes the results into results_summary in local: 
summarize_results(root)


