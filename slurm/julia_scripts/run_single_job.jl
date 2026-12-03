## Step 2: runs exactly one job from the combined job list create_jobs.jl wrote. Invoked by
## slurm/bash_scripts/2_run_jobs.sh.

using SimulationStrategies

length(ARGS) == 2 || error("Usage: julia run_single_job.jl <Example> <array_task_id>")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
run_job(datadir(example_name), parse(Int, ARGS[2]), example)
