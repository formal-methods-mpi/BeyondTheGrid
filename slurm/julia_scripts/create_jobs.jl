## Step 1: builds every design's job list of one example. Run via
## slurm/bash_scripts/1_prepare_jobs.sh <Example>, or locally with
## `julia --project=. slurm/julia_scripts/create_jobs.jl <Example>`.

using SimulationStrategies

length(ARGS) in (1, 2) || error("Usage: julia create_jobs.jl <Example> [max_running]")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
# The optional second argument caps the step 2 jobs running at once.
kwargs = length(ARGS) == 2 ? (; max_running=parse(Int, ARGS[2])) : (;)
prepare_jobs(datadir(example_name), example; kwargs...)
