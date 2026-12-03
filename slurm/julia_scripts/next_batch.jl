## Step 4: once step 3 has summarized a batch, judges every cell of one example by the
## precision criterion and prints the sbatch commands of the next batch (see
## src/precision.jl). Invoked by slurm/bash_scripts/4_next_batch.sh.

using SimulationStrategies

length(ARGS) in (1, 2) || error("Usage: julia next_batch.jl <Example> [max_running]")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
# The optional second argument caps the step 2 jobs running at once.
kwargs = length(ARGS) == 2 ? (; max_running=parse(Int, ARGS[2])) : (;)
next_batch(datadir(example_name), example; kwargs...)
