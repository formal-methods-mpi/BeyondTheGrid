## Step 0, for an example with prebuilt test sets (`test_sets` in its example file): builds
## the group of test sets that share a truth (and run) the array task's id names, or with
## `sobol` the Sobol references of the task id's group, threaded over the task's CPUs.
## Invoked by slurm/bash_scripts/0_build_test_sets.sh.

using SimulationStrategies

length(ARGS) == 2 || (length(ARGS) == 3 && ARGS[3] == "sobol") ||
    error("Usage: julia build_test_sets.jl <Example> <array_task_id> [sobol]")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
build = length(ARGS) == 3 ? build_sobol_reference : build_prebuilt_test_set
build(datadir(example_name), example, parse(Int, ARGS[2]))
