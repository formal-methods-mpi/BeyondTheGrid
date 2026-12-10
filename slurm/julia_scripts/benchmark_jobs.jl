## Benchmark: what the jobs of one example cost, pooled over DOEs, from its job files and, on stdin,
## Slurm's accounting, and what its step 0 cost. Reads no test error. Invoked by slurm/bash_scripts/5_benchmark.sh.

using SimulationStrategies

length(ARGS) == 1 || error("Usage: sacct ... | julia benchmark_jobs.jl <Example>")
summarize_benchmark(datadir(ARGS[1]), stdin)
