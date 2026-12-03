## Benchmark: what the jobs of one example cost (fit and Sobol time per surrogate, convergence), from
## its job files, and what its step 0 cost. Reads no test error. Invoked by slurm/bash_scripts/5_benchmark.sh.

using SimulationStrategies

length(ARGS) == 1 || error("Usage: julia benchmark_jobs.jl <Example>")
summarize_benchmark(datadir(ARGS[1]))
