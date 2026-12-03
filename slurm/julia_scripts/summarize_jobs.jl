## Step 3: reduces every per-job result directory of one example to the linked summary
## tables in data/<Example>/results_summary/. Invoked by slurm/bash_scripts/3_summarize_jobs.sh.

using SimulationStrategies

length(ARGS) == 1 || error("Usage: julia summarize_jobs.jl <Example>")
summarize_results(datadir(ARGS[1]))
