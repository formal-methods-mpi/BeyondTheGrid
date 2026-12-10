#!/bin/bash
# Benchmark: what one example's jobs cost, pooled over DOEs, in results_summary/ (benchmark.csv:
# fit and Sobol time per surrogate and convergence; benchmark_tasks.csv: wall time and peak
# memory; benchmark_step0.csv: the same for each step 0 task, if the example has prebuilt test sets).
# Usage, from the repo root, once step 2 has finished:
#   sbatch slurm/bash_scripts/5_benchmark.sh <Example> <step 2 job ids, comma-separated>
# See README.md, "Pilot and benchmark".
#
#SBATCH --job-name=benchmark
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --output=./slurm/output/benchmark_%j.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
JOB_IDS="$2"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ] || [ -z "${JOB_IDS}" ]; then
  echo "Usage: sbatch slurm/bash_scripts/5_benchmark.sh <Example> <job ids>, <Example> one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

# REPO and SIF. paths.sh is found through the working directory, so run this from the
# repo root: sbatch runs a copy of the script from its spool directory.
source ./slurm/bash_scripts/paths.sh || exit 1

mkdir -p "${REPO}/slurm/output"

# Slurm's accounting of the step 2 tasks is piped in, not saved: a task's index gives its DOE away.
set -o pipefail
sacct -j "${JOB_IDS}" --noheader --parsable2 --format=JobID,State,Elapsed,MaxRSS | apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/benchmark_jobs.jl "${EXAMPLE}"
