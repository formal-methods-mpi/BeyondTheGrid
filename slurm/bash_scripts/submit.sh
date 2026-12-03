#!/bin/bash
# Steps 1-3 of one example in one go (step 4 instead of 1 with --next-batch), on the login node:
# step 1 or 4 runs here, its step 2 arrays are submitted, and step 3 is queued after them.
# Usage, from the repo root: bash slurm/bash_scripts/submit.sh <Example> [--next-batch] [--benchmark] [--max-running <n>]
# With --benchmark, the benchmark is queued in place of step 3, so that no result is summarized (a pilot).
# See README.md, "The usual workflow" and "Pilot and benchmark".

set -euo pipefail ## Handles failures

usage() {
  echo "Usage: bash slurm/bash_scripts/submit.sh <Example> [--next-batch] [--benchmark] [--max-running <n>], <Example> one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
}

EXAMPLE="${1:-}"
[ -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ] || usage
shift

# Set options, in any order.
MODE="" ## is this a first run, or a next batch run? 
MAX_RUNNING=""
BENCHMARK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --next-batch) MODE="--next-batch"; shift ;;
    --benchmark) BENCHMARK=1; shift ;;
    --max-running)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || usage
      MAX_RUNNING="$2"; shift 2 ;;  ## Array jobs running at the same time
    *) usage ;;
  esac
done

# Step 1, or step 4 for a further batch. Its log goes to the terminal; the sbatch commands
# it prints for step 2 are kept.
if [ "${MODE}" = "--next-batch" ]; then
  step=4
  step_output=$(bash slurm/bash_scripts/4_next_batch.sh "${EXAMPLE}" ${MAX_RUNNING:+"${MAX_RUNNING}"})
else
  step=1
  step_output=$(bash slurm/bash_scripts/1_prepare_jobs.sh "${EXAMPLE}" ${MAX_RUNNING:+"${MAX_RUNNING}"})
fi
mapfile -t step2_commands < <(grep '^sbatch ' <<< "${step_output}" || true) ## Collect bash commands from julia scripts. The get submitted down below. 
if [ ${#step2_commands[@]} -eq 0 ]; then
  if [ "${step}" -eq 4 ]; then
    echo "Step 4 printed no sbatch command: no further batch to submit."
    exit 0
  fi
  echo "Step 1 printed no sbatch command for step 2." >&2
  exit 1
fi

# Step 2: every array chunk, keeping its job id.
echo "[$(date +%H:%M:%S)] Step 2: submitting ${#step2_commands[@]} job array(s) for ${EXAMPLE}"
job_ids=()
for command in "${step2_commands[@]}"; do
  id=$(eval "${command/sbatch /sbatch --parsable }")
  job_ids+=("${id%%;*}")
  echo "Submitted step 2 as job ${id%%;*}: ${command}"
done

# A benchmark in place of step 3: once every step-2 task has ended, failed or not, since a
# task that ran out of memory or time is what the benchmark is there to find.
if [ -n "${BENCHMARK}" ]; then
  dependency="afterany:$(IFS=:; echo "${job_ids[*]}")"
  id=$(sbatch --parsable --dependency="${dependency}" slurm/bash_scripts/5_benchmark.sh "${EXAMPLE}" "$(IFS=,; echo "${job_ids[*]}")")
  echo "Submitted the benchmark as job ${id%%;*}, to start after ${dependency}."
  echo "Its tables: data/${EXAMPLE}/results_summary/benchmark.csv and benchmark_slurm.csv"
  exit 0
fi

# Step 3, once every step-2 task has succeeded (submits summary jobs):
echo "[$(date +%H:%M:%S)] Step 3: queueing the summary of ${EXAMPLE}"
dependency="afterok:$(IFS=:; echo "${job_ids[*]}")"
id=$(sbatch --parsable --dependency="${dependency}" slurm/bash_scripts/3_summarize_jobs.sh "${EXAMPLE}")
echo "Submitted step 3 as job ${id%%;*}, to start after ${dependency}."
echo "[$(date +%H:%M:%S)] Done. Follow the jobs with: squeue -u \$USER"

# What to run once step 3 has finished.
cat <<NEXT

Once all jobs have finished (squeue -u \$USER is empty):
  1. Check the precision (prints a table, submits nothing):
       bash slurm/bash_scripts/4_next_batch.sh ${EXAMPLE}
  2. If cells still need runs, submit the next batch:
       bash slurm/bash_scripts/submit.sh ${EXAMPLE} --next-batch${MAX_RUNNING:+ --max-running ${MAX_RUNNING}}
NEXT
