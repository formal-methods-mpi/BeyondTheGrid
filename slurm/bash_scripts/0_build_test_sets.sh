#!/bin/bash
# Step 0: build one example's prebuilt test sets, one array task per run and group of sets that
# share a truth, or with `sobol` their Sobol references, one task per group (not per run).
# Usage, from the repo root: sbatch --array=<tasks> slurm/bash_scripts/0_build_test_sets.sh <Example> [sobol]
# (step 1 or 4 prints <tasks>). See README.md, "Step 0".
#
#SBATCH --job-name=test_sets
#SBATCH --ntasks=1
# One CPU per task: the tasks already run side by side, and small tasks find a free slot sooner.
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=short
#SBATCH --time=23:30:00
#SBATCH --output=./slurm/output/test_sets_%A_%a.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: sbatch --array=<tasks> slurm/bash_scripts/0_build_test_sets.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "Submit as an array, one task per group of test sets and run: sbatch --array=<tasks> slurm/bash_scripts/0_build_test_sets.sh ${EXAMPLE} (step 1 prints the command)" >&2
  exit 1
fi

# REPO and SIF. paths.sh is found through the working directory, so run this from the
# repo root: sbatch runs a copy of the script from its spool directory.
source ./slurm/bash_scripts/paths.sh || exit 1

mkdir -p "${REPO}/slurm/output"

apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads "${SLURM_CPUS_PER_TASK:-1}" \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/build_test_sets.jl "${EXAMPLE}" "${SLURM_ARRAY_TASK_ID}" "${@:2}"
rc=$?

## Delete output if empty
OUTFILE="./slurm/output/test_sets_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
if [ "$rc" -eq 0 ] && [ -f "$OUTFILE" ] && [ ! -s "$OUTFILE" ]; then
  rm -f "$OUTFILE"
fi

# Hand Slurm the real exit code back, so sacct and --mail-type=FAIL still see failures.
exit "$rc"
