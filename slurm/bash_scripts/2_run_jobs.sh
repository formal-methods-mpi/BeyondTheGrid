#!/bin/bash
# Step 2: run one example's jobs, one array task per job.
# Usage, from the repo root: the sbatch commands step 1 or step 4 prints, e.g.
#   sbatch --mem=<mem> --time=<time> --array=<ranges>%<n> slurm/bash_scripts/2_run_jobs.sh <Example>
# See README.md, "Running the project on HPC"; array limits and JOB_OFFSET: batch_commands
# in src/precision.jl.

#SBATCH --ntasks=1
# One fit per CPU, out of one per GP kernel, XGBoost and the net (run_job in src/pipeline.jl).
# The commands of steps 1 and 4 ask for 4 where known noise adds a fourth GP (step2_flags there).
#SBATCH --cpus-per-task=3
# The largest limits any example needs; pass the example's own on submission.
#SBATCH --mem=32G
#SBATCH --partition=short
#SBATCH --time=23:30:00
#SBATCH --output=./slurm/output/array_%A_%a.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: sbatch --mem=<mem> --time=<time> --array=1-<count> slurm/bash_scripts/2_run_jobs.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

# REPO and SIF. paths.sh is found through the working directory, so run this from the
# repo root: sbatch runs a copy of the script from its spool directory.
source ./slurm/bash_scripts/paths.sh || exit 1

# No bind of slurm/: this runs the image's baked-in run_single_job.jl, example files and
# src/, so rebuild image.sif (apptainer/image.def) after editing any of them.
apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/run_single_job.jl "${EXAMPLE}" "$(( SLURM_ARRAY_TASK_ID + ${JOB_OFFSET:-0} ))"
rc=$?

## Delete output if empty
OUTFILE="./slurm/output/array_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.out"
if [ "$rc" -eq 0 ] && [ -f "$OUTFILE" ] && [ ! -s "$OUTFILE" ]; then
  rm -f "$OUTFILE"
fi

# Hand Slurm the real exit code back, so sacct and --mail-type=FAIL still see failures.
exit "$rc"
