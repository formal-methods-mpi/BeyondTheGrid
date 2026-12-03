#!/bin/bash
# Step 4: check the precision of one example's cells and print the next batch, on the login node.
# Usage, from the repo root, after step 3: bash slurm/bash_scripts/4_next_batch.sh <Example> [max_running]
# The status goes to stderr and the sbatch commands to stdout, which submit.sh reads.
# See README.md, "Running the project on HPC".

EXAMPLE="$1"
MAX_RUNNING="${2:-}"   # optional: step 2 jobs running at once
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: bash slurm/bash_scripts/4_next_batch.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

source ./slurm/bash_scripts/paths.sh || exit 1

# To stderr, so it shows in the terminal even when submit.sh captures stdout.
echo "[$(date +%H:%M:%S)] Step 4: checking the precision of ${EXAMPLE} and choosing the next batch" >&2

apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/next_batch.jl "${EXAMPLE}" ${MAX_RUNNING:+"${MAX_RUNNING}"}
