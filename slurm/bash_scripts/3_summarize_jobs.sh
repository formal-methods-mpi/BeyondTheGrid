#!/bin/bash
# Step 3: reduce one example's job files to the tables in results_summary/.
# Usage, from the repo root, once step 2 has finished: sbatch slurm/bash_scripts/3_summarize_jobs.sh <Example>
# See README.md, "Running the project on HPC".
#
#SBATCH --job-name=summarize_jobs
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --output=./slurm/output/summarize_%j.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: sbatch slurm/bash_scripts/3_summarize_jobs.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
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
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/summarize_jobs.jl "${EXAMPLE}"
