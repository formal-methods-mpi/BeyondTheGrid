# Beyond the Grid

Code for the Registered Report "Beyond the Grid: Simulation Studies as Response Surface
Problems". For four example simulations (the power of a t-test, the power of an ANCOVA, the
MSE of three correlation estimators, and Sobol's G* function), it compares experimental
designs (grid, random, Latin hypercube, also under a fixed simulation budget) by how well
surrogate models (exact and sparse GPs, XGBoost, a neural net) fitted on them recover the
true surface. The manuscript and the supplement with the preregistration are on the
[project website](https://formal-methods-mpi.github.io/SimulationStrategies/).

 `pipeline_walkthrough.jl` can be used in a Julia session to step through the code. 
 It runs one small design through every step and leaves each intermediate object in a global. 
 The test suite runs it, so it keeps up with the code.


## Setup and tests

Use **Julia 1.13.4**, the version recorded in the manifests and used by CI and the
Apptainer images. 

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=test -t 4 test/runtests.jl   # ~10 min; CI runs it on every push to main
```

## Running the project on HPC

Every example runs the same numbered steps. Each step is one script in
`slurm/bash_scripts/` that takes the example as its argument, where `<Example>` is
`PowerTExample`, `PowerANCOVAExample`, `CorrelationExample` or `SobolExample`:

| Step | Script | Run with | What it does |
|---|---|---|---|
| 0 | `0_build_test_sets.sh <Example>` | `sbatch --array` | Only for examples with prebuilt test sets (CorrelationExample): builds them |
| 1 | `1_prepare_jobs.sh <Example>` | `bash`, on the login node | Writes the configs and the job list |
| 2 | `2_run_jobs.sh <Example>` | `sbatch --array` | Fits the surrogates, one job per array task |
| 3 | `3_summarize_jobs.sh <Example>` | `sbatch` | Reduces the job files to summary tables |
| 4 | `4_next_batch.sh <Example>` | `bash`, on the login node | Checks the precision, writes `precision.csv`, prints the next batch |


### Cluster setup

Run all cluster commands from the repository root. The scripts use that directory
as `REPO` and `apptainer/image.sif` as `SIF` by default. 

Before submitting jobs, change `#SBATCH --partition=short` in the scripts under
`slurm/bash_scripts/` to a partition available on your cluster. Check its CPU,
memory and time limits against the requested resources; the example files under
`slurm/julia_scripts/examples/` also set memory and time requests for step 2.

### Before the first run: the images

Build both images from the repo root. 
Either on linux, or, if on Windows, use wsl: `wsl.exe -d Ubuntu`. 
Then: 

```bash
apptainer build apptainer/base.sif  apptainer/base.def
apptainer build apptainer/image.sif apptainer/image.def
```

- **`base.sif`** holds only the Julia dependencies. Rebuild it when
  `Project.toml`/`Manifest.toml` change.
- **`image.sif`** holds the repo code (`src/`, `slurm/julia_scripts/`) and a sysimage.
  Rebuild it after any change to either: step 2 runs the image's copy of the scripts, and
  every step uses the image's `src/`.

Building the image needs about 26 GB of RAM.

Then copy `image.sif` to the cluster. `.sif` files are gitignored, so `git pull` does not
bring them.

Instead of building and copying it, you can let GitHub build `image.sif`: push to `main`
with `rebuild apptainer` in a commit message, or Actions → Build image → Run workflow. The
run pushes it to ghcr.io, tagged with the commit, and its summary shows the image's SHA-256
and the command that fetches it on the cluster:

```bash
apptainer pull apptainer/image.sif oras://ghcr.io/formal-methods-mpi/beyondthegrid:<commit>
```

### Step 0 (examples with prebuilt test sets): build the test sets

Most examples compute each run's test set inside step 2, from the truth in the example
file. An example whose truth is itself an expensive simulation lists its test sets under
`test_sets` instead:

```bash
sbatch --array=1-250 slurm/bash_scripts/0_build_test_sets.sh CorrelationExample
```
For a small number of testsets, multiple cpus speed up the build.  

Its true Sobol indices need that truth too, but evaluated at the surrogates' Sobol sample,
not at the test points:

```bash
sbatch --array=1-5 --cpus-per-task=32 --mem=16G slurm/bash_scripts/0_build_test_sets.sh CorrelationExample sobol
```

### The usual workflow

Runs are added in batches until every cell is precise enough (`src/precision.jl`):
first `r_start` runs per cell (50), then `batch` more (25) for the cells that need them, up
to R_max, the design's `n_training_runs`. 

```bash
# 1. First batch: step 1, then step 2, then step 3 queued after step 2
bash slurm/bash_scripts/submit.sh <Example> --max-running 300

# 2. Once squeue is empty: check the precision (writes precision.csv, submits nothing)
bash slurm/bash_scripts/4_next_batch.sh <Example>

# 3. If cells still need runs: step 4, then step 2, then step 3
bash slurm/bash_scripts/submit.sh <Example> --next-batch --max-running 300
```

Repeat 2 and 3 until step 4 reports that no further batch is needed. If a step-2 task
fails, step 3 does not start: rerun the failed tasks, then submit step 3 yourself
(`sbatch slurm/bash_scripts/3_summarize_jobs.sh <Example>`).


### Pilot and benchmark

A pilot tests and times the pipeline before the study runs, without touching the study's
data. `slurm/julia_scripts/examples/<Name>Pilot.jl` is the pilot of `<Name>Example.jl`
(`pilot`): every design once, with fixed seeds of its own (`PILOT_SEED`), so it keeps them
when the study's seeds are drawn, its config ids differ, and it
writes to its own folder `data/<Name>Pilot/`. It is blind: its job files keep only fit times and
convergence, no test error or Sobol estimate. It runs through the same steps as any example
(step 0 first, if it has prebuilt test sets, its `sobol` part too), with the benchmark in place
of step 3. The benchmark also reports what step 0 cost:

```bash
bash slurm/bash_scripts/submit.sh PowerTPilot --benchmark
```

### Exact GP check of the Sobol example

`SobolExactExample` refits the two graded designs of `SobolExample` with the exact Matérn-5/2 GP,
up to 4 levels per factor, as a robustness check of the sparse GP. It runs through the same steps
as any example and writes to `data/SobolExactExample/`:

```bash
bash slurm/bash_scripts/submit.sh SobolExactExample
```

A job has the training data and test points of `SobolExample`'s job of the same `design_tag` and
`job_id`, so match the two result folders by these, not by `config_id`. At 4 levels per factor, a
job runs one fit on 8 BLAS threads and needs a partition that allows 2 days.


## Running locally

To try the study without a cluster, `slurm/julia_scripts/run_local.jl` runs steps 0 to 3 of one example on a single computer,
for a slice of its real job list: the jobs of runs 1 to `<runs>` with at most `<max m>`
levels per factor. Configs, job ids and random streams are the cluster's, so each job it runs
is the cluster's job of the same id. It writes to `data/local/<Example>/` (gitignored), laid
out like `data/<Example>/`; `load_results(datadir("local", "<Example>", "results_summary"))`
reads its tables back.

```bash
julia --project=. -p 3 slurm/julia_scripts/run_local.jl PowerANCOVAExample 3 2
```

`-p 3` starts three worker processes; the script adds none. Omit `-p` to run in one
process. For the Correlation example's test-set generation, set Julia's threads at
startup with `-t <n>`.

To step through it in a session instead, set `example_name`, `max_m` and `runs` at the top
of the script. Run `using Distributed; addprocs(n)` in the project session before
including the script to use workers interactively.
