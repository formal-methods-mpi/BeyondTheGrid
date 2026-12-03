## One small PowerT design through every step of the pipeline, each intermediate object left
## in a global to look at. Step through it line by line. The tests run this file.
using SimulationStrategies
using SimulationStrategies: JLD2

## 1. The design and its jobs ----------------------------------------------------------------
## One StudyConfig fixes everything: the parameter box, the grid size, the runs, the
## replications per point, the test-set size, the seed and the DOEs to compare.
config = StudyConfig(
    lower_bounds=PowerTInput(0.01, 10, 0.001),   # (d, n, alpha)
    upper_bounds=PowerTInput(1.0, 200, 0.1),
    n_per_dim=3:3,          # 3 levels per factor: 3^3 = 27 training points per job
    n_training_runs=2,      # every DOE drawn twice
    n_emp=20,               # Monte Carlo replications per training point
    n_test_points=100,
    master_seed=2026,
    DOEs=[:grid_even, :random, :lhs],
    design_tag=:walkthrough,
    y_kind=:simulated,
)
config.id                           # the hash job and result files are matched by
println(config_fingerprint(config)) # the text that hash is computed from

## One job per size, run and DOE: 1 × 2 × 3 = 6, each carrying config.id. On the cluster,
## each is one array task of step 2.
jobs = build_job_list(config)

## 2. One job's training data ----------------------------------------------------------------
job = only(filter(j -> j.DOE == :random && j.run == 1, jobs))

## Two random streams per job, pure functions of (master_seed, job_id): rng_X draws the
## design points, rng_y simulates the outcomes.
rng_X, rng_y = job_rngs(job, config.master_seed)

## 3^3 = 27 points spread at random over the box; n is drawn among the integers.
X = build_doe(job.DOE, rng_X, config.lower_bounds, config.upper_bounds, job.dim_size)
DataFrame(inputs_to_matrix(X), [:d, :n, :alpha])

## The other two DOEs of run 1, each from its own job's stream, for comparison.
grid_job = only(filter(j -> j.DOE == :grid_even && j.run == 1, jobs))
lhs_job = only(filter(j -> j.DOE == :lhs && j.run == 1, jobs))
X_grid = build_doe(:grid_even, job_rngs(grid_job, config.master_seed)[1], config.lower_bounds, config.upper_bounds, 3)
X_lhs = build_doe(:lhs, job_rngs(lhs_job, config.master_seed)[1], config.lower_bounds, config.upper_bounds, 3)
DataFrame(inputs_to_matrix(X_grid), [:d, :n, :alpha])
DataFrame(inputs_to_matrix(X_lhs), [:d, :n, :alpha])

## The y-function. At one point: run n_emp two-sample t-tests at (d, n, alpha) and take the
## share that is significant. copy(rng_y) leaves rng_y untouched for the full run below.
y_function = power_t(:simulated; n_reps=job.n_emp)
x = X[1]
SimulationStrategies.calc_power_t_simulated(x.d, x.n, x.n, x.alpha, job.n_emp; rng=copy(rng_y))
calc_power_t(x.d, x.n, x.n, x.alpha)   # the analytical power it estimates

## Every point, one after the other from the one stream (the rng keyword is not broadcast).
Y = y_function.(X; rng=rng_y)
Y[1]                                    # the estimate and its replications

training = DataFrame(inputs_to_matrix(X), [:d, :n, :alpha])
training.power_hat = outcome.(Y)
training.power_true = [calc_power_t(x.d, x.n, x.n, x.alpha) for x in X]
training

## The package builds exactly this.
training_data = build_training_data_per_job(job, config, y_function)
outcome.(training_data.Y) == outcome.(Y)

## 3. Fit and score one surrogate ------------------------------------------------------------
## The test set of the job's run, shared by every DOE and size of that run: random points
## over the same box and the analytical power at them, the truth the surrogates are scored
## against. Step 2 builds it the same way from `truth` below.
truth = power_t(:analytical)
test_data = build_test_data(config, config.n_test_points, truth; run=job.run)
DataFrame(inputs_to_matrix(test_data.X), [:d, :n, :alpha])

## A GP sees the 27 noisy training points and is scored on the 100 test points.
fit_config = FitGPConfig(n_hyperparameter_starts=2, kernel_functions=[Matern52Kernel])
fits = fit_and_evaluate(training_data, test_data, fit_config)
evaluation = fits[:Matern52Kernel_het]   # `_het`: the known Monte Carlo noise is on the GP's diagonal
evaluation.diff                         # per test point: estimated - analytical
error_metrics(evaluation)               # the error statistics of the metric table
pointwise_errors(evaluation, test_data) # per test point: inputs, estimated, analytical, diff

## 4. Every job, as the cluster runs them -----------------------------------------------------
## Steps 1 to 3 of the cluster pipeline (src/pipeline.jl), into a temporary folder laid out
## like data/<Example>/ and deleted when Julia exits. Step 1 saves the config and the job
## list, and prints the sbatch command of step 2.
root = mktempdir()
write_design(root, config)
write_job_list(root, [config]; runs=1:config.n_training_runs)

## Step 2: array task i does sections 2 and 3 for jobs[i], scored on the test set of its own
## run, and saves the training data and the evaluations to a job file. The `Example` holds
## what an example file ends with: the design with its truth, the y-function factory and the
## surrogates.
example = Example(; designs=() -> [config => truth], y_factory=power_t, fit_configs=_ -> [fit_config])
job_files = [run_job(root, i, example) for i in eachindex(jobs)]
JLD2.load(first(job_files))

## Step 3: the job files reduced to linked tables in results_summary/.
summary_dir = summarize_results(root)
[relpath(joinpath(dir, f), root) for (dir, _, files) in walkdir(root) for f in files]   # every file written

## 5. The tables, read back ------------------------------------------------------------------
results = load_results(summary_dir)
results.designs                         # one row per design, every config field as text
results.jobs                            # one row per job: its DOE, size and run
results.fits                            # one row per job, surrogate and statistic, keyed by (config_id, job_id)
results.local_comparison                # one row per random and LHS fit, with the grid's job_id_grid
by_design = results_by_design(results)  # every table joined with its jobs, per design, as the reports read them
fit_results = by_design.fit_results["walkthrough"]
summarize_runs(fit_results)             # mean over the runs, per DOE and statistic
summarize_ratio_runs(filter(:metric => ==(:RMSE), fit_results))   # each DOE's RMSE against the grid's, run by run: the ratio and its CI
SimulationStrategies.summarize_local_runs(by_design.local_results["walkthrough"])   # the win rate against the grid, over the runs
