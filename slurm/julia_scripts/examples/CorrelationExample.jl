## CorrelationExample: the MSE of a correlation estimator under measurement error
## (src/examples/correlation.jl). There is no closed-form truth, so its test sets are a
## high-replication Monte Carlo run, built ahead on compute nodes (step 0, `test_sets`), one
## per run.
##
## The manuscript reads some of these globals by name, so keep their names.

using SimulationStrategies

## Sizes every design shares --------------------------------------------------------------
min_training_size = 2
max_training_size = 8   # with 4 factors, 8^4 = 4096 training points, still comfortable for the GP
n_per_dim_range = min_training_size:max_training_size
n_emp = (noisy=50, noise_free=10_000)   # Monte Carlo replications per training point
n_training_runs = 200   # R_max; the stopping rule (PrecisionSettings) decides how many of them run
n_test_points = 10_000
## Monte Carlo replications per test point. 
truth_reps = 100_000

## Boxes (true_cor, n, rel_per_item, df)
design_bounds = (
    extended=(lower=CorrelationInput(0.0, 10, 0.05, 2.1),
        upper=CorrelationInput(0.9, 200, 0.5, 30.0)),
    restricted=(lower=CorrelationInput(0.1, 30, 0.15, 2.1),
        upper=CorrelationInput(0.5, 150, 0.4, 15.0)),
)

## Standard designs ------------------------------------------------------------------------
## Each box crossed with few and many replications per training point.
master_seeds = Dict(
    :extended_noise_free => 4711,
    :extended_noisy => 4712,
    :restricted_noise_free => 5811,
    :restricted_noisy => 5812,
)

## Pearson's MSE, and the MSE difference of each rank estimator to it.
y_variants = [
    (correlation_type=:pearson,),
    (correlation_type=:spearman, baseline=:pearson),
    (correlation_type=:kendall, baseline=:pearson),
    (correlation_type=:kendall, baseline=:spearman)
]   
## Pearson keeps its tags from before the contrasts, so its test sets and results on the
## cluster stay valid.
y_tag(y_kwargs) = haskey(y_kwargs, :baseline) ?
    Symbol(y_kwargs.correlation_type, :_vs_, y_kwargs.baseline, :_) : Symbol("")



function standard_design(design, version, y_kwargs)
    seed_tag = Symbol(design, :_, version)
    return StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_emp=n_emp[version],
        n_test_points=n_test_points,
        lower_bounds=design_bounds[design].lower,
        upper_bounds=design_bounds[design].upper,
        master_seed=master_seeds[seed_tag],
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol(y_tag(y_kwargs), seed_tag),
        y_kind=:simulated,
        y_kwargs=y_kwargs,
    )
end

## Build the design specific StudyConfig objects:
standard_designs = [standard_design(design, version, y_kwargs)
                    for design in keys(design_bounds) for version in keys(n_emp) for y_kwargs in y_variants]

## Budget allocation (MCSE discussion) ------------------------------------------------------
budget_n_emp_target = 1000 ## Most common number in Siepe (2024)
budget_base_n = 3 ## Minimal design size. 
## The smaller budget leaves one replication per point at max_training_size, too few for an
## MCSE, so that design's GPs fit a nugget alone at every size.
total_budgets = [max_training_size^4, budget_n_emp_target * budget_base_n^4]   # [4096, 81000]

budget_designs = [
    StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        lower_bounds=design_bounds.restricted.lower,
        upper_bounds=design_bounds.restricted.upper,
        master_seed=991,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol(y_tag(y_kwargs), :budget_, B),
        y_kind=:simulated,
        budget=B,
        y_kwargs=(B == total_budgets[1] ? (; y_kwargs..., known_noise=false) : y_kwargs),
    )
    for B in total_budgets for y_kwargs in y_variants
]

## Step 0: the test sets, built ahead on compute nodes ------------------------------------
## The y variants of one seed share their test points and their draws, so one truth scores
## them all on the same draws (`correlation_mse_variants`), and one step 0 task builds their
## test sets together. `named_configs` pairs each variant's test set name with its config.
function truth_test_sets(named_configs)
    truth = correlation_mse_variants(NamedTuple(name => config.y_kwargs for (name, config) in named_configs);
        n_reps=truth_reps)
    return [name => PrebuiltTestSet(config; truth, settings=(n_reps=truth_reps, config.y_kwargs...))
            for (name, config) in named_configs]
end

## One test set per standard design, and one per y variant that both budget designs share.
budget_test_set(y_kwargs) = Symbol(y_tag(y_kwargs), :budget)
standard_test_sets = [truth_test_sets([c.design_tag => c for c in standard_designs if c.master_seed == seed])
                      for seed in unique(c.master_seed for c in standard_designs)]
budget_test_sets = truth_test_sets([budget_test_set(y_kwargs) => first(c for c in budget_designs if c.y_kwargs == y_kwargs)
                                    for y_kwargs in y_variants])
test_sets = NamedTuple(vcat(standard_test_sets..., budget_test_sets))

designs() = [
    [config => config.design_tag for config in standard_designs];
    [design => budget_test_set(design.y_kwargs) for design in budget_designs]
]

## No analytic Sobol indices here: the true indices are those of the test sets' truth on the
## surrogates' Sobol sample, one per entry of `test_sets`, built in step 0 (`sobol`).
Example(;
    designs,
    y_factory=correlation_mse,
    sobol=config -> SobolConfig(config),
    sbatch="--mem=16G --time=23:30:00",
    test_sets,
    precision=PrecisionSettings(budget_m0=budget_base_n),
)