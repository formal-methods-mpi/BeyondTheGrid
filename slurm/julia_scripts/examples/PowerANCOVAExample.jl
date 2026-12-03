## PowerANCOVAExample: the power of an ANCOVA (src/examples/power_ancova.jl).
##
## The manuscript reads some of these globals by name, so keep their names.

using SimulationStrategies

## Sizes every design shares --------------------------------------------------------------
min_training_size = 2
max_training_size = 6   # with 5 factors, 6^5 = 7776 training points
n_per_dim_range = min_training_size:max_training_size
n_emp = 50              # Monte Carlo replications per training point of the :simulated designs
n_training_runs = 200   # R_max; the stopping rule (PrecisionSettings) decides how many of them run
n_test_points = 10_000

## Boxes (G, n, δ², P, alpha)
design_bounds = (
    extended=(lower=PowerAncovaInput(2, 10, 0.001, 1, 0.001),
        upper=PowerAncovaInput(8, 150, 0.20, 10, 0.10)),
    restricted=(lower=PowerAncovaInput(2, 20, 0.005, 1, 0.01),
        upper=PowerAncovaInput(8, 100, 0.1, 7, 0.05)),
)

## Standard designs ------------------------------------------------------------------------
## Each box crossed with the noise-free (analytical) and the noisy (simulated) version.
master_seeds = Dict(
    :extended_noise_free => 19121,
    :extended_noisy => 2900,
    :restricted_noise_free => 18881,
    :restricted_noisy => 2881,
)

standard_designs = [
    StudyConfig(
        lower_bounds=bounds.lower,
        upper_bounds=bounds.upper,
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        master_seed=master_seeds[Symbol(design, :_, version)],
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol(design, :_, version),
        y_kind=y_kind,
        n_emp=(y_kind === :simulated ? n_emp : nothing),
    )
    for (design, bounds) in pairs(design_bounds)
    for (version, y_kind) in pairs((noise_free=:analytical, noisy=:simulated))
]

## Budget allocation (MCSE discussion) ------------------------------------------------------
## A fixed total simulation budget per training set: the more levels per factor, the fewer
## replications per point (`replications`). The base design (budget_base_n levels per factor)
## gets budget_n_emp_target replications per point, the most common choice in the review of
## Siepe et al. (2024). One design per budget, tagged budget_<B>. The smaller budget leaves
## one replication per point at max_training_size, too few for a per-point MCSE, so that
## design's GPs fit a nugget alone at every size.
budget_n_emp_target = 1000
budget_base_n = 3
total_budgets = [max_training_size^5, budget_n_emp_target * budget_base_n^5]  # [7776, 243000]

budget_designs = [
    StudyConfig(
        lower_bounds=design_bounds.restricted.lower,
        upper_bounds=design_bounds.restricted.upper,
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        master_seed=2299911,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol("budget_", B),
        y_kind=:simulated,
        budget=B,
        y_kwargs=(B == total_budgets[1] ? (known_noise=false,) : (;)),
    )
    for B in total_budgets
]

## Step 1: every design, with the function its test set is computed from -----------------
designs() = [config => power_ancova(:analytical) for config in [standard_designs; budget_designs]]

Example(;
    designs,
    y_factory=power_ancova,
    sobol=config -> SobolConfig(config),
    sbatch="--mem=32G --time=23:30:00",
    precision=PrecisionSettings(budget_m0=budget_base_n),
)
