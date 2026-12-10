## PowerTExample: the power of a one-sided two-sample t-test (src/examples/power_t.jl).

using SimulationStrategies

## Sizes every design shares --------------------------------------------------------------
n_per_dim_range = 3:8   # with 3 factors, 8^3 = 512 training points at most
n_training_runs = 200   # R_max; the stopping rule (PrecisionSettings) decides how many of them run
n_emp = 50              # Monte Carlo replications per training point of the :simulated designs
n_test_points = 10_000

## Box (d, n, alpha) of most designs
restricted = (lower_bounds=PowerTInput(0.01, 10, 0.001), upper_bounds=PowerTInput(1.0, 200, 0.1))

## Standard designs ------------------------------------------------------------------------
## Template only, never run itself: every design built from it sets its own seed and tag.
standard = StudyConfig(;
    restricted...,
    n_per_dim=n_per_dim_range,
    n_training_runs=n_training_runs,
    n_test_points=n_test_points,
    master_seed=1985,
    DOEs=[:grid_even, :grid_uneven, :random, :lhs],
    design_tag=:restricted,
)

restricted_noise_free = StudyConfig(standard; design_tag=:restricted_noise_free, master_seed=2819)

restricted_noisy = StudyConfig(standard;
    design_tag=:restricted_noisy,
    master_seed=2911,
    y_kind=:simulated,
    n_emp=n_emp,
)

## Analytical power with a smooth dent (hole) or a discontinuity (jump), to stress the
## surrogates.
hole = StudyConfig(standard; design_tag=:hole, master_seed=1997, y_kind=:hole)
jump = StudyConfig(standard; design_tag=:jump, master_seed=2060, y_kind=:jump)

## A wider box.
extended_noisy = StudyConfig(standard;
    lower_bounds=PowerTInput(0.0001, 4, 0.0001),
    upper_bounds=PowerTInput(2.0, 400, 0.2),
    design_tag=:extended_noisy,
    master_seed=321278,
    y_kind=:simulated,
    n_emp=n_emp,
)

## Four factors, one irrelevant: the surrogates have to learn to ignore it. n^4 grid points,
## so a shorter range.
four = StudyConfig(
    lower_bounds=PowerTInput4(0.01, 10, 0.001, 0.5),
    upper_bounds=PowerTInput4(1.0, 200, 0.1, 1.5),
    n_per_dim=3:5,
    n_training_runs=n_training_runs,
    n_test_points=n_test_points,
    master_seed=1_000_000,
    DOEs=[:grid_even, :random, :lhs],
    design_tag=:four,
    y_kind=:simulated,
    n_emp=n_emp,
)

## Budget allocation (MCSE discussion) ------------------------------------------------------
## A fixed total simulation budget per training set: the more levels per factor, the fewer
## replications per point (`replications`). One design per budget, tagged budget_<B>; both
## share the seed, and so the test set. 512 = 8^3 leaves one replication per point at m_max,
## too few for a per-point MCSE, so that design's GPs fit a nugget alone at every size.
budget_base_n = 3   # the base design m_0 of the comparison with m_max: 67_527 = 2501 * 3^3

budget_designs = [
    StudyConfig(standard;
        design_tag=Symbol("budget_", B),
        master_seed=92999,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        y_kind=:simulated,
        budget=B,
        y_kwargs=y_kwargs,
    )
    for (B, y_kwargs) in [512 => (known_noise=false,), 67_527 => (;)]
]

## Adaptive allocation (MCSE discussion) ----------------------------------------------------
## Instead of a fixed count, every training point gets the replications its own analytical
## power needs to reach target_mcse (power_t(:adaptive)).
adaptive = StudyConfig(standard;
    design_tag=:adaptive_budget,
    master_seed=81111,
    DOEs=[:grid_even, :random, :lhs],
    y_kind=:adaptive,
    y_kwargs=(target_mcse=0.01, min_reps=2),
)

## Step 1: every design, with the function its test set is computed from -----------------
designs() = [
    restricted_noise_free => power_t(:analytical),
    restricted_noisy => power_t(:analytical),
    hole => power_t(:hole),
    jump => power_t(:jump),
    extended_noisy => power_t(:analytical),
    four => power_t(:analytical),
    (design => power_t(:analytical) for design in budget_designs)...,
    adaptive => power_t(:analytical),
]

Example(;
    designs,
    y_factory=power_t,
    sobol=config -> SobolConfig(config),
    sbatch="--mem=5G --time=00:10:00",
    precision=PrecisionSettings(budget_m0=budget_base_n),
)
