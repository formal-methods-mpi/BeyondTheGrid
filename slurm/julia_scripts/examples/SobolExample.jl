## SobolExample: the Sobol' G* function (src/examples/sobol.jl, @saltelli2010variance), whose
## Sobol indices are known.
##
## The manuscript reads some of these globals by name, so keep their names.

using SimulationStrategies, Random

## Sizes ----------------------------------------------------------------------------------
min_training_size = 3   # G*(0) = G*(1), so a grid with only the two bounds sees a constant surface
max_training_size = 5   # with 7 factors, 5^7 = 78125 training points: only the sparse GP fits that
n_per_dim_range = min_training_size:max_training_size   # the graded preset, budget designs included
n_per_dim_range_other = min_training_size:4             # the other presets, to save computing time
n_emp = 50              # Monte Carlo replications per training point of the :simulated designs
noise_ratio = 0.5       # per-replication noise sd, in units of the function's sd
n_training_runs = 200   # R_max; the stopping rule (PrecisionSettings) decides how many of them run
n_test_points = 10_000

## The G* function: a shift δ (drawn once) and curvature α shared by every design; the
## presets of `a` set how much each input matters.
δ = sobol_g_star_shift(Random.Xoshiro(8302))
α = SOBOL_G_ALPHA

## Standard designs ------------------------------------------------------------------------
## Each preset of `a` crossed with the noise-free (analytical) and the noisy (simulated) version.
presets = (:one_dominant, :graded, :four_equal, :all_equal)

master_seeds = Dict(
    :one_dominant_noise_free => 31007,
    :one_dominant_noisy => 31008,
    :graded_noise_free => 42011,
    :graded_noisy => 42012,
    :four_equal_noise_free => 53017,
    :four_equal_noisy => 53018,
    :all_equal_noise_free => 75029,
    :all_equal_noisy => 75030,
)

function standard_design(preset, version, y_kind)
    design_tag = Symbol(preset, :_, version)
    a = SOBOL_G_A_PRESETS[preset]
    return StudyConfig(
        n_per_dim=(preset === :graded ? n_per_dim_range : n_per_dim_range_other),
        n_training_runs=n_training_runs,
        n_emp=(y_kind === :simulated ? n_emp : nothing),
        n_test_points=n_test_points,
        lower_bounds=SOBOL_G_LOWER,
        upper_bounds=SOBOL_G_UPPER,
        master_seed=master_seeds[design_tag],
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=design_tag,
        y_kind=y_kind,
        # The arguments of sobol_g_star; only the simulated one adds noise.
        y_kwargs=y_kind === :simulated ? (a=a, δ=δ, α=α, noise_ratio=noise_ratio) : (a=a, δ=δ, α=α),
    )
end

standard_designs = [standard_design(preset, version, y_kind) for preset in presets
                    for (version, y_kind) in pairs((noise_free=:analytical, noisy=:simulated))]

## Budget allocation (MCSE discussion) ------------------------------------------------------
## A fixed total simulation budget per training set: the more levels per factor, the fewer
## replications per point (`replications`). The base design (budget_base_n levels per factor)
## gets budget_n_emp_target replications per point, the most common choice in the review of
## Siepe et al. (2024). Only the simulated regime has replications. One design per budget,
## tagged budget_<B>. The smaller budget leaves one replication per point at
## max_training_size, too few for a per-point noise estimate, so that design's GPs fit a
## nugget alone at every size.
budget_n_emp_target = 1000
budget_base_n = 3
budget_preset = :graded                                                            # every input matters, less so from x1 to x7
total_budgets = [max_training_size^7, budget_n_emp_target * budget_base_n^7]   # [78125, 2187000]

budget_designs = [
    StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        lower_bounds=SOBOL_G_LOWER,
        upper_bounds=SOBOL_G_UPPER,
        master_seed=86037,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol("budget_", B),
        y_kind=:simulated,
        budget=B,
        y_kwargs=(; a=SOBOL_G_A_PRESETS[budget_preset], δ=δ, α=α, noise_ratio=noise_ratio,
                  (B == total_budgets[1] ? (known_noise=false,) : (;))...),
    )
    for B in total_budgets
]

## Step 1: every design, with the function its test set is computed from -----------------
## The noise-free G* of the design's own `a`.
truth(config) = sobol_g_star(:analytical; a=config.y_kwargs.a, δ=config.y_kwargs.δ, α=config.y_kwargs.α)

designs() = [config => truth(config) for config in [standard_designs; budget_designs]]

## Step 2: the surrogates ------------------------------------------------------------------
## The sparse GP in place of the exact ones, which cannot fit up to 78125 training points. A
## small training set takes fewer inducing points than the default. With known noise, the
## homoscedastic Matérn-5/2 joins as the noise model's robustness check, as in default_fit_configs.
## At max_training_size, the primary Matérn-5/2 is the only GP, to save computing time.
function fit_configs(training_data)
    n_inducing = min(length(training_data.X) - 1, FitSparseGPConfig().n_inducing)
    training_data.job.dim_size == max_training_size && return default_fit_configs(training_data;
        gps=[FitSparseGPConfig(; n_inducing, kernel_functions=[Matern52Kernel])])
    gps = FitConfig[FitSparseGPConfig(; n_inducing)]
    SimulationStrategies.known_noise_var(training_data.Y) === nothing ||
        push!(gps, FitSparseGPConfig(; n_inducing, noise_model=:homoscedastic, kernel_functions=[Matern52Kernel]))
    return default_fit_configs(training_data; gps)
end

## Here the Sobol indices are the point of the example. Their truth is estimated from the
## noise-free G* on the same Sobol sample as the surrogates, not taken from the analytic indices.
Example(;
    designs,
    y_factory=sobol_g_star,
    fit_configs,
    sobol=config -> SobolConfig(config),
    ## At the largest size, a CPU per optimizer start of the only GP.
    sbatch=m -> m == max_training_size ? "--partition=long --cpus-per-task=3 --mem=30G --time=3-00:00:00" :
                                         "--mem=24G --time=23:30:00",
    ## The full key: "Matern52Kernel_" would also match the homoscedastic check, Matern52Kernel_sparse.
    precision=PrecisionSettings(budget_m0=budget_base_n, surrogate="Matern52Kernel_sparse_het"),
)
