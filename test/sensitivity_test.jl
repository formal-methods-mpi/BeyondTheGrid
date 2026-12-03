@isdefined(ttest_config) || include("test_helpers.jl")
using GLM: GLM
using SimulationStrategies: compute_sobol_indices, anova_sobol_indices

# Sobol indices of the analytical t-test power (calc_power_t) over the ttest_config box,
# and of surrogates fitted to it: the test-set errors' global counterpart.

power_true(xs) = [calc_power_t(x.d, x.n, x.n, x.alpha) for x in xs]

@testset "SobolConfig copies the bounds and seeds from the master seed" begin
    config = ttest_config()
    sobol = SobolConfig(config)
    @test sobol.lower_bounds == config.lower_bounds
    @test sobol.upper_bounds == config.upper_bounds
    @test sobol.n_samples == 2^14
    @test sobol.seed == rng_purpose(config.master_seed, 4)

    # The SobolConfig route is the StudyConfig route with a copied seed: the same sample
    # every time, and the config's own rng untouched.
    sobol = SobolConfig(config; n_samples=2^8)
    direct = compute_sobol_indices(power_true, config, 2^8, rng_purpose(config.master_seed, 4))
    from_config = compute_sobol_indices(power_true, sobol)
    @test from_config.S1 == direct.S1
    @test from_config.ST == direct.ST
    @test from_config.S2 == direct.S2
    @test compute_sobol_indices(power_true, sobol).S1 == direct.S1
    @test sobol.seed == rng_purpose(config.master_seed, 4)
end

@testset "compute_sobol_indices recovers the structure of the analytical power" begin
    config = ttest_config()
    s = compute_sobol_indices(power_true, config, 2^10, Random.Xoshiro(1))
    @test s.factors == [:d, :n, :alpha]
    @test s.n_samples == 2^10
    # Power rises in every factor; the effect size and sample size dominate, and their
    # interaction is what makes S_T exceed S_1.
    @test all(isfinite, s.S1) && all(isfinite, s.ST)
    @test all(s.ST .>= s.S1 .- 0.05)
    @test sum(s.ST) >= 0.95
    @test s.S1[1] > s.S1[3] && s.S1[2] > s.S1[3]
end

## Estimator checks against functions with closed-form Sobol indices
## -----------------------------------------------------------------

# Ishigami function (Ishigami & Homma, 1990), the reference example of GlobalSensitivity.jl
# and R's `sensitivity`: f = sin(x1) + A sin²(x2) + B x3⁴ sin(x1), x ~ U(-π, π)³. Its
# variance decomposition is known exactly: x3 acts only through its interaction with x1.
struct IshigamiInput <: SimulationInput
    x1::Float64
    x2::Float64
    x3::Float64
end
const ISHIGAMI_A, ISHIGAMI_B = 7.0, 0.1
ishigami(x::IshigamiInput) = sin(x.x1) + ISHIGAMI_A * sin(x.x2)^2 + ISHIGAMI_B * x.x3^4 * sin(x.x1)
ishigami(xs::AbstractVector{IshigamiInput}) = ishigami.(xs)
const ISHIGAMI_LOWER = IshigamiInput(-pi, -pi, -pi)
const ISHIGAMI_UPPER = IshigamiInput(pi, pi, pi)

function ishigami_truth()
    A, B = ISHIGAMI_A, ISHIGAMI_B
    V = A^2 / 8 + B * pi^4 / 5 + B^2 * pi^8 / 18 + 1 / 2
    V1 = (1 + B * pi^4 / 5)^2 / 2
    V2 = A^2 / 8
    V13 = B^2 * pi^8 * 8 / 225
    return (S1=[V1, V2, 0.0] ./ V, ST=[V1 + V13, V2, V13] ./ V, S13=V13 / V)
end

# A regular m-level grid with levels at bin midpoints, the discrete uniform closest to the
# continuous one (the endpoint grid puts extra mass on the boundary, see the reports).
ishigami_grid(m; midpoints) = begin
    levels = midpoints ?
        (edges = range(-pi, pi; length=m + 1); (edges[1:end-1] .+ edges[2:end]) ./ 2) :
        range(-pi, pi; length=m)
    [IshigamiInput(a, b, c) for a in levels for b in levels for c in levels]
end

@testset "compute_sobol_indices recovers the analytical Ishigami indices" begin
    truth = ishigami_truth()
    # Sanity of the reference values themselves (Saltelli et al. 2008, table 4.1 region).
    @test truth.S1 ≈ [0.3139, 0.4424, 0.0] atol = 5e-4
    @test truth.ST ≈ [0.5576, 0.4424, 0.2437] atol = 5e-4
    @test sum(truth.S1) + truth.S13 ≈ 1

    s = compute_sobol_indices(ishigami, ISHIGAMI_LOWER, ISHIGAMI_UPPER, 2^14, Random.Xoshiro(1))
    @test s.factors == [:x1, :x2, :x3]
    @test s.n_samples == 2^14
    @test s.S1 ≈ truth.S1 atol = 0.01
    @test s.ST ≈ truth.ST atol = 0.01
    # S2 is the upper triangle: the only second-order term is the x1 × x3 interaction.
    @test s.S2[1, 3] ≈ truth.S13 atol = 0.01
    @test abs(s.S2[1, 2]) < 0.01
    @test abs(s.S2[2, 3]) < 0.01
    @test all(iszero, s.S2[i, j] for i in 1:3, j in 1:3 if i >= j)

    # The same seed gives the same sample; fewer points are still close to the truth.
    again = compute_sobol_indices(ishigami, ISHIGAMI_LOWER, ISHIGAMI_UPPER, 2^14, Random.Xoshiro(1))
    @test again.S1 == s.S1 && again.ST == s.ST && again.S2 == s.S2
    coarse = compute_sobol_indices(ishigami, ISHIGAMI_LOWER, ISHIGAMI_UPPER, 2^10, Random.Xoshiro(1))
    @test coarse.S1 ≈ truth.S1 atol = 0.05
    @test coarse.ST ≈ truth.ST atol = 0.05

    # The StudyConfig route only reads the bounds off the config.
    config = StudyConfig(
        lower_bounds=ISHIGAMI_LOWER, upper_bounds=ISHIGAMI_UPPER, n_per_dim=2:2, n_training_runs=1,
        n_emp=0, n_test_points=2, master_seed=1, DOEs=[:grid_even],
        design_tag=:ishigami, y_kind=:analytical,
    )
    via_config = compute_sobol_indices(ishigami, config, 2^10, Random.Xoshiro(1))
    @test via_config.S1 == coarse.S1 && via_config.ST == coarse.ST
end

# Additive function with an integer factor: no interactions, so S1 = ST and S2 = 0, and
# every index is a ratio of the factors' own variances. d ~ U(0, 1) has variance 1/12;
# n, sampled on the widened bounds and rounded back (see compute_sobol_indices), is the
# discrete uniform on 10..19 with variance (m² - 1)/12, m = 10.
struct AdditiveInput <: SimulationInput
    d::Float64
    n::Int
end
additive(xs::AbstractVector{AdditiveInput}) = [3.0 * x.d + x.n for x in xs]

@testset "compute_sobol_indices: additive function with an integer factor" begin
    Vd = 9 / 12
    Vn = (10^2 - 1) / 12
    truth = [Vd, Vn] ./ (Vd + Vn)
    s = compute_sobol_indices(additive, AdditiveInput(0.0, 10), AdditiveInput(1.0, 19), 2^12, Random.Xoshiro(2))
    @test s.factors == [:d, :n]
    @test s.S1 ≈ truth atol = 0.01
    @test s.ST ≈ truth atol = 0.01
    @test abs(s.S2[1, 2]) < 0.01
    @test sum(s.S1) ≈ 1 atol = 0.02

    # Integer inputs must actually reach f as integers within the bounds.
    seen = Set{Int}()
    probe(xs) = (foreach(x -> push!(seen, x.n), xs); additive(xs))
    compute_sobol_indices(probe, AdditiveInput(0.0, 10), AdditiveInput(1.0, 19), 2^8, Random.Xoshiro(2))
    @test seen == Set(10:19)
end

# Pure interaction: f = a·b on [-1, 1]². Both main effects vanish, the pair carries all
# the variance, and each total-order index is 1.
struct ProductInput <: SimulationInput
    a::Float64
    b::Float64
end
product(xs::AbstractVector{ProductInput}) = [x.a * x.b for x in xs]

@testset "compute_sobol_indices: pure interaction" begin
    s = compute_sobol_indices(product, ProductInput(-1.0, -1.0), ProductInput(1.0, 1.0), 2^12, Random.Xoshiro(3))
    @test s.S1 ≈ [0.0, 0.0] atol = 0.01
    @test s.ST ≈ [1.0, 1.0] atol = 0.01
    @test s.S2[1, 2] ≈ 1.0 atol = 0.01
end

## ANOVA on a full grid
## --------------------

# η² of the saturated categorical model in `factors` (all main effects and interactions),
# as the R² of a GLM.jl least-squares fit: checks the cell-mean shortcut in _grid_r2
# against a standard ANOVA model. Every model here leaves out a factor, so residual df > 0.
function eta2_glm(inputs, y, factors::Vector{Symbol})
    df = DataFrame([f => getfield.(inputs, f) for f in factors])
    df.y = y
    rhs = reduce(*, GLM.term.(factors))   # a * b expands to a + b + a & b
    model = GLM.lm(GLM.term(:y) ~ rhs, df; contrasts=Dict(f => GLM.DummyCoding() for f in factors))
    return GLM.r2(model)
end

@testset "anova_sobol_indices: η² of a full-factorial ANOVA on a grid" begin
    # A deliberately irregular grid (unequal, unsorted levels, integer factor) so nothing
    # relies on evenly spaced or ordered levels; the ANOVA is a property of the cells only.
    levels_d = [0.9, 0.1, 0.4]
    levels_n = [30, 10, 200, 50]
    levels_alpha = [0.05, 0.01]
    inputs = [PowerTInput(d, n, a) for a in levels_alpha for n in levels_n for d in levels_d]
    y = [calc_power_t(x.d, x.n, x.n, x.alpha) for x in inputs]
    rng = Random.Xoshiro(11)
    perm = randperm(rng, length(inputs))   # order of the cells must not matter
    s = anova_sobol_indices(inputs[perm], y[perm])

    @test s.factors == [:d, :n, :alpha]
    @test s.n_samples == 24

    factors = s.factors
    for (i, f) in enumerate(factors)
        @test s.S1[i] ≈ eta2_glm(inputs, y, [f])
        @test s.ST[i] ≈ 1 - eta2_glm(inputs, y, setdiff(factors, [f]))
    end
    for i in 1:3, j in 1:3
        if i < j
            @test s.S2[i, j] ≈ eta2_glm(inputs, y, [factors[i], factors[j]]) - s.S1[i] - s.S1[j]
        else
            @test s.S2[i, j] == 0
        end
    end
    # A saturated three-factor model explains everything: the indices of all orders sum to 1.
    S123 = 1 - sum(s.S1) - sum(s.S2)
    @test 0 <= S123 <= 1
    @test all(s.ST .>= s.S1)
    @test sum(s.ST) >= 1

    # An additive response has no interactions: S1 = ST, S2 = 0, ΣS1 = 1 -- exactly.
    y_add = [2x.d + x.n / 100 - 10x.alpha for x in inputs]
    s_add = anova_sobol_indices(inputs, y_add)
    @test s_add.S1 ≈ s_add.ST
    @test sum(s_add.S1) ≈ 1
    @test all(abs.(s_add.S2) .< 1e-12)

    # Not a full grid: a missing cell, a duplicated cell, or an unbalanced random sample.
    @test_throws ArgumentError anova_sobol_indices(inputs[2:end], y[2:end])
    @test_throws ArgumentError anova_sobol_indices(vcat(inputs, inputs[1:1]), vcat(y, y[1:1]))
    random_inputs = [PowerTInput(rand(rng), rand(rng, 10:200), rand(rng)) for _ in 1:24]
    @test_throws ArgumentError anova_sobol_indices(random_inputs, y)
    @test_throws ArgumentError anova_sobol_indices(PowerTInput[], Float64[])
end

@testset "anova_sobol_indices converges to the continuous Ishigami indices" begin
    truth = ishigami_truth()
    # Midpoint levels: the discrete uniform is a Riemann-midpoint quadrature of the
    # continuous one, so the error falls off fast -- 21 levels are already within 0.01.
    inputs = ishigami_grid(21; midpoints=true)
    s = anova_sobol_indices(inputs, ishigami.(inputs))
    @test s.n_samples == 21^3
    @test s.S1 ≈ truth.S1 atol = 0.01
    @test s.ST ≈ truth.ST atol = 0.01
    @test s.S2[1, 3] ≈ truth.S13 atol = 0.01
    @test abs(s.S2[1, 2]) < 1e-10 && abs(s.S2[2, 3]) < 1e-10
    @test abs(s.S1[3]) < 1e-20   # x3 has no main effect at all, on any grid (rounding only)

    # Endpoint levels (the evenly spaced grid the DOEs use) converge too, only slower.
    errors = map((11, 21, 41)) do m
        inputs = ishigami_grid(m; midpoints=false)
        s = anova_sobol_indices(inputs, ishigami.(inputs))
        maximum(abs.(vcat(s.S1 .- truth.S1, s.ST .- truth.ST)))
    end
    @test issorted(errors; rev=true)
    @test errors[end] < 0.03
end

## Sobol indices as a fit output
## ----------------------------

@testset "fits report Sobol indices next to the test-set errors when given a SobolConfig" begin
    set_single_blas_thread!()

    config = ttest_config(n_per_dim=4:4, n_test_points=20, DOEs=[:grid_even])
    training_data = only(values(build_training_data(config; y_function=power_t(:analytical))))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))
    sobol = SobolConfig(config; n_samples=2^8)
    truth = compute_sobol_indices(power_true, sobol)

    gp_config = FitGPConfig(n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel])
    xgb_config = FitXGBoostConfig(patience=5)
    nn_config = FitNeuralNetConfig(n_epochs=500, patience=5)

    # Without a SobolConfig there are no indices and no Sobol table.
    plain = fit_and_evaluate(training_data, test_data, gp_config)
    @test only(values(plain)).sobol === nothing
    @test tabulate_evaluations([(; training_data, fit_results=plain)]).sobol_df === nothing

    for fit_config in (gp_config, xgb_config, nn_config)
        fit_results = fit_and_evaluate(training_data, test_data, fit_config; sobol=sobol)
        summary = tabulate_evaluations([(; training_data, fit_results)])
        for (K, evaluation) in fit_results
            @test isfinite(error_metrics(evaluation).RMSE)
            s = evaluation.sobol
            @test s isa SobolIndices
            @test s.factors == truth.factors
            @test s.n_samples == sobol.n_samples
            @test all(isfinite, s.S1) && all(isfinite, s.ST)

            # RMSE lands in the metric table, the indices in the Sobol table, one S1/ST per factor.
            name = SimulationStrategies.surrogate_name(K)
            metric_value = m -> only(filter(r -> r.kernel == name && r.metric == m, summary.fit_results_df)).value
            index_value = (idx, f) -> only(filter(r -> r.kernel == name && r.index == idx && r.factor == String(f), summary.sobol_df)).value
            @test metric_value(:RMSE) == error_metrics(evaluation).RMSE
            for (i, f) in enumerate(s.factors)
                @test index_value(:S1, f) == s.S1[i]
                @test index_value(:ST, f) == s.ST[i]
            end
        end
    end

    # The GP is fitted to the analytical power on a 4^3 grid; its surface should carry the
    # same ranking of the factors as the power function itself.
    gp_sobol = only(values(fit_and_evaluate(training_data, test_data, gp_config; sobol=sobol))).sobol
    @test sortperm(gp_sobol.ST) == sortperm(truth.ST)
end

@testset "a well-fitted surrogate reports the Sobol indices of the function it was fitted to" begin
    set_single_blas_thread!()

    # The same Sobol sample for the truth and every surrogate, so the comparison below is
    # a matter of the surrogates alone. Modest n_samples: the truth's own MC error is far
    # below the tolerances, and the GP predicts point by point.
    sizes = (4, 6)
    errors = map(sizes) do n_per_dim
        config = ttest_config(n_per_dim=n_per_dim:n_per_dim, n_test_points=20, DOEs=[:grid_even])
        training_data = only(values(build_training_data(config; y_function=power_t(:analytical))))
        test_data = build_test_data(config, config.n_test_points, power_t(:analytical))
        sobol = SobolConfig(config; n_samples=2^10)
        truth = compute_sobol_indices(power_true, sobol)

        gp_config = FitGPConfig(n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel])
        evaluation = only(values(fit_and_evaluate(training_data, test_data, gp_config; sobol=sobol)))
        s = evaluation.sobol

        # Same factors and the same sample settings as the truth -- the two are comparable.
        @test s.factors == truth.factors
        @test s.n_samples == truth.n_samples
        # The surrogate's surface has the structure of the power function: effect size
        # dominates, alpha is minor, and the interactions make S_T exceed S_1.
        @test sortperm(s.S1) == sortperm(truth.S1)
        @test sortperm(s.ST) == sortperm(truth.ST)
        @test all(s.ST .>= s.S1 .- 0.02)
        (rmse=error_metrics(evaluation).RMSE, sobol=maximum(abs.(vcat(s.S1 .- truth.S1, s.ST .- truth.ST))))
    end

    # On the 6^3 grid the GP is accurate enough for its indices to sit within 0.05 of the
    # truth, and both errors -- RMSE and the Sobol error -- shrink with the design.
    @test errors[end].sobol < 0.05
    @test errors[end].rmse < errors[1].rmse
    @test errors[end].sobol < errors[1].sobol
end
