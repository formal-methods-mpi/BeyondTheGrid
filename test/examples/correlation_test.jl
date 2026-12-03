using Test
using Random, Distributions, StatsBase, Statistics, DataFrames, QuadGK
using SimulationStrategies

using SimulationStrategies: mse_with_mcse, contrast_with_mcse, transform_gaussian_to_t, spearman_mixture_rule, pearson_from_spearman, CorrelationContrastOutput, outcome_noise_var
using SimulationStrategies: simulate_correlation, CORRELATION_FUNCTIONS, generate_latent, transform_to_pearson_scale, spearman_from_pearson

@testset "Spearman-Brown prophecy" begin
    @test isapprox(spearman_brown_reliability(10, 100, 0.1), 0.5263158; atol=1e-6) ## compared against R's emreliability::spearman_brown(10, 100, 0.1)

    ## Test length is continuous, not floored: reliability must be strictly
    ## monotone in n with no jumps at the integer boundaries of total/n.
    rels = [spearman_brown_reliability(n, 1000, 0.5) for n in 2:1000]
    @test all(diff(rels) .< 0)
    @test isapprox(spearman_brown_reliability(300, 1000, 0.5), (10 / 3 * 0.5) / (1 + (10 / 3 - 1) * 0.5))
    @test isapprox(spearman_brown_reliability(501, 1000, 0.5) / spearman_brown_reliability(500, 1000, 0.5), 1.0; atol=2e-3)
end

@testset "generate_latent draws a standardised Gaussian pair only" begin
    n, r = 200_000, 0.5
    x, y = generate_latent(Random.Xoshiro(7), n, r)

    @test length(x) == length(y) == n
    @test isapprox(var(x), 1.0; atol=0.01)      # unit variance is what makes the
    @test isapprox(var(y), 1.0; atol=0.01)      # measurement error land on `rel`
    @test isapprox(cor(x, y), r; atol=0.01)
end

@testset "transform_gaussian_to_t scales both variables with one common factor" begin
    rng = Random.Xoshiro(4)
    z_x, z_y = generate_latent(rng, 200_000, 0.6)
    t_x, t_y = transform_gaussian_to_t(z_x, z_y, 8.0, rng)

    @test t_x ./ z_x ≈ t_y ./ z_y                              # one factor, both variables
    @test isapprox(cor(t_x, t_y), cor(z_x, z_y); atol=0.0001)    # correlation survives the mixture
end

@testset "simulate_correlation recovers true_cor at large n (light tails, df = 30)" begin
    # rel_per_item=1.0 at n=100 out of 1000 items is a reliability of exactly 1,
    # so the observed correlation is unattenuated and must land on true_cor.
    s = CorrelationInput(0.8, 100, 1.0, 30.0)
    @test spearman_brown_reliability(s.n, 1000, s.rel_per_item) == 1.0
    @test isapprox(mean(simulate_correlation(s, Random.Xoshiro(1997), cor, 100_000)), 0.8; atol=0.01)
end

@testset "measurement error attenuates the observed correlation" begin
    # Both x and y are measured with reliability `rel`, so each drags the observed
    # correlation down by sqrt(rel): the expected observed value is rel * true_cor.
    s = CorrelationInput(0.8, 100, 0.1, 30.0)
    rel = spearman_brown_reliability(s.n, 1000, s.rel_per_item)

    @test rel < 1.0
    @test isapprox(mean(simulate_correlation(s, Random.Xoshiro(1997), cor, 50_000)), rel * s.true_cor; atol=0.01)
end

@testset "attenuation survives the scale mixture (TDist)" begin
    # Same claim as above, but on the t scale the DGM actually uses: because the
    # unreliability is introduced on the Gaussian scale *before* the common scale
    # factor, the observed Pearson correlation still centers on rel * true_cor.
    s = CorrelationInput(0.6, 50, 0.05, 8.0)
    rel = spearman_brown_reliability(s.n, 1000, s.rel_per_item)

    @test rel < 1.0
    @test isapprox(mean(simulate_correlation(s, Random.Xoshiro(7), cor, 20_000)),
        rel * s.true_cor; atol=0.01)
end

@testset "Spearman's mixing distribution" begin
    # The mixing variable Vtilde is what carries the degrees of freedom into the
    # Spearman map. Its density is only correct if it is normalised, and the
    # cleanest check on that is g_df(1) == 1: perfect monotone dependence is a
    # Spearman correlation of exactly 1, whatever the tails do, and that holds
    # only when the weights integrate the density to one.
    for df in (2.1, 3.0, 8.0, 50.0)
        @test isapprox(spearman_from_pearson(1.0, df), 1.0; atol=1e-7)
        @test isapprox(spearman_from_pearson(-1.0, df), -1.0; atol=1e-7)
    end

    # As df grows the mixture degenerates to the point mass at 1/2 that turns the
    # map into the Gaussian (6/pi)*asin(rho/2).
    e_v(df) = ((v, w) = spearman_mixture_rule(df); sum(w .* v))
    @test e_v(2.1) < e_v(8.0) < e_v(50.0) < 0.5
    @test isapprox(e_v(1000.0), 0.5; atol=1e-3)
end

@testset "spearman_from_pearson" begin
    # Closed form in the Gaussian limit, approached from below by large df.
    @test spearman_from_pearson(0.7, Inf) == 6 / pi * asin(0.35)
    @test isapprox(spearman_from_pearson(0.7, 500.0), 6 / pi * asin(0.35); atol=1e-3)

    # Odd and strictly increasing, so it can be inverted on the whole of [-1, 1].
    @test spearman_from_pearson(0.0, 3.0) == 0.0
    @test spearman_from_pearson(-0.4, 3.0) == -spearman_from_pearson(0.4, 3.0)
    @test issorted([spearman_from_pearson(rho, 3.0) for rho in -1:0.05:1])

    # Heavier tails push the rank correlation *down* relative to the Pearson value
    # it came from, so the same Spearman estimate stands for a larger Pearson one
    # the heavier the tails -- that is exactly the scale difference the
    # transformation exists to undo, and why it needs df at all.
    @test spearman_from_pearson(0.5, 3.0) < spearman_from_pearson(0.5, 50.0) < spearman_from_pearson(0.5, Inf)

    # Against the DGM itself: at n this large the sample Spearman correlation is
    # essentially its population value, so the map has to reproduce it. (n = 200
    # out of 1000 items and rel_per_item = 1.0 leaves the pair unattenuated, so
    # the observed Pearson correlation is true_cor.)
    for df in (3.0, 8.0)
        input = CorrelationInput(0.6, 200, 1.0, df)
        simulated = mean(simulate_correlation(input, Random.Xoshiro(11), StatsBase.corspearman, 4000))
        @test isapprox(simulated, spearman_from_pearson(0.6, df); atol=0.01)
    end
end

# Spearman's rho of a bivariate t straight from its definition, rho_S = 12 E[F(X)F(Y)] - 3,
# by quadrature over the bivariate t density. It shares no code and no derivation with the
# Heinen & Valdesogo mixture the package implements, so it is a reference rather than a
# reimplementation -- and it pins more digits than the paper's printed table would.
function spearman_by_definition(rho::Float64, df::Float64; rtol=1e-8)
    F(x) = cdf(TDist(df), x)
    s = sqrt(1 - rho^2)
    # Bivariate t density; at d = 2 the gamma prefactor collapses to 1/(2 pi sqrt(1-rho^2)).
    dens(x, y) = 1 / (2pi * s) * (1 + (x^2 - 2rho * x * y + y^2) / (df * s^2))^(-(df + 2) / 2)
    outer, _ = quadgk(-Inf, Inf; rtol=rtol) do x
        inner, _ = quadgk(y -> F(y) * dens(x, y), -Inf, Inf; rtol=rtol / 10)
        F(x) * inner
    end
    return 12 * outer - 3
end

@testset "spearman_from_pearson against Spearman's rho by definition" begin
    # First the reference itself, in the one case with a closed form: at this df the
    # bivariate t is Gaussian to well past the tolerance the comparisons below use.
    @test isapprox(spearman_by_definition(0.6, 1.0e6), 6 / pi * asin(0.3); atol=1e-6)

    # Then the map, over the df range of the design and the whole rho range. The two
    # routes agree to ~1e-10 or better; 1e-8 leaves room for the quadrature settings.
    for df in (2.1, 3.0, 8.0, 50.0), rho in (0.05, 0.3, 0.6, 0.9, 0.99)
        @test isapprox(spearman_from_pearson(rho, df), spearman_by_definition(rho, df); atol=1e-8)
    end
    @test isapprox(spearman_from_pearson(-0.6, 3.0), spearman_by_definition(-0.6, 3.0); atol=1e-8)
end

@testset "Heinen & Valdesogo (2020), Table 1" begin
    # Published rho_S for rho = 0.1:0.1:0.9, one column per df.
    table = (
        Inf => [0.096, 0.191, 0.288, 0.385, 0.483, 0.582, 0.683, 0.786, 0.891],
        2.0 => [0.089, 0.179, 0.270, 0.361, 0.455, 0.552, 0.651, 0.757, 0.870],
        4.0 => [0.092, 0.185, 0.279, 0.373, 0.469, 0.567, 0.668, 0.772, 0.882],
    )

    for (df, column) in table, (rho, published) in zip(0.1:0.1:0.9, column)
        @test isapprox(spearman_from_pearson(rho, df), published; atol=5e-4)
    end
end

@testset "transform_to_pearson_scale" begin
    # Pearson already is on the Pearson scale.
    @test transform_to_pearson_scale(:pearson, 0.42, 3.0) === 0.42

    # Kendall inverts tau = (2/pi)*asin(rho), which holds for any continuous
    # elliptical distribution and so does not depend on df.
    @test transform_to_pearson_scale(:kendall, 2 / pi * asin(0.42), 3.0) ≈ 0.42
    @test transform_to_pearson_scale(:kendall, 0.5, 3.0) == transform_to_pearson_scale(:kendall, 0.5, 50.0)

    # Spearman inverts g_df numerically; a round trip through both directions has
    # to come back to where it started, at every df in the design range.
    for df in (2.1, 3.0, 8.0, 50.0), rho in (-0.95, -0.3, 0.0, 0.25, 0.6, 0.99)
        @test isapprox(transform_to_pearson_scale(:spearman, spearman_from_pearson(rho, df), df), rho; atol=1e-8)
    end

    # A Spearman estimate always understates the Pearson correlation it came from,
    # and the correction is larger the heavier the tails.
    @test transform_to_pearson_scale(:spearman, 0.5, 3.0) > 0.5
    @test transform_to_pearson_scale(:spearman, 0.5, 3.0) > transform_to_pearson_scale(:spearman, 0.5, 50.0)
    @test isapprox(transform_to_pearson_scale(:spearman, 0.5, Inf), 2 * sin(pi * 0.5 / 6); atol=1e-12)

    # Estimates a sample can actually produce: corspearman returns exactly +-1
    # whenever the sample is perfectly monotone (always, at n = 2), and NaN when
    # there is no variance to rank.
    @test transform_to_pearson_scale(:spearman, 1.0, 3.0) == 1.0
    @test transform_to_pearson_scale(:spearman, -1.0, 3.0) == -1.0
    @test isnan(transform_to_pearson_scale(:spearman, NaN, 3.0))

    @test_throws ArgumentError transform_to_pearson_scale(:gamma, 0.5, 3.0)
    # The Pearson correlation of a bivariate t only exists for df > 2, so there is
    # nothing to transform onto below that.
    @test_throws ArgumentError transform_to_pearson_scale(:spearman, 0.5, 2.0)
end

@testset "transformed Spearman estimates land on the observed correlation" begin
    # The point of the whole exercise: put on the Pearson scale, the Spearman
    # estimator targets the same attenuated correlation rel*true_cor that Pearson
    # targets, so the two become comparable. Untransformed it does not.
    input = CorrelationInput(0.6, 100, 0.05, 3.0)
    attenuated = spearman_brown_reliability(input.n, 1000, input.rel_per_item) * input.true_cor

    raw = simulate_correlation(input, Random.Xoshiro(23), StatsBase.corspearman, 4000)
    rescaled = transform_to_pearson_scale.(:spearman, raw, input.df)

    @test !isapprox(mean(raw), attenuated; atol=0.02)
    @test isapprox(mean(rescaled), attenuated; atol=0.02)
end

@testset "mse_with_mcse matches the textbook formulas" begin
    ## Written out literally against the same samples, to check the implementation
    ## in CorrelationExample against.
    s = CorrelationInput(0.8, 100, 0.9, 3.0)
    n_sim = 1000
    simulated = simulate_correlation(s, Random.Xoshiro(1998), cor, n_sim)

    out = mse_with_mcse(simulated, s.true_cor)

    se = (simulated .- s.true_cor) .^ 2
    mse = sum(se) / n_sim
    variance = sum((se .- mse) .^ 2) / (n_sim - 1)

    @test out isa CorrelationOutput
    @test isapprox(out.mse, mse; rtol=1e-10)
    @test isapprox(out.mcse_mse, sqrt(variance / n_sim); rtol=1e-10)

    # The surrogate is fit against `outcome`, which for this example is the mse.
    @test outcome(out) == out.mse
end

@testset "TDist: the rank estimators beat Pearson at small n / low df" begin
    s = CorrelationInput(0.6, 50, 1.0, 3.0)
    n_rep = 2000
    rng = Random.Xoshiro(42)

    # Named estimators come back on the Pearson scale, so these three MSEs are
    # scored against the same true_cor and can be read against each other.
    mse(type) = mse_with_mcse(
        simulate_correlation(s, copy(rng), type, n_rep), s.true_cor).mse

    mse_pearson = mse(:pearson)
    mse_spearman = mse(:spearman)
    mse_kendall = mse(:kendall)

    @test mse_spearman < mse_pearson
    @test mse_kendall < mse_pearson
    # Not just marginally better: the ratio at n=50, df=3 is about 2x. It used to be
    # ~3x, when the scale mixture was applied twice (once inside generate_latent, once
    # after) and the observed tails were heavier than the t(3) the prereg specifies --
    # that flattered Spearman.
    @test mse_pearson > 1.5 * mse_spearman

    # Kendall is the case that makes the point: on its own scale tau estimates a
    # much smaller quantity, and scoring it against true_cor without the
    # conversion makes it look like the worst of the three rather than the best.
    @test mse(StatsBase.corkendall) > mse_pearson > mse_kendall
    # Pearson needs no conversion, so naming it and handing in `cor` agree exactly.
    @test mse(cor) == mse_pearson
end

@testset "correlation_mse(:simulated) has the y-function shape build_training_data expects" begin
    x = CorrelationInput(0.5, 40, 0.3, 5.0)
    n_sim = 200
    y_function = correlation_mse(:simulated; n_reps=n_sim)

    rng = Random.Xoshiro(3)
    out = y_function(x; rng=rng)

    @test out isa CorrelationOutput
    # The y-function advances the caller's rng, and the same starting stream gives the
    # same output.
    @test rng != Random.Xoshiro(3)
    @test outcome(y_function(x; rng=Random.Xoshiro(3))) == outcome(out)

    # The factory fixes correlation_type and n_sim and reads the distribution off
    # the input's own df field; replaying it by hand must give the same numbers.
    expected = mse_with_mcse(
        simulate_correlation(x, Random.Xoshiro(3), cor, n_sim), x.true_cor)
    @test outcome(out) == outcome(expected)

    # A named estimator is converted to the Pearson scale, a bare function is not,
    # so for Spearman the two deliberately disagree -- on the very same draws,
    # since both consume the rng identically.
    spearman_out = correlation_mse(:simulated; n_reps=n_sim, correlation_type=:spearman)(x; rng=Random.Xoshiro(3))
    @test outcome(spearman_out) != outcome(out)
    @test outcome(spearman_out) != outcome(
        correlation_mse(:simulated; n_reps=n_sim, correlation_type=StatsBase.corspearman)(x; rng=Random.Xoshiro(3)))

    # Pearson is its own conversion, so there the two forms do agree.
    @test outcome(out) == outcome(
        correlation_mse(:simulated; n_reps=n_sim, correlation_type=:pearson)(x; rng=Random.Xoshiro(3)))
end

@testset "correlation_mse with a baseline returns the paired contrast" begin
    x = CorrelationInput(0.6, 50, 1.0, 3.0)   # heavy tails: Spearman beats Pearson here
    n_sim = 2000
    y_function(; kwargs...) = correlation_mse(:simulated; n_reps=n_sim, kwargs...)
    simulate(; kwargs...) = y_function(; kwargs...)(x; rng=Random.Xoshiro(5))

    out = simulate(correlation_type=:spearman, baseline=:pearson)
    spearman, pearson = simulate(correlation_type=:spearman), simulate(correlation_type=:pearson)

    @test out isa CorrelationContrastOutput
    # Same rng, same draws as the single-estimator y-functions: the contrast is exactly the
    # difference of their MSEs, and negative where the method wins.
    @test out.mse_method ≈ spearman.mse
    @test out.mse_baseline ≈ pearson.mse
    @test outcome(out) ≈ spearman.mse - pearson.mse
    @test outcome(out) < 0
    @test out.mcse_delta < sqrt(spearman.mcse_mse^2 + pearson.mcse_mse^2)
    @test outcome_noise_var(out) == out.mcse_delta^2

    @test_throws ArgumentError correlation_mse(:simulated; n_reps=10, correlation_type=:spearman, baseline=:gamma)
end

@testset "correlation_mse_variants scores every variant on the same draws as correlation_mse" begin
    variants = (p=(correlation_type=:pearson,), sp=(correlation_type=:spearman, baseline=:pearson),
                kp=(correlation_type=:kendall, baseline=:pearson), ks=(correlation_type=:kendall, baseline=:spearman))
    y_function = correlation_mse_variants(variants; n_reps=200)
    x = CorrelationInput(0.6, 50, 0.3, 3.0)
    for x in (CorrelationInput(0.6, 50, 0.3, 3.0), CorrelationInput(0.1, 200, 0.05, 2.1))
        outputs = y_function(x; rng=Random.Xoshiro(7))
        @test keys(outputs) == keys(variants)
        for (name, kwargs) in pairs(variants)
            alone = correlation_mse(:simulated; n_reps=200, kwargs...)(x; rng=Random.Xoshiro(7))
            # Bit for bit: === also compares the floats' bits.
            @test typeof(outputs[name]) == typeof(alone)
            @test all(field -> getfield(outputs[name], field) === getfield(alone, field), fieldnames(typeof(alone)))
        end
    end
end

@testset "contrast_with_mcse matches the textbook formulas" begin
    method, baseline, true_cor = [0.5, 0.7, 0.4, 0.65], [0.3, 0.9, 0.5, 0.6], 0.6
    d = (method .- true_cor) .^ 2 .- (baseline .- true_cor) .^ 2
    out = contrast_with_mcse(method, baseline, true_cor)

    @test out.delta ≈ sum(d) / 4
    @test out.mcse_delta ≈ sqrt(sum((d .- sum(d) / 4) .^ 2) / 3 / 4)
    @test out.mse_method - out.mse_baseline ≈ out.delta
end

@testset "correlation_mse rejects bad variants and misplaced kwargs" begin
    @test_throws ArgumentError correlation_mse(:simulated)              # n_reps is required
    @test_throws ArgumentError correlation_mse(:simulated; n_reps=1)    # ... and at least 2 for the MCSE
    @test_throws ArgumentError correlation_mse(:adaptive; n_reps=100)   # ... and :simulated is the only variant
    @test_throws ArgumentError correlation_mse(:analytical; n_reps=100) # no closed form here
    @test_throws ArgumentError correlation_mse(:simulated; n_reps=10, correlation_type=:gamma)
    # ... but the three estimators of the prereg are all named, kendall included,
    # and a bad name is caught when the y-function is built, not at the first draw.
    @test all(t -> correlation_mse(:simulated; n_reps=10, correlation_type=t) isa Function, keys(CORRELATION_FUNCTIONS))
end

@testset "correlation_mse with known_noise=false reports no MCSE, also at one replication" begin
    x = CorrelationInput(0.5, 40, 0.3, 5.0)
    for kwargs in [(;), (correlation_type=:spearman, baseline=:pearson)]
        reported = correlation_mse(:simulated; n_reps=20, kwargs...)(x; rng=Random.Xoshiro(3))
        unreported = correlation_mse(:simulated; n_reps=20, known_noise=false, kwargs...)(x; rng=Random.Xoshiro(3))
        @test outcome(unreported) == outcome(reported)
        @test outcome_noise_var(unreported) === nothing
        single = correlation_mse(:simulated; n_reps=1, known_noise=false, kwargs...)(x; rng=Random.Xoshiro(3))
        @test isfinite(outcome(single)) && outcome_noise_var(single) === nothing
    end
end

correlation_config() = StudyConfig(
    lower_bounds=CorrelationInput(0.0, 10, 0.1, 2.0),
    upper_bounds=CorrelationInput(0.9, 100, 0.5, 20.0),
    n_per_dim=2:2,
    n_training_runs=1,
    n_emp=50,
    n_test_points=10,
    master_seed=99991112,
    DOEs=[:random],
    design_tag=:test,
)

@testset "build_training_data over CorrelationInput" begin
    config = correlation_config()
    y_function = correlation_mse(:simulated; n_reps=config.n_emp)

    training_data = build_training_data(config; y_function=y_function)
    td = training_data[(n_per_dim=2, DOE=:random, run=1)]

    # :random draws n_per_dim^(number of input fields) points
    @test length(td.X) == 2^fieldcount(CorrelationInput)
    @test length(td.Y) == length(td.X)

    # n is an Int field of CorrelationInput, so the DOE rounds it structurally
    # rather than the y-function having to round a design matrix column.
    @test all(x -> x.n isa Int && config.lower_bounds.n <= x.n <= config.upper_bounds.n, td.X)

    y = outcome.(td.Y)
    @test all(isfinite, y)
    @test all(>=(0), y)  # mse is non-negative by construction

    # This job is the only one in the config, so its stream is the y-purpose stream of
    # the master seed, unjumped: simulating the points in order from it reproduces the run.
    @test outcome.(y_function.(td.X; rng=rng_purpose(config.master_seed, 1))) == y
end

@testset "build_test_data over CorrelationInput" begin
    config = correlation_config()
    y_function = correlation_mse(:simulated; n_reps=config.n_emp)

    test_data = build_test_data(config, config.n_test_points, y_function)

    @test length(test_data.X) == config.n_test_points
    @test test_data.job.DOE == :test
    @test all(isfinite, outcome.(test_data.Y))

    # The DOE stream and the y streams are separate purposes: the design is the
    # one a deterministic y-function would have produced, and each y-value comes
    # off its own stream of purpose 3.
    @test test_data.job.dim_size == config.n_test_points

    rngs = SimulationStrategies.test_point_rngs(config.master_seed, config.n_test_points)
    @test outcome.(test_data.Y) == [outcome(y_function(x; rng=copy(rng))) for (x, rng) in zip(test_data.X, rngs)]
end

## Playground -----------------------------------------------------------------
## A scratch corner for trying estimators out by hand. `draw_dataset` hands back
## the observed pair itself rather than a correlation, so any function of two
## vectors can be run on the *same* data. It goes through the production
## `simulate_correlation`, so what comes out is exactly the DGM the study uses --
## `correlation_type` is just a function of (x, y), so a closure can capture the
## data on its way past instead of reducing it to a number.

function draw_dataset(input::CorrelationInput, rng::Random.AbstractRNG)
    data = Tuple{Vector{Float64},Vector{Float64}}[]
    capture(x, y) = (push!(data, (copy(x), copy(y))); 0.0)
    simulate_correlation(input, rng, capture, 1)
    return only(data)
end

@testset "playground: several estimators over many datasets" begin
    ## Change these numbers and rerun -- everything below follows from them.
    input = CorrelationInput(0.8, 30, 0.1, 2.1)   # true_cor, n, rel_per_item, df
    n_draws = 1000

    reliability = spearman_brown_reliability(input.n, 1000, input.rel_per_item)
    attenuated = reliability * input.true_cor   # what every estimator here is aiming at

    rng = Random.Xoshiro(2026)
    datasets = [draw_dataset(input, rng) for _ in 1:n_draws]

    over_datasets(f) = [f(x_obs, y_obs) for (x_obs, y_obs) in datasets]
    raw = (pearson=over_datasets(cor),
        spearman=over_datasets(StatsBase.corspearman),
        kendall=over_datasets(StatsBase.corkendall))

    draws = DataFrame(draw=1:n_draws,
        pearson_raw=raw.pearson,
        pearson_scaled=transform_to_pearson_scale.(:pearson, raw.pearson, input.df),
        spearman_raw=raw.spearman,
        spearman_scaled=transform_to_pearson_scale.(:spearman, raw.spearman, input.df),
        kendall_raw=raw.kendall,
        kendall_scaled=transform_to_pearson_scale.(:kendall, raw.kendall, input.df))

       describe_column(name, estimates, target) = (estimator=name, target=target,
        mean=mean(estimates), sd=std(estimates),
        bias=mean(estimates) - target, mse=mean((estimates .- target) .^ 2))

    summary_table = DataFrame([
        describe_column(:pearson_raw, draws.pearson_raw, attenuated),
        describe_column(:pearson_scaled, draws.pearson_scaled, attenuated),
        describe_column(:spearman_raw, draws.spearman_raw, spearman_from_pearson(attenuated, input.df)),
        describe_column(:spearman_scaled, draws.spearman_scaled, attenuated),
        describe_column(:kendall_raw, draws.kendall_raw, 2 / pi * asin(attenuated)),
        describe_column(:kendall_scaled, draws.kendall_scaled, attenuated),
    ])

   
    @test nrow(draws) == n_draws
    @test all(d -> length(d[1]) == length(d[2]) == input.n, datasets)
    @test all(d -> all(isfinite, d[1]) && all(isfinite, d[2]), datasets)
    @test all(e -> -1 <= e <= 1, Matrix(draws[:, Not(:draw)]))

    ## The MSE each estimator earns at this design point, over many replications.
    ## Same shape as the study's y-function. Naming the estimator is what makes
    ## these comparable *across* estimators and not just within one: raw rho_S and
    ## tau_K estimate population quantities on a different scale than rho_P, and
    ## would be scored against a true_cor they are not even aiming at. Hand in a
    ## bare function instead to see the untransformed numbers.
    mse(type; n_rep=2000, seed=2026) = mse_with_mcse(
        simulate_correlation(input, Random.Xoshiro(seed), type, n_rep),
        input.true_cor).mse

    mse_by_type = (pearson=mse(:pearson), spearman=mse(:spearman), kendall=mse(:kendall))

    @test all(>=(0), values(mse_by_type))
end
