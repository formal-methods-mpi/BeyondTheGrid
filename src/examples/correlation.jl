"""
    CorrelationInput(true_cor, n, rel_per_item, df)

One point of the correlation example: the latent correlation `true_cor` the estimators are
scored against, the sample size `n`, the reliability `rel_per_item` of one item, and the
degrees of freedom `df` of the observed bivariate t. The `CORRELATION_TOTAL_ITEMS` items are
shared out over the `n` cases ([`spearman_brown_reliability`](@ref)), so a larger `n` means
a less reliable measurement. The model is in the preregistration, "Correlation Test Case".
"""
struct CorrelationInput <: SimulationInput
    true_cor::Float64
    n::Int
    rel_per_item::Float64
    df::Float64
end

"""
    CorrelationOutput(mse, mcse_mse)

What one [`CorrelationInput`](@ref) evaluates to: `mse`, the mean squared error of the
estimated correlations around `true_cor` over the replications (the value `outcome`
returns), and `mcse_mse`, its Monte Carlo standard error, whose square is the known noise
variance a heteroscedastic surrogate receives (`nothing` with `known_noise=false`). Built by
[`correlation_mse`](@ref).
"""
struct CorrelationOutput <: SimulationOutput
    mse::Float64
    mcse_mse::Union{Float64,Nothing}
end

outcome(x::CorrelationOutput) = x.mse

## mcse_mse is the Monte Carlo standard error OF the mse, so its square is the variance of
## the Monte Carlo error on `outcome` -- exactly what a known-noise GP wants on its diagonal.
outcome_noise_var(x::CorrelationOutput) = x.mcse_mse === nothing ? nothing : x.mcse_mse^2

"""
    CorrelationContrastOutput(delta, mcse_delta, mse_method, mse_baseline)

What [`correlation_mse`](@ref) with a `baseline` returns at one point: `delta =
mse_method - mse_baseline`, both estimators scored on the same draws, and the MCSE of
`delta` from the paired differences. `outcome` is `delta`, negative where the method beats
the baseline.
"""
struct CorrelationContrastOutput <: SimulationOutput
    delta::Float64
    mcse_delta::Union{Float64,Nothing}
    mse_method::Float64
    mse_baseline::Float64
end

outcome(x::CorrelationContrastOutput) = x.delta
outcome_noise_var(x::CorrelationContrastOutput) = x.mcse_delta === nothing ? nothing : x.mcse_delta^2

generate_latent(rng::AbstractRNG, n::Int, r::Float64) = (x=randn(rng, n); (x, r .* x .+ sqrt(1 - r^2) .* randn(rng, n)))

"""
    transform_gaussian_to_t(x_obs, y_obs, df, rng)

Scale mixture turning a Gaussian pair into a bivariate `t(df)`: one common factor
`c = sqrt(df / W)`, `W ~ Chisq(df)`, is drawn *per case* and applied to both
variables, so the pair keeps the correlation it had on the Gaussian scale. This is the
only place the mixture is applied: the latents from [`generate_latent`](@ref) are Gaussian.
"""
function transform_gaussian_to_t(x_obs::Vector{Float64}, y_obs::Vector{Float64}, df::Float64, rng::AbstractRNG)
    w = rand(rng, Chisq(df), length(x_obs))
    c = sqrt.(df ./ w)
    return (c .* x_obs, c .* y_obs)
end

## Rank correlations on the Pearson scale -------------------------------------

## Number of quadrature nodes the Spearman map starts from. 64 holds the error of
## `spearman_from_pearson` below ~1e-9 over the whole df range the study uses
## (2.1 to 50); beyond that `spearman_mixture_rule` refines on its own.
const SPEARMAN_MIXTURE_NODES = 64

"""
    spearman_mixture_density(v, df)

Density of the mixing variable `Ṽ` on `(0, 1)` of the Spearman map
[`spearman_from_pearson`](@ref), after Heinen & Valdesogo (2020, eqs. 1 and 3; the formula is
in the preregistration, "Correlation Test Case"). Normalised analytically.
"""
function spearman_mixture_density(v::Float64, df::Float64)
    z = 1 - v^2
    # The ₂F₁ goes through its Euler integral: its series loses all its digits at large df.
    # ∫₀¹ [u(1-u)/(1-zu)]^(ν-1) / (1-zu) du -- the Euler integral without its
    # Γ(2ν)/Γ(ν)² prefactor, which cancels against the one in the density. The
    # bracket peaks at u = 1/(1+v), where it is 1/(1+v)^2, and taking that peak
    # out of the exponent is what keeps the integrand from underflowing to zero
    # once ν is large: raised to ν-1 it is otherwise ~1e-1400 at ν = 1000.
    log_peak = -2 * (df - 1) * log1p(v)
    euler, _ = quadgk(0.0, 1.0; rtol=1e-10) do u
        one_minus_zu = 1 - z * u
        exp((df - 1) * (log(u) + log1p(-u) - log(one_minus_zu)) - log_peak) / one_minus_zu
    end
    log_const = log(2) + loggamma(1.5df) - 3 * loggamma(0.5df)
    return exp(log_const + (df - 1) * log(v) + (0.5df - 1) * log1p(-v^2) + log_peak + log(euler))
end

"""
    spearman_mixture_rule(df)

Support points `v` and weights `w` of `Ṽ`, so that `E[h(Ṽ)] ≈ sum(w .* h.(v))`. Starts from
`SPEARMAN_MIXTURE_NODES` nodes and doubles them until the rule reproduces `g_df(1) = 1`, which
holds exactly for every `df`: the mixture tightens like `1/sqrt(df)`.
"""
function spearman_mixture_rule(df::Float64)
    n_nodes = SPEARMAN_MIXTURE_NODES
    v, w = gauss_legendre_mixture_rule(df, n_nodes)
    while !isapprox(6 / pi * sum(w .* asin.(v)), 1.0; atol=1e-9)
        n_nodes *= 2
        n_nodes > 8192 && throw(ArgumentError(
            "the Spearman mixture at df = $df is too concentrated to discretise; use df = Inf for the Gaussian limit, which it matches to ~$(round(0.05 / df, sigdigits=1))."))
        v, w = gauss_legendre_mixture_rule(df, n_nodes)
    end
    return v, w
end

## Gauss-Legendre in `t = acos(v)`, which turns the `(1-v²)^(ν/2-1)` endpoint singularity of
## the density into `sin(t)^(ν-1)`. The renormalisation only corrects quadrature error.
function gauss_legendre_mixture_rule(df::Float64, n_nodes::Int)
    t, w_t = QuadGK.gauss(n_nodes, 0.0, pi / 2)
    v = cos.(t)
    w = w_t .* sin.(t) .* spearman_mixture_density.(v, df)
    return v, w ./ sum(w)
end

## Building a rule costs a quadrature per node, so it is done once per df and
## kept -- every replication of a design point shares the same df. The lock is
## for the threaded simulators; it is held only for the dictionary lookup.
const SPEARMAN_MIXTURE_RULES = Dict{Float64,Tuple{Vector{Float64},Vector{Float64}}}()
const SPEARMAN_MIXTURE_RULES_LOCK = ReentrantLock()

cached_spearman_mixture_rule(df::Float64) =
    lock(SPEARMAN_MIXTURE_RULES_LOCK) do
        get!(() -> spearman_mixture_rule(df), SPEARMAN_MIXTURE_RULES, df)
    end

"""
    spearman_from_pearson(rho, df)

The population Spearman correlation `g_df(rho) = (6/π) E[arcsin(rho Ṽ)]` of a bivariate
`t(df)` pair with Pearson correlation `rho`; `df = Inf` gives the Gaussian
`(6/π) arcsin(rho/2)`. Odd and increasing, with `g_df(±1) = ±1`;
[`transform_to_pearson_scale`](@ref) inverts it.
"""
function spearman_from_pearson(rho::Float64, df::Float64)
    isinf(df) && return 6 / pi * asin(rho / 2)
    return spearman_from_pearson(rho, cached_spearman_mixture_rule(df))
end

spearman_from_pearson(rho::Float64, (v, w)::NTuple{2,Vector{Float64}}) =
    6 / pi * sum(w[i] * asin(rho * v[i]) for i in eachindex(v))

"""
    transform_to_pearson_scale(type, rho_obs, df)

Put one estimate `rho_obs` of `type` (`:pearson`, `:spearman`, `:kendall`) on the Pearson
scale, so that all three are scored against the same quantity. Pearson passes through, Kendall
inverts `τ = (2/π) arcsin(ρ)` (Lindskog et al. 2003), Spearman inverts
[`spearman_from_pearson`](@ref) at the generating `df`. Estimates at `±1` map to `±1`, and
`NaN` stays `NaN`.
"""
function transform_to_pearson_scale(type::Symbol, rho_obs::Float64, df::Real)
    type === :pearson && return rho_obs
    type === :kendall && return sin(pi / 2 * rho_obs)
    type === :spearman && return pearson_from_spearman(rho_obs, Float64(df))
    throw(ArgumentError("type must be one of :pearson, :spearman, :kendall, got :$type."))
end

## `rule`: the mixture rule of `df`, if the caller already has it (`resolve_correlation_type`).
function pearson_from_spearman(rho_obs::Float64, df::Float64; rule=nothing)
    isnan(rho_obs) && return NaN
    df > 2 || throw(ArgumentError("the Pearson correlation of a bivariate t exists only for df > 2, got $df."))
    # g_df(±1) = ±1 exactly, whatever df and however the quadrature rounds.
    abs(rho_obs) >= 1 && return copysign(1.0, rho_obs)
    isinf(df) && return 2 * sin(pi * rho_obs / 6)

    # g is odd, so the bracket is symmetric; g(1) is 1 only up to quadrature
    # error, and comparing against the *computed* endpoint keeps the bracket
    # valid for estimates that fall inside that last ulp of slack.
    # A new name, not `rule` again: a reassigned variable is boxed in the closure below.
    mixture = rule === nothing ? cached_spearman_mixture_rule(df) : rule
    g_max = spearman_from_pearson(1.0, mixture)
    rho_obs >= g_max && return 1.0
    rho_obs <= -g_max && return -1.0

    return find_zero(rho -> spearman_from_pearson(rho, mixture) - rho_obs, (-1.0, 1.0), A42())
end

"""
    spearman_brown_reliability(n, total, r)

Reliability `q*r / (1 + (q-1)*r)` of a test of `q = total / n` items of reliability `r`: the
`total` items are shared out over the `n` cases, so reliability falls as `n` grows. `q` is not
rounded, which would put jumps into the response surface (preregistration, "Correlation Test Case").
"""
function spearman_brown_reliability(n, total, r)
    q = total / n  # continuous test length; items are never simulated, only the implied reliability
    reliability = (q * r) / (1 + (q - 1) * r)
    return reliability
end

"""
    simulate_correlation(x, rng, correlation_type, n_reps)

Draw `n_reps` replications of the design point `x` and estimate the correlation on each,
returning the vector of estimates. A named estimator (a key of
[`CORRELATION_FUNCTIONS`](@ref)) comes back on the Pearson scale, converted at `x.df`, so
the estimators are comparable; a bare function of two vectors is used as given.
"""
function simulate_correlation(x::CorrelationInput, rng::AbstractRNG, correlation_type::Union{Symbol,Function}, n_reps::Int)
    reliability = spearman_brown_reliability(x.n, CORRELATION_TOTAL_ITEMS, x.rel_per_item)
    estimate = resolve_correlation_type(correlation_type, x.df)

    draw() = begin
        # Latents on the Gaussian scale -- the t comes from the shared scale mixture below
        latent_x, latent_y = generate_latent(rng, x.n, x.true_cor)

        # Measurement error, also on the Gaussian scale
        x_obs = sqrt(reliability) .* latent_x .+ sqrt(1 - reliability) .* randn(rng, x.n)
        y_obs = sqrt(reliability) .* latent_y .+ sqrt(1 - reliability) .* randn(rng, x.n)

        ## estimate can be a function, needed for the MSE contrast: both estimators are then called on the same data. 
        estimate(transform_gaussian_to_t(x_obs, y_obs, x.df, rng)...)
    end

    return [draw() for _ in 1:n_reps]
end


## Use iterators
function mse_with_mcse(simulated_cor::Vector{Float64}, true_cor::Float64)
    n_sim = length(simulated_cor)
    se = (simulated_cor .- true_cor) .^ 2
    mse = sum(se) / n_sim
    sample_variance_square_error = sum((se .- mse) .^ 2) / (n_sim - 1)

    return CorrelationOutput(mse, sqrt(sample_variance_square_error / n_sim))
end

## The MCSE comes from the paired differences: both estimators see the same draws, so their
## squared errors are positively correlated and the separate MCSEs would overstate it.
## Calculated over multiple replications of the same desing point. 
function contrast_with_mcse(method::Vector{Float64}, baseline::Vector{Float64}, true_cor::Float64)
    se_method = (method .- true_cor) .^ 2
    se_baseline = (baseline .- true_cor) .^ 2
    diffs = se_method .- se_baseline
    return CorrelationContrastOutput(mean(diffs), std(diffs) / sqrt(length(diffs)),
        mean(se_method), mean(se_baseline))
end

## y-function factory -----------
"""
The item budget per latent variable (see `CorrelationInput`): the total number of
item responses shared out over the `n` cases.
"""
const CORRELATION_TOTAL_ITEMS = 1000

"""
The three estimators the study compares, under the names
[`transform_to_pearson_scale`](@ref) knows them by.
"""
const CORRELATION_FUNCTIONS = (pearson=cor, spearman=StatsBase.corspearman, kendall=StatsBase.corkendall)

## A named estimator is wrapped in the prereg's conversion at the input's df; a bare
## function is used as handed in, on its own scale (see `simulate_correlation`).
resolve_correlation_type(f::Function, ::Float64) = f
function resolve_correlation_type(name::Symbol, df::Float64)
    corr_fn = CORRELATION_FUNCTIONS[check_correlation_type(name)]
    name === :spearman && isfinite(df) ||
        return (x_obs, y_obs) -> transform_to_pearson_scale(name, corr_fn(x_obs, y_obs), df)
    # The Spearman rule is looked up once per design point (one df), not ~10 times per draw:
    # the lookup takes a lock all threads share, and they queued on it.
    rule = cached_spearman_mixture_rule(df)
    return (x_obs, y_obs) -> pearson_from_spearman(corr_fn(x_obs, y_obs), df; rule)
end

## Named separately so the y-function factory can reject a bad name when it is
## built, rather than at the first replication of the first design point.
check_correlation_type(f::Function) = f
check_correlation_type(name::Symbol) =
    haskey(CORRELATION_FUNCTIONS, name) ? name :
    throw(ArgumentError("correlation_type must be one of $(keys(CORRELATION_FUNCTIONS)), or a function of two vectors, got :$name."))

"""
    correlation_mse(variant; n_reps, correlation_type=:pearson, baseline=nothing, known_noise=true)

The y-function of the correlation example (`variant = :simulated` only): the MSE of the
`correlation_type` estimator over `n_reps` samples, with its MCSE, as a
[`CorrelationOutput`](@ref). `correlation_type` names one of `CORRELATION_FUNCTIONS` (put on
the Pearson scale) or is a function of two vectors. With a `baseline`, the MSE difference on
the same draws, as a [`CorrelationContrastOutput`](@ref). `known_noise=false` reports no
MCSE, so the GP fits a nugget alone and `n_reps = 1` works.
"""
function correlation_mse(variant::Symbol;
    n_reps::Union{Int,Nothing}=nothing,
    correlation_type::Union{Symbol,Function}=:pearson,
    baseline::Union{Symbol,Function,Nothing}=nothing,
    known_noise::Bool=true,
)
    variant === :simulated || throw(ArgumentError("variant must be :simulated, got :$variant."))
    n_reps === nothing && throw(ArgumentError(
        "correlation_mse(:simulated) needs n_reps, e.g. correlation_mse(:simulated; n_reps=1000)."))
    n_reps >= (known_noise ? 2 : 1) || throw(ArgumentError(
        "n_reps must be at least 2 to estimate the Monte Carlo variance, got $n_reps."))
    baseline === nothing || check_correlation_type(baseline)
    y_function = correlation_mse_variants((y=(correlation_type=check_correlation_type(correlation_type), baseline),); n_reps)
    known_noise && return (x::CorrelationInput; rng::AbstractRNG) -> y_function(x; rng).y
    return (x::CorrelationInput; rng::AbstractRNG) -> drop_mcse(y_function(x; rng).y)
end

## With one replication the MCSE is NaN; known_noise=false drops it.
drop_mcse(x::CorrelationOutput) = CorrelationOutput(x.mse, nothing)
drop_mcse(x::CorrelationContrastOutput) = CorrelationContrastOutput(x.delta, nothing, x.mse_method, x.mse_baseline)

"""
    correlation_mse_variants(variants; n_reps)

The y-function of several variants of [`correlation_mse`](@ref) at once. `variants` is a
NamedTuple of keyword sets, each with a `correlation_type` and, for a contrast, a `baseline`,
e.g. `(pearson=(correlation_type=:pearson,), kendall_vs_pearson=(correlation_type=:kendall,
baseline=:pearson))`. Each draw is scored once by every estimator the variants name, and the
y-function returns the variants' outputs as a NamedTuple under the same names.
"""
function correlation_mse_variants(variants::NamedTuple; n_reps::Int)
    estimators = unique(type for v in variants for type in (v.correlation_type, get(v, :baseline, nothing))
                        if type !== nothing)
    ## return y function for calculating the correlation from input. Is then used to build the data sets for the estimators once.
    return (x::CorrelationInput; rng::AbstractRNG) -> begin
        score_draw = Tuple(resolve_correlation_type(type, x.df) for type in estimators)
        ## Draw once: 
        estimates = simulate_correlation(x, rng, (x_obs, y_obs) -> map(f -> f(x_obs, y_obs), score_draw), n_reps)
        estimates_of(type) = getindex.(estimates, findfirst(==(type), estimators))
        ## Calculate correlation type on the drawn set, and build constrasts from that. 
        map(variants) do v
            baseline = get(v, :baseline, nothing)
            baseline === nothing ? mse_with_mcse(estimates_of(v.correlation_type), x.true_cor) :
                contrast_with_mcse(estimates_of(v.correlation_type), estimates_of(baseline), x.true_cor)
        end
    end
end
