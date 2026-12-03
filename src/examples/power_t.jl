"""
    PowerTInput(d, n, alpha)

One design point of the t-test example: the effect size `d` (Cohen's d), the per-group
sample size `n`, and the significance level `alpha` of a one-sided two-sample t-test.
"""
struct PowerTInput <: SimulationInput
    d::Float64
    n::Int
    alpha::Float64
end

"""
    PowerTInput4(d, n, alpha, irrelevant)

PowerTInput plus one irrelevant factor, for the "four factors, one irrelevant" design.
`power_t`'s y-functions ignore it, but the surrogate sees it and has to learn to ignore
it too.
"""
struct PowerTInput4 <: SimulationInput
    d::Float64
    n::Int
    alpha::Float64
    irrelevant::Float64
end

# Both input types carry d, n and alpha -- all a power function reads -- so power_t's
# y-functions take either.
const PowerTInputs = Union{PowerTInput,PowerTInput4}

"""
    PowerTOutput(power, reps)

The power at one design point: analytical, or estimated from `reps` Monte Carlo
replications (`nothing` when it reports no noise).
"""
struct PowerTOutput <: SimulationOutput
    power::Float64
    # Monte Carlo replications behind `power`, or `nothing` when it reports no noise: the
    # deterministic variants (:analytical/:jump/:hole), and :simulated with known_noise=false.
    # The rep count is stored rather than the MCSE itself: for a proportion the two
    # are equivalent (see `power_noise_var`), but reps also says what the point cost,
    # and it leaves the choice of variance estimator to fit time instead of freezing
    # it into the saved training data.
    reps::Union{Int,Nothing}
end

outcome(x::PowerTOutput) = x.power

# Monte Carlo variance p(1-p)/R of a simulated power p̂ over R = `reps` replications, with
# p(1-p) replaced by its posterior mean under a Jeffreys Beta(1/2, 1/2) prior (p̃: posterior
# mean of p): the plug-in p̂(1-p̂) is 0 at p̂ = 0 or 1 and would make the GP interpolate there.
# p comes from the replications only, never from the analytical power. The divisor stays R:
# the pseudo-counts are a prior, not replications.
# Jeffreys (1946), doi:10.1098/rspa.1946.0056; Brown, Cai & DasGupta (2001), doi:10.1214/ss/1009213286.
function power_noise_var(power::Float64, reps::Int)
    p̃ = (power * reps + 0.5) / (reps + 1)
    return p̃ * (1 - p̃) * (reps + 1) / (reps * (reps + 2))
end

## The Monte Carlo variance ON `outcome`, i.e. what a known-noise GP wants on its
## diagonal. `nothing` for the deterministic variants, which makes `known_noise_var`
## report none for the whole design and keeps the fit homoscedastic.
outcome_noise_var(x::PowerTOutput) =
    x.reps === nothing ? nothing : power_noise_var(x.power, x.reps)

function one_sided_t_test(sample_1::Vector{Float64}, sample_2::Vector{Float64})

    n1 = length(sample_1)
    n2 = length(sample_2)

    ν = n1 + n2 - 2

    # Student's t-test, with the pooled sd (Welch's t-test would divide each group's
    # variance by its own size instead).
    s_p = sqrt(((n1 - 1) * var(sample_1) + (n2 - 1) * var(sample_2)) / ν)

    t = (mean(sample_1) - mean(sample_2)) / (s_p * sqrt(1 / n1 + 1 / n2))
    p = 1 - cdf(TDist(ν), t)  # one-sided
    return (t=t, p=p)

end

"""
    calc_power_t(d, n1, n2, alpha) -> Float64

The analytical power of the one-sided two-sample t-test with equal variances: the
probability that t exceeds the critical value under H1.
"""
function calc_power_t(d::Float64, n1::Int, n2::Int, alpha::Float64)

    # Degrees of freedom
    ν = n1 + n2 - 2

    # Noncentrality parameter: under H1, t follows a noncentral t-distribution (sigma is
    # estimated).
    δ = d / sqrt((1 / n1 + 1 / n2))

    # Critical value under H0 (no noncentrality).
    tcrit = quantile(TDist(ν), 1 - alpha)
    # Power = P(t > tcrit | H1) = 1 - the noncentral t's cdf at tcrit.
    F = x -> cdf(NoncentralT(ν, δ), x)

    return 1 - F(tcrit)
end

"""
    calc_power_t_jump(d, n1, n2, alpha) -> Float64

`calc_power_t` with a discontinuity: power drops to 0.01·d wherever d < 0.5 and
alpha < 0.05. A deterministic test surface with a hard edge.
"""
function calc_power_t_jump(d::Float64, n1::Int, n2::Int, alpha::Float64)

    if d < 0.5 && alpha < 0.05
        return 0.01 * d
    end

    return calc_power_t(d, n1, n2, alpha)
end


# Smooth "natural" dent: Gaussian-shaped attenuation (no hard boundary).
# Returns ~1 at center, decays smoothly to 0 as you move away.
@inline function hole_gaussian(n::Real, d::Real; n0=240.0, d0=0.6, wn=90.0, wd=0.18)
    rn = (n - n0) / wn
    rd = (d - d0) / wd
    return exp(-0.5 * (rn^2 + rd^2))
end

"""
    calc_power_t_hole(d, n1, n2, alpha) -> Float64

`calc_power_t` with a smooth Gaussian hole (`hole_gaussian`), `hole_depth` deep, plus a
dent of up to `dent_amp` for 0.01 < alpha < 0.05 and 0.1 < d < 0.8. A deterministic
test surface with local structure but no hard edge.
"""
function calc_power_t_hole(d::Float64, n1::Int, n2::Int, alpha::Float64)
    hole_depth = 0.4
    dent_amp = 0.3

    p0 = calc_power_t(d, n1, n2, alpha)

    # --- Gaussian-shaped attenuation ("hole") ---
    h = hole_gaussian(n1, d)

    # Broad smooth attenuation
    p = p0 * (1 - hole_depth * h)

    # --- additional (alpha, d)-dependent dent ---
    if 0.01 < alpha < 0.05 && 0.1 < d < 0.8
        # alpha weight: 1 at 0.01 → 0 at 0.05
        w_alpha = (0.05 - alpha) / 0.04

        # d weight: 1 at d=0.2 → 0 at d=0.8
        w_d = 1.0 - clamp((d - 0.2) / 0.6, 0.0, 1.0)

        p -= dent_amp * w_alpha * w_d
    end

    return clamp(p, 0.0, 1.0)
end

function calc_power_t_simulated(
    d::Float64,
    n1::Int,
    n2::Int,
    alpha::Float64,
    n_reps::Int;
    rng::AbstractRNG=Random.default_rng()
)::Float64

    σ = 1.0
    count_sig = 0

    for r in 1:n_reps
        sample_1 = rand(rng, Normal(0, σ), n1)
        sample_2 = rand(rng, Normal(-d * σ, σ), n2)   # Cohen's d, same variance in both groups
        p = one_sided_t_test(sample_1, sample_2).p
        count_sig += (p < alpha)
    end

    return count_sig / n_reps
end

## y-function factory -----------
## The `calc_power_t*` functions above are the raw math (scalars in, Float64 out).
## `power_t` wraps one of them into the y-function that build_training_data /
## build_test_data expect: PowerTInput in, PowerTOutput out. Its ANCOVA twin is
## `power_ancova` in power_ancova.jl -- keep the two signatures in step.

# Reps needed to hit `target_mcse` at a point with true power `p`, from the
# closed-form MCSE of an empirical proportion: MCSE = sqrt(p*(1-p)/(R-1)) =>
# R = p*(1-p)/MCSE^2 + 1.
calc_power_reps(target_mcse::Float64, min_reps::Int, p::Float64) =
    max(min_reps, ceil(Int, p * (1 - p) / target_mcse^2 + 1))

# Deterministic variants take rng only so every y-function has the same
# signature; build_training_data passes one unconditionally.
deterministic_power_t(kernel) =
    (x::PowerTInputs; rng::Union{AbstractRNG,Nothing}=nothing) ->
        PowerTOutput(kernel(x.d, x.n, x.n, x.alpha), nothing)

"""
    power_t(variant; n_reps=nothing, known_noise=true, target_mcse=0.01, min_reps=2)

The y-function of the t-test example, `PowerTInput -> PowerTOutput` (a `PowerTInput4`'s
`irrelevant` is ignored): the noncentral-t power for `:analytical`, with a jump or a dent for
`:jump` and `:hole`, a Monte Carlo estimate from `n_reps` replications for `:simulated`, and for
`:adaptive` one whose replications (at least `min_reps`) hit `target_mcse` at each point's
analytical power. The Monte Carlo variants record their `reps`, the GP's known noise, unless
`known_noise=false`: then `:simulated` records none, and the GP fits a nugget alone.
"""
function power_t(variant::Symbol; n_reps::Union{Int,Nothing}=nothing, known_noise::Bool=true,
                 target_mcse::Float64=0.01, min_reps::Int=2)
    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "power_t(:simulated) needs n_reps, e.g. power_t(:simulated; n_reps=1000)."))
        return (x::PowerTInputs; rng::AbstractRNG) ->
            PowerTOutput(calc_power_t_simulated(x.d, x.n, x.n, x.alpha, n_reps; rng=rng),
                         known_noise ? n_reps : nothing)
    end

    n_reps === nothing || throw(ArgumentError(
        "n_reps only applies to power_t(:simulated), not :$variant."))

    variant === :analytical && return deterministic_power_t(calc_power_t)
    variant === :jump && return deterministic_power_t(calc_power_t_jump)
    variant === :hole && return deterministic_power_t(calc_power_t_hole)

    if variant === :adaptive
        return (x::PowerTInputs; rng::AbstractRNG) -> begin
            p = calc_power_t(x.d, x.n, x.n, x.alpha)
            reps = calc_power_reps(target_mcse, min_reps, p)
            PowerTOutput(calc_power_t_simulated(x.d, x.n, x.n, x.alpha, reps; rng=rng), reps)
        end
    end

    throw(ArgumentError("variant must be one of (:analytical, :simulated, :jump, :hole, :adaptive), got :$variant."))
end

outcome_reps(x::PowerTOutput) = x.reps
