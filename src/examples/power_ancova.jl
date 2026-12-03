"""
    PowerAncovaInput(G, n, δ², P, alpha)

One point of the ANCOVA power example ([`power_ancova`](@ref)): `G` equal groups of `n` each,
the effect size `δ²` (Cohen's f², not f: the variance of the adjusted group means over the
residual variance), `P` covariates, each costing one residual df, and the level `alpha` of the
F-test. With `P > 0` the analytical power averages over the random covariates.
"""
struct PowerAncovaInput <: SimulationInput
    G::Int
    n::Int
    δ²::Float64
    P::Int
    alpha::Float64
end

"""
    PowerAncovaOutput(power, reps)

The power at one design point: analytical, or estimated from `reps` Monte Carlo
replications (`nothing` for `:analytical`).
"""
struct PowerAncovaOutput <: SimulationOutput
    power::Float64
    reps::Union{Int,Nothing}     # Monte Carlo replications behind `power`, `nothing` when it reports no noise.
end

outcome(x::PowerAncovaOutput) = x.power

## Power is a proportion, so the closed-form Monte Carlo variance applies (see e.g. Siepe
## 2024): `power_noise_var` in power_t.jl, including its shrinkage at p̂ = 0 / 1.
outcome_noise_var(x::PowerAncovaOutput) =
    x.reps === nothing ? nothing : power_noise_var(x.power, x.reps)

outcome_reps(x::PowerAncovaOutput) = x.reps

## y-function factory -----------
## Mirrors `power_t` in power_t.jl: `calc_power_ancova*` is the raw math,
## `power_ancova` wraps it into the PowerAncovaInput -> PowerAncovaOutput y-function that
## build_training_data / build_test_data expect. Keep the two in step.

"""
    power_ancova(variant; n_reps=nothing, known_noise=true)

The y-function of the ANCOVA example, `PowerAncovaInput -> PowerAncovaOutput`: the
Beta-mixture noncentral-F power for `:analytical`, a Monte Carlo estimate from `n_reps`
replications for `:simulated`, recording its `reps` as the GP's known noise unless
`known_noise=false`.
"""
function power_ancova(variant::Symbol; n_reps::Union{Int,Nothing}=nothing, known_noise::Bool=true)
    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "power_ancova(:simulated) needs n_reps, e.g. power_ancova(:simulated; n_reps=1000)."))
        return (x::PowerAncovaInput; rng::AbstractRNG) ->
            PowerAncovaOutput(calc_power_ancova_simulated(n_reps, x.G, x.n, x.δ², x.P, x.alpha; rng=rng),
                              known_noise ? n_reps : nothing)
    end

    n_reps === nothing || throw(ArgumentError(
        "n_reps only applies to power_ancova(:simulated), not :$variant."))

    # rng is accepted but unused, so every y-function shares one signature.
    variant === :analytical && return (x::PowerAncovaInput; rng::Union{AbstractRNG,Nothing}=nothing) ->
        PowerAncovaOutput(calc_power_ancova(x.G, x.n, x.δ², x.P, x.alpha), nothing)

    throw(ArgumentError(
        "variant must be :analytical or :simulated, got :$variant (:jump and :hole are t-test only)."))
end

"""
    calc_power_ancova(n_per_group::Vector{Int}, δ², n_covars, α)
    calc_power_ancova(n_groups, n_per_group::Int, δ², n_covars, α)

The analytical power of the one-way ANCOVA F-test for the group effect, with effect size
`δ²` (see `PowerAncovaInput`). Without covariates it is the noncentral-F power; with
`n_covars > 0` that power is averaged over the Beta((v+1)/2, P/2) factor of the random
covariates, by `quadgk` (see `ancova_power_conditional`).
"""
function calc_power_ancova(n_per_group::Vector{Int}, δ²::Float64, n_covars::Int, α::Float64)
    power_conditional, Bdist = ancova_power_conditional(n_per_group, δ², n_covars, α)
    # Without covariates there is no Beta factor: b = 1.
    Bdist === nothing && return power_conditional(1.0)

    integrand(b) = power_conditional(b) * pdf(Bdist, b)
    return clamp(first(quadgk(integrand, 0.0, 1.0)), 0.0, 1.0)
end

function calc_power_ancova(n_groups::Int, n_per_group::Int, δ²::Float64, n_covars::Int, α::Float64)
    n_per_group = fill(n_per_group, n_groups)
    calc_power_ancova(n_per_group, δ², n_covars, α)
end

## Shieh (2020): the power conditional on the Beta factor b of the random covariates, and
## the distribution of b (`nothing` without covariates). `calc_power_ancova` integrates the
## two by quadgk; the tests also by Superpower's fixed-grid Simpson rule.
function ancova_power_conditional(n_per_group::Vector{Int}, δ²::Float64, n_covars::Int, α::Float64)
    P = n_covars
    G = length(n_per_group)
    N_T = sum(n_per_group)
    v = N_T - G - P

    df1 = G - 1
    df2 = v

    Fcrit = quantile(FDist(df1, df2), 1 - α)

    power_conditional(b) = ccdf(NoncentralF(df1, df2, N_T * δ² * b), Fcrit)

    Bdist = P == 0 ? nothing : Beta((v + 1) / 2, P / 2)
    return power_conditional, Bdist
end

## Monte Carlo power -----------
## The F-test adjusts for the covariates in both of its models, so its p-value depends neither on
## their effect on Y nor on their scale; the error variance only scales both RSS. The simulation
## therefore draws covariates without effect on Y and unit error variance.

"""
    calc_power_ancova_simulated(n_reps, G, n, δ², P, alpha; rng) -> Float64

The share of `n_reps` simulated datasets, `G` groups of `n` with `P` covariates, in which the
F-test for the group effect is significant at `alpha`.
"""
function calc_power_ancova_simulated(n_reps::Int, G::Int, n::Int, δ²::Float64, P::Int, alpha::Float64; rng::AbstractRNG)
    group = repeat(1:G, inner=n)
    μ = group_means(δ², G)
    significant = count(1:n_reps) do _
        covariates = reduce(vcat, [randn(rng, n, P) for _ in 1:G])   # group by group
        y = μ[group] .+ randn(rng, G * n)
        ancova_p_value(y, group, covariates) < alpha
    end
    return significant / n_reps
end

## Equally spaced group means with mean 0 and variance δ² (equal groups, unit error variance).
function group_means(δ²::Float64, G::Int)
    pattern = range(-(G - 1) / 2, (G - 1) / 2; length=G)
    return sqrt(δ² / mean(abs2, pattern)) .* pattern
end

## The p-value of the F-test for the group effect, adjusted for the covariates: one mean per group
## against one mean overall, both models with the covariates.
function ancova_p_value(y::Vector{Float64}, group::Vector{Int}, covariates::Matrix{Float64})
    N, G, P = length(y), maximum(group), size(covariates, 2)
    rss(X) = sum(abs2, y - X * (X \ y))
    rss_full = rss([group .== (1:G)' covariates])
    rss_reduced = rss([ones(N) covariates])
    df_num, df_den = G - 1, N - G - P
    F = ((rss_reduced - rss_full) / df_num) / (rss_full / df_den)
    return ccdf(FDist(df_num, df_den), F)
end
