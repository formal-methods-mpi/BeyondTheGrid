"""
    SobolGInput(x1, x2, x3, x4, x5, x6, x7)

One point in the unit cube `[0, 1]^7`, the input of Sobol's g* function
([`sobol_g_star`](@ref)). The inputs carry no meaning: how much each one drives the output is
set by the coefficients `a`. Seven is the largest number of varied factors Siepe et al.
(2024) found (preregistration, "The G* Function").
"""
struct SobolGInput <: SimulationInput
    x1::Float64
    x2::Float64
    x3::Float64
    x4::Float64
    x5::Float64
    x6::Float64
    x7::Float64
end

"""The number of inputs of the Sobol example (7)."""
const SOBOL_G_DIM = fieldcount(SobolGInput)
"""The lower corner of the Sobol example's parameter box, the unit cube."""
const SOBOL_G_LOWER = SobolGInput(zeros(SOBOL_G_DIM)...)
"""The upper corner of the Sobol example's parameter box, the unit cube."""
const SOBOL_G_UPPER = SobolGInput(ones(SOBOL_G_DIM)...)

"""
    SobolGOutput(g, reps, rep_var)

g* at one [`SobolGInput`](@ref): the exact value for `:analytical`, or for `:simulated` the
mean of `reps` noisy replications with their sample variance `rep_var` (`nothing` for
`:analytical`, and for `:simulated` with `known_noise=false`).
The noise variance is estimated from the replications, not taken from the known τ, as a real
study would have to (preregistration, "The G* Function").
"""
struct SobolGOutput <: SimulationOutput
    g::Float64
    reps::Union{Int,Nothing}
    rep_var::Union{Float64,Nothing}
end

outcome(x::SobolGOutput) = x.g

## Estimated Monte Carlo variance ON `outcome`, i.e. what a known-noise GP wants on
## its diagonal; `nothing` for :analytical keeps the fit homoscedastic.
outcome_noise_var(x::SobolGOutput) =
    x.reps === nothing ? nothing : x.rep_var / x.reps

outcome_reps(x::SobolGOutput) = x.reps

## Curvature and coefficient presets -----------
"""
The curvature α of every factor. α bends the arms of each factor's V: α < 1 sharpens the
vertex into a cusp, α = 1 is the classic kink, α > 1 rounds it off (α = 2 is a smooth
parabola). One common value for every factor and every design of the Sobol example: α
also weights a factor (`Vᵢ = αᵢ² / ((1 + 2αᵢ)(1 + aᵢ)²)`), so mixing curvatures would
blur the reading of `a` as the importance profile. α = 1.5 keeps the V of the g-function
but rounds its vertex (the kink at the wrap-around point x = 1 − δ remains), and raises
the interaction share over the classic α = 1. A vector, so it can be passed straight to
the functions.
"""
const SOBOL_G_ALPHA = fill(1.5, SOBOL_G_DIM)

"""
The four importance profiles `a`, one preregistered design each (see
`slurm/julia_scripts/examples/SobolExample.jl`). `a_i = 0` is a fully
active input and `a_i = 99` an inert one; the analytic Sobol indices
(`sobol_g_star_indices`) follow from `a` and `α` alone. The four cover the range from
"one input dominates, almost additive" to "every input matters, mostly through
interactions", ordered by the first-order share ΣS₁ (given for α = `SOBOL_G_ALPHA`).
"""
const SOBOL_G_A_PRESETS = (
    one_dominant=[0.0, 2.0, 9.0, 9.0, 99.0, 99.0, 99.0],
    graded=[(i - 1) / 2 for i in 1:SOBOL_G_DIM],
    four_equal=[0.0, 0.0, 0.0, 0.0, 9.0, 99.0, 99.0],
    all_equal=zeros(SOBOL_G_DIM),
)

"""
    sobol_g_star_shift(rng)

Draw the shift `δ` of [`sobol_g_star`](@ref), one `Uniform(0, 1)` value per input (Saltelli
et al. 2010); draw it once per study and keep it with the config. Without it, an odd-levelled
grid has a level on the vertex of every V, the points that pin a factor down.
"""
sobol_g_star_shift(rng::AbstractRNG) = rand(rng, SOBOL_G_DIM)

## Sobol's g* function -----------

"""
    calc_sobol_g_star(x, a, δ, α)

Sobol's g* function (Saltelli et al. 2010, section 6) at `x ∈ [0, 1]^d`,
`∏ᵢ ((1 + αᵢ) |2 frac(xᵢ + δᵢ) − 1|^αᵢ + aᵢ) / (1 + aᵢ)`: `δ` slides each V along its axis
and `α` bends its arms. Its mean is 1 for every choice of parameters. `x` is a
`SobolGInput` or any vector of length `d`, like `a`, `δ` and `α`.
"""
function calc_sobol_g_star(x::AbstractVector{<:Real}, a::AbstractVector{<:Real}, δ::AbstractVector{<:Real}, α::AbstractVector{<:Real})
    d = length(x)
    length(a) == length(δ) == length(α) == d || throw(ArgumentError(
        "calc_sobol_g_star needs a, δ and α of the same length as x ($d), got $(length(a)), $(length(δ)), $(length(α))."))
    g = 1.0
    for i in 1:d
        u = x[i] + δ[i]
        u -= floor(u)
        g *= ((1 + α[i]) * abs(2u - 1)^α[i] + a[i]) / (1 + a[i])
    end
    return g
end

calc_sobol_g_star(x::SobolGInput, a, δ, α) = calc_sobol_g_star(SVector(ntuple(i -> getfield(x, i), SOBOL_G_DIM)), a, δ, α)

"""
    sobol_g_star_indices(a, α=ones(length(a)))

The analytic variance decomposition of [`calc_sobol_g_star`](@ref) as `(V, S1, ST)`, from
`Vᵢ = αᵢ² / ((1 + 2αᵢ)(1 + aᵢ)²)` and `V = ∏(1 + Vᵢ) − 1`. The shift `δ` does not enter.
These are exactly the indices of the outcome the surrogates are trained on.
"""
function sobol_g_star_indices(a::AbstractVector{<:Real}, α::AbstractVector{<:Real}=ones(length(a)))
    length(a) == length(α) || throw(ArgumentError("a and α must have the same length."))
    Vi = α .^ 2 ./ ((1 .+ 2α) .* (1 .+ a) .^ 2)
    V = prod(1 .+ Vi) - 1
    S1 = Vi ./ V
    ST = [Vi[i] * prod(1 + Vi[j] for j in eachindex(Vi) if j != i; init=1.0) / V for i in eachindex(Vi)]
    return (V=V, S1=S1, ST=ST)
end

"""
    sobol_g_star_noise_sd(a, noise_ratio; α=ones(length(a)))

The noise SD per replication of the `:simulated` [`sobol_g_star`](@ref),
`τ = noise_ratio * sqrt(V)`, with `V` from [`sobol_g_star_indices`](@ref). The MCSE of a
target with `reps` replications is then `noise_ratio / sqrt(reps)` SDs of g* in every preset.
"""
function sobol_g_star_noise_sd(a::AbstractVector{<:Real}, noise_ratio::Real; α::AbstractVector{<:Real}=ones(length(a)))
    noise_ratio > 0 || throw(ArgumentError("noise_ratio must be positive, got $noise_ratio."))
    return noise_ratio * sqrt(sobol_g_star_indices(a, α).V)
end

## y-function factory -----------
## Mirrors `power_ancova`: `calc_sobol_g_star` is the raw math, `sobol_g_star` wraps
## it into the SobolGInput -> SobolGOutput y-function that build_training_data /
## build_test_data expect. The coefficients live in the closure, so one input type
## serves every preset.

"""
    sobol_g_star(variant; a, δ=zeros(7), α=ones(7), n_reps=nothing, noise_ratio=nothing, known_noise=true)

The y-function of the Sobol example, `SobolGInput -> SobolGOutput`, with the coefficients `a`
(`SOBOL_G_A_PRESETS`), the shift `δ` ([`sobol_g_star_shift`](@ref)) and the curvature `α`.
`:analytical` returns g* itself, `:simulated` the mean of `n_reps >= 2` replications with
i.i.d. `Normal(0, τ²)` noise, `τ` from [`sobol_g_star_noise_sd`](@ref) at `noise_ratio > 0`.
`known_noise=false` reports no noise, so the GP fits a nugget alone and `n_reps = 1` works.
"""
function sobol_g_star(variant::Symbol; a::AbstractVector{<:Real},
    δ::AbstractVector{<:Real}=zeros(SOBOL_G_DIM), α::AbstractVector{<:Real}=ones(SOBOL_G_DIM),
    n_reps::Union{Int,Nothing}=nothing, noise_ratio::Union{Real,Nothing}=nothing, known_noise::Bool=true)
    length(a) == length(δ) == length(α) == SOBOL_G_DIM || throw(ArgumentError(
        "a, δ and α must all have length $SOBOL_G_DIM, got $(length(a)), $(length(δ)), $(length(α))."))
    all(>=(0), a) || throw(ArgumentError("a must be non-negative (a_i = 0 active, a_i large inert)."))
    all(>(0), α) || throw(ArgumentError("α must be positive."))

    # Frozen copies, so later edits to the caller's vectors cannot change the y-function.
    a_ = SVector{SOBOL_G_DIM}(Float64.(a))
    δ_ = SVector{SOBOL_G_DIM}(Float64.(δ))
    α_ = SVector{SOBOL_G_DIM}(Float64.(α))

    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "sobol_g_star(:simulated) needs n_reps, e.g. sobol_g_star(:simulated; a=a, n_reps=10, noise_ratio=0.5)."))
        noise_ratio === nothing && throw(ArgumentError(
            "sobol_g_star(:simulated) needs noise_ratio, the per-replication noise sd in units of sqrt(V)."))
        n_reps >= (known_noise ? 2 : 1) || throw(ArgumentError(
            "n_reps must be at least 2 to estimate the Monte Carlo variance, got $n_reps."))
        τ = sobol_g_star_noise_sd(a_, noise_ratio; α=α_)
        return (x::SobolGInput; rng::AbstractRNG) -> begin
            g = calc_sobol_g_star(x, a_, δ_, α_)
            replications = g .+ τ .* randn(rng, n_reps)
            known_noise ? SobolGOutput(mean(replications), n_reps, var(replications)) :
                          SobolGOutput(mean(replications), nothing, nothing)
        end
    end

    n_reps === nothing && noise_ratio === nothing || throw(ArgumentError(
        "n_reps and noise_ratio only apply to sobol_g_star(:simulated), not :$variant."))

    # rng is accepted but unused, so every y-function shares one signature.
    variant === :analytical && return (x::SobolGInput; rng::Union{AbstractRNG,Nothing}=nothing) ->
        SobolGOutput(calc_sobol_g_star(x, a_, δ_, α_), nothing, nothing)

    throw(ArgumentError("variant must be :analytical or :simulated, got :$variant."))
end
