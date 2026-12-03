"""
    SobolIndices

Sobol indices of one function over one box: `S1` and `ST` per factor (`factors`, in field
order), `S2` per pair (upper triangle `[i, j]`, `i < j`), and `n_samples`, the points per
Sobol matrix or the grid cells of the ANOVA. Built by [`compute_sobol_indices`](@ref) and
[`anova_sobol_indices`](@ref).
"""
struct SobolIndices
    factors::Vector{Symbol}
    S1::Vector{Float64}
    ST::Vector{Float64}
    S2::Matrix{Float64}
    n_samples::Int
end

"""
    DEFAULT_SOBOL_SAMPLES

The Sobol sample size of a `SobolConfig` unless it is given another: 2^14 points per Sobol
matrix.
"""
const DEFAULT_SOBOL_SAMPLES = 2^14

"""
    SobolConfig(config::StudyConfig; n_samples=DEFAULT_SOBOL_SAMPLES)

The Sobol indices a fit reports next to its errors: the box of `config` and the sample size of
[`compute_sobol_indices`](@ref). The seed is the config's Sobol stream (`rng_purpose(master_seed,
4)`), copied before every use, so every surrogate of a config is scored on the same Sobol sample.
"""
struct SobolConfig
    lower_bounds::SimulationInput
    upper_bounds::SimulationInput
    n_samples::Int
    seed::Xoshiro
end

SobolConfig(config::StudyConfig; n_samples::Int=DEFAULT_SOBOL_SAMPLES) =
    SobolConfig(config.lower_bounds, config.upper_bounds, n_samples, rng_purpose(config.master_seed, 4))

"""
    compute_sobol_indices(f, config::StudyConfig, n_sobol_samples, rng) -> SobolIndices
    compute_sobol_indices(f, lower_bounds, upper_bounds, n_sobol_samples, rng)
    compute_sobol_indices(f, sobol::SobolConfig)

Sobol indices of `f`, which maps a `Vector` of inputs to a `Vector{Float64}`, so that an
analytical function and a surrogate are interchangeable. Draws an Owen-scrambled Sobol sample
(`n_sobol_samples` a power of two, integer levels equally often) and evaluates `f` on
`n_sobol_samples * (2p + 2)` points. The estimators are Saltelli's (b) for `S1` and Jansen's for
`ST` (preregistration, "Performance Measures"), and Saltelli's (2002) for `S2`.
"""
compute_sobol_indices(f, config::StudyConfig, n_sobol_samples::Int, rng::AbstractRNG) =
    compute_sobol_indices(f, config.lower_bounds, config.upper_bounds, n_sobol_samples, rng)

compute_sobol_indices(f, sobol::SobolConfig) =
    compute_sobol_indices(f, sobol.lower_bounds, sobol.upper_bounds, sobol.n_samples, copy(sobol.seed))

function compute_sobol_indices(f, lower_bounds::SimulationInput, upper_bounds::SimulationInput,
                               n_sobol_samples::Int, rng::AbstractRNG)
    T = typeof(lower_bounds)
    p = fieldcount(T)

    # No uncertainty per estimate: every surrogate and the truth share this sample, so the
    # quasi-Monte Carlo error largely cancels in the comparisons.
    # One 2p-dimensional scrambled Sobol draw in the unit cube, split into the A and B matrices.
    sampler = SobolSample(R=OwenScramble(base=2, pad=32, rng=rng))
    AB = QuasiMonteCarlo.sample(n_sobol_samples, 2p, sampler)
    A, B = AB[1:p, :], AB[(p + 1):end, :]

    # gsa only recombines columns of A and B; g maps each p × n batch onto the inputs.
    g(U::AbstractMatrix) = f(inputs_from_unit_cube(permutedims(U), lower_bounds, upper_bounds))
    g(u::AbstractVector) = only(g(reshape(u, :, 1)))

    sobol_method = Sobol(order=[0, 1, 2])
    res = gsa(g, sobol_method, A, B; Ei_estimator=:Jansen1999, batch=true)

    return SobolIndices(
        collect(fieldnames(T)),
        vec(res.S1), vec(res.ST), Matrix{Float64}(res.S2),
        n_sobol_samples,
    )
end

"""
    anova_sobol_indices(inputs, y) -> SobolIndices

The η² of a full-factorial ANOVA of `y` on the balanced grid `inputs`, as Sobol indices: the
exact ones for the discrete uniform distribution on the grid levels (main effects `S1`,
two-way interactions `S2`, `ST = 1 - R²` of all other terms). Throws an `ArgumentError`
unless `inputs` is a balanced full grid.
"""
function anova_sobol_indices(inputs::AbstractVector{<:SimulationInput}, y::AbstractVector{<:Real})
    isempty(inputs) && throw(ArgumentError("inputs is empty"))
    T = typeof(first(inputs))   # the vector's eltype may be the abstract SimulationInput
    factors = collect(fieldnames(T))
    df = DataFrame(:y => Float64.(y))
    for f in factors
        df[!, f] = getfield.(inputs, f)
    end
    n_levels = [length(unique(df[!, f])) for f in factors]
    prod(n_levels) == nrow(df) == nrow(unique(df, factors)) || throw(ArgumentError(
        "inputs are not a balanced full grid (levels per factor: $n_levels, rows: $(nrow(df)))"))

    p = length(factors)
    S1 = [_grid_r2(df, [f]) for f in factors]
    ST = [1 - _grid_r2(df, setdiff(factors, [f])) for f in factors]
    S2 = zeros(p, p)
    for i in 1:p, j in (i + 1):p
        S2[i, j] = _grid_r2(df, [factors[i], factors[j]]) - S1[i] - S1[j]
    end
    return SobolIndices(factors, S1, ST, S2, nrow(df))
end

# R² of the saturated categorical model in `factors` (all their main effects and
# interactions). On a balanced grid its fitted values are the cell means over `factors`, so
# R² is the variance of those cell means over the total variance -- no model matrix needed
# (balanced, so the type of sum of squares does not matter either).
function _grid_r2(df::DataFrame, factors::AbstractVector{Symbol})
    isempty(factors) && return 0.0
    cell_means = combine(groupby(df, factors), :y => mean => :m).m
    return var(cell_means; corrected=false) / var(df.y; corrected=false)
end
