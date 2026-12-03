"""
The DOEs a StudyConfig can list.
`:grid_even` places the factor levels at equal intervals, `:grid_uneven` draws the interior levels
uniformly (endpoints always included). `:random` and `:lhs` draw as many points as the
grid of the same `n_per_dim` has.
"""
const DOE_TYPES = (:grid_even, :grid_uneven, :random, :lhs)

"""
    build_doe(DOE_type, rng, lower_bounds, upper_bounds, n_per_dim) -> Vector{T}

Generate the specified DOE of type in `DOE_TYPES` within the specified bounds.
The number of points is `n_per_dim^p`, where `p` is the number of fields in the input type `T`.
Integer fields of `T` take integer values: the grids place their levels on integers, and
`:random`/`:lhs` draw every integer level equally often (see `inputs_from_unit_cube`).
"""
function build_doe(DOE_type::Symbol, rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_per_dim::Int) where T<:SimulationInput
    if DOE_type == :grid_even
        return build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=true)
    elseif DOE_type == :grid_uneven
        return build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=false)
    elseif DOE_type == :random
        return build_random_doe(rng, lower_bounds, upper_bounds, n_per_dim^fieldcount(T))
    else   # :lhs, the last of DOE_TYPES: StudyConfig rejects any other name
        return build_lhs_doe(rng, lower_bounds, upper_bounds, n_per_dim^fieldcount(T))
    end
end

## Input-space helpers, shared with sensitivity.jl -----------

## Parameter box, built from the bounds: turns the Inputs into a pair of Float64 vectors.
function box(lower_bounds::T, upper_bounds::T) where {T<:SimulationInput}
    lb = [float(getfield(lower_bounds, i)) for i in 1:fieldcount(T)]
    ub = [float(getfield(upper_bounds, i)) for i in 1:fieldcount(T)]
    return lb, ub
end

## The indices of T's integer fields (e.g. a sample size n).
integer_fields(::Type{T}) where {T<:SimulationInput} = findall(i -> fieldtype(T, i) <: Integer, 1:fieldcount(T))


## Build the SimulationInput from design point values.
## Values are converted to the field type of the respective SimulationInput.
convert_field(::Type{F}, v) where {F<:Integer} = round(F, v)
convert_field(::Type{F}, v) where {F}          = convert(F, v)

to_input(::Type{T}, values) where {T<:SimulationInput} =
    T(map(convert_field, fieldtypes(T), Tuple(values))...)

inputs_from_matrix(::Type{T}, X::AbstractMatrix) where {T<:SimulationInput} =
    [to_input(T, row) for row in eachrow(X)]


## The levels of an integer factor on an uneven grid: both endpoints plus `n_per_dim - 2` distinct
## integers drawn in between, without replacement, so that no grid point repeats.
function _integer_grid_levels(rng::Random.AbstractRNG, lo::Integer, up::Integer, n_per_dim::Int)
    interior = (lo + 1):(up - 1)
    picked = interior[randperm(rng, length(interior))[1:(n_per_dim - 2)]]
    return [lo; sort(picked); up]
end

"""
    build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=true) -> Vector{T}

The full factorial grid of `n_per_dim` levels per factor, endpoints included. With
`even_spacing=false` the interior levels are drawn uniformly (for integer fields:
without replacement).
"""
function build_grid_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_per_dim::Int; even_spacing::Bool=true) where T<:SimulationInput
    p = fieldcount(T)

    lb, ub = box(lower_bounds, upper_bounds)
    coords = Vector{Vector{Float64}}(undef, p)

    for i in 1:p
        lo, up = lb[i], ub[i]

        if even_spacing
            coords[i] = collect(range(lo, up; length = n_per_dim))
        elseif fieldtype(T, i) <: Integer
            coords[i] = Float64.(_integer_grid_levels(rng, Int(lo), Int(up), n_per_dim))
        else
            interior = lo .+ (up - lo) .* rand(rng, n_per_dim - 2)
            coords[i] = [lo; sort(interior); up]
        end
    end

    # Grid coordinates are Float64; to_input rounds integer fields (e.g. CorrelationInput's
    # `n::Int`) back onto integers. Even levels are at least 1 apart (`check_design`), so
    # rounding cannot create duplicates.
    return vec([to_input(T, point) for point in Iterators.product(coords...)])
end

"""
    build_random_doe(rng, lower_bounds, upper_bounds, n_total) -> Vector{T}

`n_total` points drawn uniformly over the box. On an integer field, every integer level,
bounds included, is drawn equally often.
"""
function build_random_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_total::Int) where T<:SimulationInput
    U = rand(rng, n_total, fieldcount(T))
    return inputs_from_unit_cube(U, lower_bounds, upper_bounds)
end

"""
    build_lhs_doe(rng, lower_bounds, upper_bounds, n_total) -> Vector{T}

`build_random_doe`, but the points come from a Latin hypercube
(`QuasiMonteCarlo.LatinHypercubeSample`): each column is a random permutation of the
`n_total` stratum midpoints, so points sit at the centre of their stratum (no jitter).
"""
function build_lhs_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_total::Int) where T<:SimulationInput
    U = permutedims(QuasiMonteCarlo.sample(n_total, fieldcount(T), LatinHypercubeSample(rng)))
    return inputs_from_unit_cube(U, lower_bounds, upper_bounds)
end

# `U` is an n × p matrix of points in the unit cube [0, 1]^p. Continuous columns are scaled
# onto the box. An integer column with m levels splits [0, 1) into m equal bins, one per
# integer (bounds included), so every level is drawn equally often. Shared with
# compute_sobol_indices.

function inputs_from_unit_cube(U::AbstractMatrix, lower_bounds::T, upper_bounds::T) where T<:SimulationInput
    lb, ub = box(lower_bounds, upper_bounds)
    X = (ub .- lb)' .* U .+ lb' ## bring onto original scale.

    ## Correct rescaling for integers, so each level stays equally likely.
    for j in integer_fields(T)
        m = ub[j] - lb[j] + 1 ## possible integer levels.
        # `min` only matters if u == 1, in which case flooring would give m, which is out of bounds.
        X[:, j] .= lb[j] .+ min.(floor.(m .* U[:, j]), m - 1) ## puts the integers in the correctly ranged bin, then shifts that bin over to the correct lb.
    end
    return inputs_from_matrix(T, X)
end
