## Training and test data built from a StudyConfig (study.jl), and the standardization
## every surrogate is fit on.

"""
    SimulationData(X, Y, job)

A training or test set: the input points `X`, the y-function's outputs `Y` at them, and
the job that drew them (a placeholder job for a test set).
"""
struct SimulationData
    X::Vector{SimulationInput}
    Y::Vector{SimulationOutput}
    job::SimulationJob
end

###################
## Training data ##
###################

"""
    training_data_key(td::SimulationData) -> (; n_per_dim, DOE, run)

The cell a training set belongs to, the key results are grouped by.
"""
training_data_key(td::SimulationData) = (n_per_dim=td.job.dim_size, DOE=td.job.DOE, run=td.job.run)

"""
    build_training_data_per_job(job, config, y_function) -> SimulationData

Builds one job's training data, consisting of an input vector and an output vector.
Input is sampled from the DOE defined in job.
Output is evaluated at each input point by `y_function`.
"""
function build_training_data_per_job(job::SimulationJob, config::StudyConfig, y_function::Function)
    rng_X, rng_y = job_rngs(job, config.master_seed)
    training_input_vec = build_doe(job.DOE, rng_X, config.lower_bounds, config.upper_bounds, job.dim_size)

    training_output_vec = y_function.(training_input_vec; rng=rng_y)

    return SimulationData(training_input_vec, training_output_vec, job)
end

"""
    build_training_data(config; y_function) -> Dict

Build a dict of all training data (jobs) for a design config.
"""
function build_training_data(config::StudyConfig; y_function::Function)
    all_results = map(job -> build_training_data_per_job(job, config, y_function), build_job_list(config))
    return Dict(training_data_key(td) => td for td in all_results)
end

###############
## Test data ##
###############

"""
    build_test_doe(config, n_test_points; run=1) -> Vector{<:SimulationInput}

The test points of run `run`: a random DOE over the config's box (`test_doe_rng`).
"""
build_test_doe(config::StudyConfig, n_test_points::Int; run::Int=1) =
    build_random_doe(test_doe_rng(config.master_seed, run), config.lower_bounds, config.upper_bounds, n_test_points)

## The placeholder job of a test set: it names the design and the run the set was drawn for.
test_job(config::StudyConfig, n_test_points::Int; run::Int=1) = SimulationJob(0, n_test_points, run, :test, :na, config.id)

"""
    build_test_data(config, n_test_points, y_function; run=1) -> SimulationData

The test set of run `run`: its points (`build_test_doe`) and the `y_function`'s outputs at
them, computed in parallel over `Threads.nthreads()`. Each point has its own stream
(`test_point_rngs`), so the result does not depend on the number of threads.
"""
function build_test_data(config::StudyConfig, n_test_points::Int, y_function::Function; run::Int=1)
    X = build_test_doe(config, n_test_points; run)
    rngs = test_point_rngs(config.master_seed, n_test_points; run)
    Y = Vector{SimulationOutput}(undef, n_test_points)
    Threads.@threads :dynamic for i in 1:n_test_points
        Y[i] = y_function(X[i]; rng=rngs[i])
    end
    return SimulationData(X, Y, test_job(config, n_test_points; run))
end

#####################
## Standardization ##
#####################
"""
    Standardization(mean_X, sd_X, mean_y)

The scale a surrogate is fitted on, computed from its training set: X is centred and
scaled per factor, y is only centred. The test set is projected onto the same scale.
"""
struct Standardization
    mean_X::Vector{Float64}
    sd_X::Vector{Float64}
    mean_y::Float64
end

"""
    SimulationDataStandardized(X, y, scale)

A training or test set on a surrogate's fitting scale (see `Standardization`): `X` holds
one standardized point per row, `y` the centred outcomes, and `scale` the training scale
both were put on. `standardize` builds it.
"""
struct SimulationDataStandardized
    X::Matrix{Float64}
    y::Vector{Float64}
    scale::Standardization
end

"""
    inputs_to_matrix(x::Vector{<:SimulationInput}) -> Matrix{Float64}

Convert a vector of `SimulationInput` to a matrix of Float64, one row per input point, one column per factor.
"""
function inputs_to_matrix(x::Vector{T}) where {T<:SimulationInput}
    p = fieldcount(typeof(first(x)))
    n = length(x)
    return [Float64(getfield(x[i], j)) for i in 1:n, j in 1:p]
end


"""
    standardize(x, y) -> (Xs, ys, scale)
    standardize(x, scale) -> Xs
    standardize(training_data) -> SimulationDataStandardized
    standardize(test_data, scale) -> SimulationDataStandardized

Put inputs and outputs on a surrogate's fitting scale (see `Standardization`). The
one-argument forms compute a fresh scale from the data itself; the forms that take
`scale` reuse a training set's scale, which is how the test set is projected into each
surrogate's coordinate system.
"""
function standardize(x::Vector{T}, y::Vector{Float64}) where {T<:SimulationInput}
    Xmat = inputs_to_matrix(x)

    μX = vec(mean(Xmat, dims=1))
    σX = vec(std(Xmat, dims=1))
    μy = mean(y)

    Xs = (Xmat .- μX') ./ σX'
    ys = y .- μy

    return Xs, ys, Standardization(μX, σX, μy)
end

function standardize(x::Vector{T}, scale::Standardization) where {T<:SimulationInput}
    Xmat = inputs_to_matrix(x)
    return (Xmat .- scale.mean_X') ./ scale.sd_X'
end

standardize(training_data::SimulationData) =
    SimulationDataStandardized(standardize(training_data.X, outcome.(training_data.Y))...)

standardize(test_data::SimulationData, scale::Standardization) =
    SimulationDataStandardized(standardize(test_data.X, scale), outcome.(test_data.Y) .- scale.mean_y, scale)

"""
    X_to_svectors(X) -> Vector{SVector}

The rows of a matrix (e.g. the `X` of a `SimulationDataStandardized`) as the SVectors the
GP kernels take.
"""
function X_to_svectors(X::AbstractMatrix{<:Real})
    p = size(X, 2)
    return [SVector{p,Float64}(ntuple(j -> X[i, j], p)) for i in axes(X, 1)]
end
