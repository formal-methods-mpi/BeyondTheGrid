## The fit pipeline every surrogate family shares. Each family's file opens with its
## Fit*Config and its `fit_and_evaluate` method (gp.jl, sparse_gp.jl, xgboost.jl,
## neuralNet.jl).

"""
    FitConfig

Supertype of a surrogate family's settings (FitGPConfig, FitSparseGPConfig,
FitXGBoostConfig, FitNeuralNetConfig). `fit_and_evaluate` dispatches on it.
"""
abstract type FitConfig end

"""
    GPSurrogate(gp_posterior, Σy)

A fitted GP, exact or sparse: its posterior, and `Σy`, the noise variance on the diagonal of
the fit (one number, or one per training point with known noise).
"""
struct GPSurrogate{P<:AbstractGPs.AbstractGP,S<:Union{Float64,Vector{Float64}}}
    gp_posterior::P
    Σy::S
end

"""What a fit returns, one type per family: the GPs' posterior, XGBoost's booster, the net."""
const FittedSurrogate = Union{GPSurrogate,XGBoost.Booster,Flux.Chain}

struct SurrogatePrepped
    train_s::SimulationDataStandardized
    test_s::SimulationDataStandardized
    # GP-only: the multi-start sets the kernel hyperparameter optimizer starts from. XGBoost
    # and the neural net have no kernel to tune, so they prep without them (`nothing`).
    hyper_sets::Union{Vector{KernelHyperparameters},Nothing}
    # Per-training-point Monte Carlo variance, from `known_noise_var(training_data.Y)`.
    # `nothing` when the simulator does not report it. Carried on the standardized scale
    # without conversion -- see the note on `known_noise_var`.
    known_noise_var::Union{Vector{Float64},Nothing}
end

######################
## Fit and evaluate ##
######################
"""
    fit_and_evaluate(training_data, test_data, fit_config; sobol=nothing) -> Dict

Fit the surrogates of `fit_config` on `training_data` and evaluate each on `test_data`: a Dict
of `SurrogateEvaluation`s (a `FitFailure` for a fit that failed) keyed by kernel (GPs) or family
(`:xgboost`, ...). Each family's method runs `prep_fit`, its `fit_*_surrogate` and
`evaluate_surrogate`. A `SobolConfig` adds the Sobol indices of every surrogate; it carries the
box, which the data do not.
"""
function fit_and_evaluate end

"""
    prep_fit(training_data, test_data, hyperparameter_divs=nothing) -> SurrogatePrepped

The first step of every family's fit: put training and test data in one coordinate
system (the test set is standardized on the *training* scale), and collect the known
per-point noise variances. Only the GPs have kernel hyperparameters to tune; they pass
`hyperparameter_divs` to get the multi-start sets. The others leave it out and
`hyper_sets` stays `nothing`.
"""
function prep_fit(training_data::SimulationData, test_data::SimulationData, hyperparameter_divs::Union{Vector{Vector{Float64}},Nothing}=nothing)
    train_s = standardize(training_data)
    test_s = standardize(test_data, train_s.scale)
    hyper_sets = hyperparameter_divs === nothing ? nothing : build_hyperparameter_sets(train_s.X, train_s.y, hyperparameter_divs)

    return SurrogatePrepped(train_s, test_s, hyper_sets, known_noise_var(training_data.Y))
end


"""
    surrogate_name(key)

Label for one surrogate key as `fit_and_evaluate` returns it. GP fits are
keyed by the kernel type (`Matern12Kernel`), XGBoost by the plain symbol
`:xgboost`, so `nameof` alone does not cover both -- it has no `Symbol` method.
"""
surrogate_name(K::Type) = nameof(K)
surrogate_name(K::Symbol) = K

###############################
## Prediction and evaluation ##
###############################
"""
    predict_surrogate(surrogate, xs::Vector{<:SimulationInput}, scale) -> Vector{Float64}
    predict_surrogate(surrogate, xs::Vector{<:SVector}) -> Vector{Float64}

Predictions of a fitted surrogate, centred (`y - mean_y`) as it was fitted. Every family
defines the second method, on points already on the standardized training scale; the
first maps raw inputs onto that scale (`scale` is the training Standardization, e.g.
`standardize(training_data).scale`).
"""
function predict_surrogate(surrogate::FittedSurrogate, xs::Vector{T}, scale::Standardization) where {T<:SimulationInput}
    Xs = standardize(xs, scale)
    return predict_surrogate(surrogate, X_to_svectors(Xs))
end

## The predictive variance of the surface (not of a new noisy observation) at standardized
## points, for the calibration metrics; only the GPs have one (gp.jl).
predictive_var(::FittedSurrogate, xs) = nothing

"""
    evaluate_surrogate(post, test_data, test_s; converged=true, return_surrogate=false, sobol=nothing, fit_seconds=NaN)

The test-set errors of a fitted surrogate of any family (`SurrogateEvaluation`), recording
whether its fit `converged`; `test_s` is `test_data` on the training scale (`prep_fit`). With a
[`SobolConfig`](@ref), also the Sobol indices of the fitted surface over the study's box, on the
same sample for every surrogate: how far they are from the true indices is one more measure of the fit.
`fit_seconds` is the time the caller's fit took; the Sobol estimation is timed here.
"""
function evaluate_surrogate(
    post::FittedSurrogate,
    test_data::SimulationData,
    test_s::SimulationDataStandardized;
    converged::Bool=true,
    return_surrogate::Bool=false,
    sobol::Union{SobolConfig,Nothing}=nothing,
    fit_seconds::Float64=NaN,
)
    xs = X_to_svectors(test_s.X)
    preds = predict_surrogate(post, xs)

    # In the caller's original units, not the (design-specific) standardized ones: each
    # design standardizes on its own training scale, so standardized values for the same
    # test point differ across designs and can't be compared.
    truth = outcome.(test_data.Y)
    diff = (preds .+ test_s.scale.mean_y) .- truth

    # The truth of a Monte Carlo test set has its own error, so its variance joins the GP's.
    v = predictive_var(post, xs)
    pred_sd = v === nothing ? nothing : sqrt.(v .+ something.(outcome_noise_var.(test_data.Y), 0.0))

    # Sobol indices are variance ratios, so the centered predictions serve as they are.
    sobol_indices, sobol_seconds = nothing, nothing
    if sobol !== nothing
        sobol_seconds = @elapsed sobol_indices = compute_sobol_indices(xs -> predict_surrogate(post, xs, test_s.scale), sobol)
    end

    return SurrogateEvaluation(diff, std(truth), pred_sd, converged, return_surrogate ? post : nothing, sobol_indices,
                               fit_seconds, sobol_seconds)
end

"""
    evaluation_or_failure(evaluate, key)

`evaluate()`, the evaluation of the fit stored under `key`, or the `FitFailure` if that fit fails
numerically (a failed Cholesky factorization included), so that the job keeps its other fits.
Any other error is a bug and is rethrown.
"""
function evaluation_or_failure(evaluate, key)
    try
        return evaluate()
    catch err
        err isa FitFailure || err isa LinearAlgebra.PosDefException || rethrow()
        failure = err isa FitFailure ? err : FitFailure(sprint(showerror, err))
        @warn "Surrogate fit failed; it counts as not converged." surrogate = surrogate_name(key) failure.message
        return failure
    end
end
