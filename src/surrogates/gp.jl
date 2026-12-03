## Exact GP surrogate: config, entry point, fit.

"""
    FitGPConfig(; fields...)

Settings for the exact GP; the defaults are the study's. One GP is fitted per kernel in
`kernel_functions`, each from the best of `n_hyperparameter_starts` optimizer runs whose starts
are drawn with `hyperparameter_seed`. `return_surrogate=true` keeps the fitted surrogate in its
evaluation.
"""
Base.@kwdef struct FitGPConfig <: FitConfig
    n_hyperparameter_starts::Int = 5
    hyperparameter_seed::Xoshiro = Xoshiro(1234)
    kernel_functions::Vector{<:UnionAll} = [KernelFunctions.Matern12Kernel, KernelFunctions.Matern32Kernel, KernelFunctions.Matern52Kernel]
    return_surrogate::Bool = false
    maxiter::Int = 10_000
    # How the observation noise is modelled:
    #   :homoscedastic     -- Σy = noise_var·I, one nugget fitted for every point.
    #   :known_plus_nugget -- Σy = diag(v) + noise_var·I, where v is the per-point
    #                         Monte Carlo variance the simulator reports
    #                         (`outcome_noise_var`) and noise_var is a fitted
    #                         homoscedastic slack for model misfit. Falls back to
    #                         :homoscedastic when the output type reports no v.
    noise_model::Symbol = :known_plus_nugget
    show_trace::Bool = false # Print Optim iteration trace and final summary for each start.
end

# The box the multi-start divisors are drawn from, per surrogate family. ℓ = sd(x) / ℓ_div, so
# the exact GP starts at lengthscales of 0.1-1 standardized units. The sparse GP starts
# longer, see its method in sparse_gp.jl.
hyperparameter_div_bounds(::FitGPConfig) = (ℓ_div_bounds=(1.0, 10.0), noise_div_bounds=(2.0, 100.0))

"""
    sample_hyperparameter_divs(fit_config) -> Vector{Vector{Float64}}

The multi-start divisors of a GP config's hyperparameter optimizer, drawn within the
family's `hyperparameter_div_bounds` from a copy of `fit_config.hyperparameter_seed`.
Sampling advances an rng in place, so without the copy one config reused across calls
would draw different starts each time.
"""
sample_hyperparameter_divs(fit_config::FitConfig) =
    sample_hyperparameter_divs(copy(fit_config.hyperparameter_seed), fit_config.n_hyperparameter_starts;
        hyperparameter_div_bounds(fit_config)...)

"""
    gp_result_key(fit_config, K) -> Union{Type,Symbol}

The key a GP fit with kernel `K` is stored under, so fits of every GP variant can share
one results Dict: the kernel type itself for the exact GP, `:<Kernel>_het` under its
`:known_plus_nugget` noise model, and `:<Kernel>_sparse` / `:<Kernel>_sparse_het` for the
sparse GP.
"""
gp_result_key(fit_config::FitGPConfig, K::Type) =
    fit_config.noise_model === :known_plus_nugget ? Symbol(surrogate_name(K), :_het) : K

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitGPConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data, sample_hyperparameter_divs(fit_config))
    evaluation(K) = evaluation_or_failure(gp_result_key(fit_config, K)) do
        fit_seconds = @elapsed fit = fit_gp_surrogate(prep, K, fit_config, training_data.job)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s; fit.converged,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(gp_result_key(fit_config, K) => evaluation(K) for K in fit_config.kernel_functions)
end

## The noise variances a GP config puts on its diagonal, one per point: what the simulator
## reported under `:known_plus_nugget`, otherwise `nothing`, the homoscedastic fit. Throws for any
## other `noise_model`, which would otherwise fit the homoscedastic GP without a word.
## See https://juliagaussianprocesses.github.io/AbstractGPs.jl/dev/examples/3-parametric-heteroscedastic/.
function gp_noise_var(fit_config::FitConfig, prep::SurrogatePrepped)
    fit_config.noise_model === :homoscedastic && return nothing
    fit_config.noise_model === :known_plus_nugget && return prep.known_noise_var
    throw(ArgumentError("noise_model must be :homoscedastic or :known_plus_nugget, got :$(fit_config.noise_model)."))
end

"""
    fit_gp_surrogate(prep, K, fit_config, label=nothing) -> (; surrogate, θ, converged, scale)

Fit one exact GP with kernel `K` to the standardized training data in `prep`: the
hyperparameters from `find_hyperparameters`, and whether their optimization `converged`, then
the posterior surrogate at them. `label` names the fit in non-convergence warnings.
"""
function fit_gp_surrogate(
    prep::SurrogatePrepped,
    ::Type{K},
    fit_config::FitGPConfig,
    label=nothing,
) where {K<:KernelFunctions.Kernel}

    Xvec = X_to_svectors(prep.train_s.X)
    y_s = prep.train_s.y

    v = gp_noise_var(fit_config, prep)

    θ_optim, converged = find_hyperparameters(
        Xvec, y_s, prep.hyper_sets, K;
        label=label,
        maxiter=fit_config.maxiter,
        show_trace=fit_config.show_trace,
        known_noise_var=v,
    )
    σn2 = ParameterHandling.value(θ_optim.noise_var) + GP_JITTER
    Σy = v === nothing ? σn2 : σn2 .+ v
    post = GPSurrogate(posterior(build_gp_prior(θ_optim, K)(Xvec, Σy), y_s), Σy)
    return (surrogate=post, θ=θ_optim, converged, scale=prep.train_s.scale)
end

# In chunks: the mean at all points at once would build the whole cross-covariance matrix,
# e.g. 10^5 Sobol points x 4096 training points, 3 GB.
const GP_PREDICTION_CHUNK = 1000

function predict_surrogate(surrogate::GPSurrogate, xs::Vector{SVector{N,Float64}}) where {N}
    chunks = Iterators.partition(eachindex(xs), GP_PREDICTION_CHUNK)
    return reduce(vcat, [mean(surrogate.gp_posterior(xs[c])) for c in chunks])
end

# Clamped at 0: rounding can make the variance at a training point slightly negative.
function predictive_var(surrogate::GPSurrogate, xs::Vector{SVector{N,Float64}}) where {N}
    chunks = Iterators.partition(eachindex(xs), GP_PREDICTION_CHUNK)
    return max.(reduce(vcat, [var(surrogate.gp_posterior(xs[c])) for c in chunks]), 0.0)
end
