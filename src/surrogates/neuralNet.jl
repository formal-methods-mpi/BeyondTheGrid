## Neural-network surrogate (Flux): config, entry point, model, fit.

"""
    FitNeuralNetConfig(; fields...)

Settings for the neural net (Flux, `neural_model`), whose initial weights are drawn from
`neural_network_seed`; the defaults are the study's. `n_epochs` caps the full-batch Adam epochs;
training stops early on a validation split (`patience`: see `early_stopping.jl`).
"""
Base.@kwdef struct FitNeuralNetConfig <: FitConfig
    neural_network_seed::Xoshiro = Xoshiro(1234)
    return_surrogate::Bool = false
    # Maximum epochs; the fit stops earlier once validation stalls.
    n_epochs::Int = 100_000
    # Epochs without validation improvement before stopping.
    patience::Int = 100
    validation_seed::Xoshiro = Xoshiro(1234)
end

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitNeuralNetConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data)
    evaluation = evaluation_or_failure(:neuralnet) do
        fit_seconds = @elapsed fit = fit_neural_surrogate(prep, fit_config)
        # Converged: early stopping ended training, not the epoch cap.
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s;
            converged=fit.early_stopping.rounds_trained < fit_config.n_epochs,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(:neuralnet => evaluation)
end

"""
    neural_model(p, rng) -> Flux.Chain

A fresh, untrained net for `p` inputs: two hidden layers of 32 ReLU units, the weights
drawn from `rng`. The default of the Surrogates.jl tutorial (https://docs.sciml.ai/Surrogates/v7.8/neural/#Building-a-surrogate).
"""
neural_model(p::Int, rng::Random.AbstractRNG) = Flux.Chain(
    Flux.Dense(p, 32, Flux.relu; init=Flux.glorot_uniform(rng)),
    Flux.Dense(32, 32, Flux.relu; init=Flux.glorot_uniform(rng)),
    Flux.Dense(32, 1; init=Flux.glorot_uniform(rng)),
)

"""
    fit_neural_surrogate(prep, fit_config) -> (; surrogate, scale, early_stopping)

Train a fresh net on the standardized training data in `prep`: stop early on a validation
split, then retrain on every point, from the same initial weights, for the epochs found.
Same return shape as `fit_xgboost_surrogate`.
"""
function fit_neural_surrogate(prep::SurrogatePrepped, fit_config::FitNeuralNetConfig)
    Xmat_s, y_s = prep.train_s.X, prep.train_s.y
    p = size(Xmat_s, 2)

    # Flux wants features down the columns: one column per training point.
    Xtrain = Float32.(permutedims(Xmat_s))
    ytrain = reshape(Float32.(y_s), 1, :)

    split = validation_split(length(y_s), VALIDATION_FRACTION, copy(fit_config.validation_seed))
    es = train_neural_model!(
        neural_model(p, copy(fit_config.neural_network_seed)),
        Xtrain[:, split.fit], ytrain[:, split.fit], Xtrain[:, split.validation], ytrain[:, split.validation],
        fit_config.n_epochs, fit_config.patience,
    )
    early_stopping = early_stopping_summary(es, length(split.validation))
    # Same signal the XGBoost fitter gives: the cap, not the patience rule, ended training.
    es.round == fit_config.n_epochs &&
        @warn "Neural net fit reached the n_epochs cap ($(fit_config.n_epochs)) before validation mse stalled; raise n_epochs."

    # Every point, from the same initial weights, for the epochs the split found.
    model = train_neural_model!(neural_model(p, copy(fit_config.neural_network_seed)), Xtrain, ytrain, es.best_round)
    return (surrogate=model, scale=prep.train_s.scale, early_stopping=early_stopping)
end

# Full-batch Adam on the mean squared error.
const NEURAL_LOSS = Flux.mse
const NEURAL_OPTIMISER = Flux.Adam(1.0e-3)

function neural_epoch!(model, opt_state, X, y)
    grads = Flux.gradient(model) do m
        NEURAL_LOSS(m(X), y)
    end
    Flux.update!(opt_state, model, grads[1])
    return model
end

function train_neural_model!(model, X, y, n_epochs::Int)
    opt_state = Flux.setup(NEURAL_OPTIMISER, model)
    for _ in 1:n_epochs
        neural_epoch!(model, opt_state, X, y)
    end
    return model
end

# Trains until the validation loss has stalled for `patience` epochs, or `n_epochs` is
# reached, and returns the stopping record (the trained net itself is not kept).
function train_neural_model!(model, Xfit, yfit, Xval, yval, n_epochs::Int, patience::Int)
    opt_state = Flux.setup(NEURAL_OPTIMISER, model)
    es = EarlyStopping(patience, MIN_REL_DELTA)
    for _ in 1:n_epochs
        neural_epoch!(model, opt_state, Xfit, yfit)
        keep_training!(es, NEURAL_LOSS(model(Xval), yval)) || break
    end
    return es
end

predict_surrogate(model::Flux.Chain, xs::Vector{SVector{N,Float64}}) where {N} =
    Float64.(vec(model(Float32.(stack(xs)))))
