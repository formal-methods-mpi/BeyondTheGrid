## Gradient-boosted trees (XGBoost) surrogate: config, entry point, fit.

"""
    FitXGBoostConfig(; fields...)

Settings for the gradient-boosted trees (XGBoost); the defaults are the study's. `num_round`
caps the boosting rounds; training stops early on a validation split (`patience`: see
`early_stopping.jl`).
"""
Base.@kwdef struct FitXGBoostConfig <: FitConfig
    return_surrogate::Bool = false
    # Maximum boosting rounds (trees); the fit stops earlier once validation stalls.
    num_round::Int = 10_000
    # Rounds without validation improvement before stopping.
    patience::Int = 20
    validation_seed::Xoshiro = Xoshiro(1234)
    # The learning rate: below libxgboost's default 0.3 it takes smaller steps and more rounds,
    # for a smoother fit. The validation fit and the refit share it, so the budget found on the
    # split carries over. Everything else keeps libxgboost's default.
    eta::Float64 = 0.1
end

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitXGBoostConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data)
    evaluation = evaluation_or_failure(:xgboost) do
        fit_seconds = @elapsed fit = fit_xgboost_surrogate(prep, fit_config)
        # Converged: early stopping ended training, not the round cap.
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s;
            converged=fit.early_stopping.rounds_trained < fit_config.num_round,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(:xgboost => evaluation)
end

"""
    fit_xgboost_surrogate(prep, fit_config) -> (; surrogate, scale, early_stopping)

Fit the boosted trees to the standardized training data in `prep`: stop early on a
validation split, then retrain on every point for the budget found. `early_stopping`
summarizes the split.
"""
function fit_xgboost_surrogate(prep::SurrogatePrepped, fit_config::FitXGBoostConfig)
    Xmat_s, y_s = prep.train_s.X, prep.train_s.y

    split = validation_split(length(y_s), VALIDATION_FRACTION, copy(fit_config.validation_seed))
    _, early_stopping = train_xgboost(
        Xmat_s[split.fit, :], y_s[split.fit], Xmat_s[split.validation, :], y_s[split.validation],
        fit_config.num_round, fit_config.patience; fit_config.eta,
    )
    # The whole training set, for the budget the split found.
    bst = train_xgboost(Xmat_s, y_s, early_stopping.budget; fit_config.eta)
    return (surrogate=bst, scale=prep.train_s.scale, early_stopping=early_stopping)
end

train_xgboost(Xmat_s, y_s, num_round::Int; eta::Float64) =
    XGBoost.xgboost((Xmat_s, y_s); num_round=num_round, watchlist=Dict(), verbosity=0, eta)

# Early stopping on the validation set, one boosting round at a time. XGBoost.jl has its
# own `early_stopping_rounds` (https://dmlc.github.io/XGBoost.jl/dev/#Early-Stopping),
# but it counts any decrease as an improvement, however small, and so never stalls on a
# fit that has converged but keeps creeping by ~1e-12 rmse per round -- those ran to the
# cap on the cluster. This loop is the same rule with the `MIN_REL_DELTA` threshold (the
# shared EarlyStopping tracker).
function train_xgboost(Xfit, yfit, Xval, yval, num_round::Int, patience::Int; eta::Float64)
    dfit = XGBoost.DMatrix((Xfit, yfit))
    dval = XGBoost.DMatrix(Xval)
    bst = XGBoost.Booster(dfit; verbosity=0, eta)
    es = EarlyStopping(patience, MIN_REL_DELTA)
    for round in 1:num_round
        XGBoost.updateone!(bst, dfit; round_number=round, watchlist=Dict())
        validation_rmse = sqrt(mean(abs2, XGBoost.predict(bst, dval) .- yval))
        keep_training!(es, validation_rmse) || break
    end
    es.round == num_round && @warn "XGBoost fit reached the num_round cap ($num_round) before validation rmse stalled; raise num_round."
    return bst, early_stopping_summary(es, length(yval))
end

predict_surrogate(bst::XGBoost.Booster, xs::Vector{SVector{N,Float64}}) where {N} =
    Float64.(XGBoost.predict(bst, stack(xs; dims=1)))
