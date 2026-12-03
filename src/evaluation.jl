## What one fitted surrogate's evaluation holds, and the error statistics computed from it.

"""
    SurrogateEvaluation(diff, sd_truth, pred_sd, converged, surrogate_obj, sobol, fit_seconds, sobol_seconds)

One fitted surrogate's test-set result: its errors `diff = estimated - analytical` at the
test points, in the order of the design's test set; `sd_truth`, the standard deviation of the
analytical values over that test set (the NRMSE's scale); `pred_sd`, the GP's predictive
standard deviation at each test point (`nothing` for XGBoost and the net); whether the fit `converged` (results
leave a non-converged fit out, see `results_by_design`); the surrogate itself if it was kept
(`return_surrogate`, a `FittedSurrogate`); and its Sobol indices over the study's parameter box if a SobolConfig
was given (see `compute_sobol_indices`); and the wall time in seconds of the fit (`NaN` if not
timed) and of the Sobol estimation (`nothing` without one). `error_metrics` summarizes the
errors, and `pointwise_errors` lays them out next to the test points.
"""
struct SurrogateEvaluation
    diff::Vector{Float64}
    sd_truth::Float64
    pred_sd::Union{Vector{Float64},Nothing}
    converged::Bool
    surrogate_obj::Union{FittedSurrogate,Nothing}
    sobol::Union{SobolIndices,Nothing}
    fit_seconds::Float64
    sobol_seconds::Union{Float64,Nothing}
end

"""
    FitFailure(message)

A fit that failed numerically: no optimizer start reached a finite loss, a Cholesky
factorization failed, or the validation loss never improved. The job keeps it in place of the
fit's `SurrogateEvaluation` (`evaluation_or_failure`), and it counts as a non-converged fit.
"""
struct FitFailure <: Exception
    message::String
end

"""
    ERROR_METRICS

The error statistics of the metric table, in its order, each a function of one evaluation:
`MSE`, `RMSE`, `NRMSE` (the RMSE divided by `sd_truth`: 1 is no better than predicting the
mean of the surface, 0 a perfect fit), `MaxAbsError`, `MeanDiff` (the mean error), `MAE` and
`SDError`.
"""
const ERROR_METRICS = (
    MSE=e -> mean(abs2, e.diff),
    RMSE=e -> sqrt(mean(abs2, e.diff)),
    NRMSE=e -> sqrt(mean(abs2, e.diff)) / e.sd_truth,
    MaxAbsError=e -> maximum(abs, e.diff),
    MeanDiff=e -> mean(e.diff),
    MAE=e -> mean(abs, e.diff),
    SDError=e -> std(e.diff),
)

"""
    CALIBRATION_METRICS

How well a GP's predictive uncertainty matches its errors, from `z = diff / pred_sd` at each
test point: `Coverage95`, the share of truths inside the 95% interval (0.95 if calibrated);
`MeanZ2`, the mean of `z^2` (1 if calibrated, above 1 overconfident); and `NLPD`, the mean
negative log predictive density, which scores error and uncertainty together (lower is better).
"""
const CALIBRATION_METRICS = (
    Coverage95=e -> mean(abs.(e.diff ./ e.pred_sd) .<= quantile(Normal(), 0.975)),
    MeanZ2=e -> mean(abs2, e.diff ./ e.pred_sd),
    NLPD=e -> mean(@. log(2π * e.pred_sd^2) / 2 + (e.diff / e.pred_sd)^2 / 2),
)

"""
    error_metrics(evaluation) -> NamedTuple

Every statistic of `ERROR_METRICS` for one evaluation, e.g. `error_metrics(evaluation).RMSE`,
followed by those of `CALIBRATION_METRICS` if the evaluation has a `pred_sd`.
"""
function error_metrics(evaluation::SurrogateEvaluation)
    errors = map(f -> f(evaluation), ERROR_METRICS)
    evaluation.pred_sd === nothing && return errors
    return merge(errors, map(f -> f(evaluation), CALIBRATION_METRICS))
end

"""
    pointwise_errors(evaluation, test_data) -> DataFrame

One row per test point: its inputs in original units (`x1`, `x2`, ...), the surrogate's
`estimated` value, the `analytical` truth (`outcome` of the test set), their `diff` and, for a
GP, its predictive SD `pred_sd`.
`test_data` is the test set the evaluation was computed on.
"""
function pointwise_errors(evaluation::SurrogateEvaluation, test_data::SimulationData)
    length(test_data.X) == length(evaluation.diff) || throw(ArgumentError(
        "The evaluation has $(length(evaluation.diff)) test errors, the test set $(length(test_data.X)) points."))
    X = inputs_to_matrix(test_data.X)
    analytical = outcome.(test_data.Y)
    df = DataFrame(X, [Symbol("x$i") for i in axes(X, 2)])
    df.estimated = analytical .+ evaluation.diff
    df.analytical = analytical
    df.diff = copy(evaluation.diff)
    evaluation.pred_sd === nothing || (df.pred_sd = copy(evaluation.pred_sd))
    return df
end
