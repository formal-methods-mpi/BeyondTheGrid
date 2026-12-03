# Early stopping on a held-out validation split, shared by the XGBoost and neural fitters.
# The budget field of each config (`num_round`, `n_epochs`) is a cap: training stops once
# the validation loss has not improved for `patience` rounds/epochs. The final surrogate is
# then retrained on all training points for the best-validation budget, so it sees the same
# data as the GP.

# The share of the training points held out for validation.
const VALIDATION_FRACTION = 0.2
# The smallest relative gain that still counts as an improvement, see EarlyStopping.
const MIN_REL_DELTA = 1e-3

# Random train/validation index split of `n` points. Reads the rng in place; callers
# hand in a copy of the config seed (same convention as sample_hyperparameter_divs).
function validation_split(n::Int, validation_fraction::Float64, rng::Random.AbstractRNG)
    n_validation = max(1, round(Int, validation_fraction * n))
    n - n_validation >= 2 || throw(ArgumentError(
        "cannot hold out $n_validation of $n training points for validation and still fit on at least 2."))
    perm = Random.randperm(rng, n)
    return (fit=sort!(perm[n_validation+1:end]), validation=sort!(perm[1:n_validation]))
end

# Tracks the best validation score seen so far; both fitters' loops call `keep_training!`
# once per round/epoch and stop when it returns `false`. A round only counts as an
# improvement if it beats the best score by more than `min_rel_delta` (relative) -- the
# `min_delta` of Keras' and Python XGBoost's EarlyStopping. Without it, a fit that has
# converged but still creeps by ~1e-12 per round never stalls and runs to the cap (seen
# on the cluster with XGBoost.jl's own, strict-`<` early stopping). Gains are measured
# against the *best*, not the previous round, so slow steady learning still accumulates
# past the threshold and resets the patience counter; only a genuine plateau stops it.
mutable struct EarlyStopping
    patience::Int
    min_rel_delta::Float64
    round::Int
    best_round::Int
    best_score::Float64
end

EarlyStopping(patience::Int, min_rel_delta::Float64=0.0) = EarlyStopping(patience, min_rel_delta, 0, 0, Inf)

# `false` once `patience` consecutive rounds have failed to improve on the best. Whether
# *this* round improved is `es.best_round == es.round` afterwards.
function keep_training!(es::EarlyStopping, score::Real)
    es.round += 1
    # No dead band before the first finite score (Inf - δ·Inf would be NaN).
    threshold = isfinite(es.best_score) ? es.best_score - es.min_rel_delta * abs(es.best_score) : es.best_score
    if score < threshold
        es.best_score = score
        es.best_round = es.round
    end
    return es.round - es.best_round < es.patience
end

# What the fitters report back next to the surrogate: `budget`, the best-validation count of
# rounds/epochs the final surrogate is retrained for, and the validation loss in each
# family's own metric (rmse for XGBoost, mse for the net).
function early_stopping_summary(es::EarlyStopping, n_validation::Int)
    # A NaN loss never beats `Inf`, so a diverged fit would otherwise come back as a
    # zero-round budget and a surrogate that was never trained.
    es.best_round > 0 || throw(FitFailure("validation loss never improved in $(es.round) rounds; the fit diverged."))
    return (budget=es.best_round, rounds_trained=es.round, validation_loss=Float64(es.best_score), n_validation)
end
