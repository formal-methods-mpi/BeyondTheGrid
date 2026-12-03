using Test
using Random, SimulationStrategies
using SimulationStrategies: validation_split, EarlyStopping, keep_training!, early_stopping_summary, FitFailure

####################################################################################################
## validation_split ####
########################

@testset "validation_split: disjoint, exhaustive, sized by the fraction" begin
    split = validation_split(27, 0.2, Random.Xoshiro(1))
    @test length(split.validation) == round(Int, 0.2 * 27)
    @test length(split.fit) + length(split.validation) == 27
    @test isempty(intersect(split.fit, split.validation))
    @test sort(vcat(split.fit, split.validation)) == 1:27
    @test issorted(split.fit) && issorted(split.validation)

    # Reads the rng in place, so the same seed gives the same split -- the fitters copy
    # the config seed before handing it in.
    @test validation_split(27, 0.2, Random.Xoshiro(1)) == split
    @test validation_split(27, 0.2, Random.Xoshiro(2)) != split
end

@testset "validation_split: at least one held-out point, at least two kept" begin
    # A fraction that rounds to zero still holds out one point.
    @test length(validation_split(4, 0.05, Random.Xoshiro(1)).validation) == 1
    # ...but not when that leaves fewer than two points to fit on.
    @test_throws ArgumentError validation_split(2, 0.2, Random.Xoshiro(1))
    @test_throws ArgumentError validation_split(3, 0.5, Random.Xoshiro(1))
end

####################################################################################################
## EarlyStopping ####
#####################

@testset "EarlyStopping: stops after `patience` rounds without improvement" begin
    es = EarlyStopping(3)
    # Improving every round never stops.
    @test all(keep_training!(es, 1.0 / round) for round in 1:5)
    @test es.best_round == 5
    @test es.best_score == 0.2

    # Three stalled rounds (>= best, not strictly better) exhaust the patience on the third.
    @test keep_training!(es, 0.2)
    @test keep_training!(es, 0.3)
    @test !keep_training!(es, 0.25)
    @test es.round == 8
    @test es.best_round == 5

    summary = early_stopping_summary(es, 5)
    @test summary == (budget=5, rounds_trained=8, validation_loss=0.2, n_validation=5)
end

@testset "EarlyStopping: a fit whose validation loss never improves is a FitFailure" begin
    es = EarlyStopping(2)
    @test keep_training!(es, NaN)
    @test !keep_training!(es, NaN)
    @test es.best_round == 0
    @test_throws FitFailure early_stopping_summary(es, 5)
end

@testset "EarlyStopping: an improvement resets the patience counter" begin
    es = EarlyStopping(2)
    @test keep_training!(es, 1.0)
    @test keep_training!(es, 1.0)   # 1 stalled
    @test keep_training!(es, 0.5)   # improved -> counter back to 0
    @test keep_training!(es, 0.5)   # 1 stalled
    @test !keep_training!(es, 0.5)  # 2 stalled -> stop
    @test es.best_round == 3
end

@testset "EarlyStopping: min_rel_delta ignores improvements that are too small to matter" begin
    # The cluster case: converged by round ~100, then creeping by ~1e-12 per round. A
    # strict rule (min_rel_delta = 0) never stalls; the threshold stalls it after `patience`.
    creeping = [0.1 - 1e-12 * k for k in 1:100]
    strict = EarlyStopping(20, 0.0)
    @test all(keep_training!(strict, s) for s in creeping)
    @test strict.best_round == 100

    thresholded = EarlyStopping(20, 1e-3)
    stopped_at = findfirst(s -> !keep_training!(thresholded, s), creeping)
    @test stopped_at == 21
    @test thresholded.best_round == 1
    @test thresholded.best_score == creeping[1]

    # ...but slow *steady* learning is not cut off: gains are measured against the best,
    # so 0.05 % per round accumulates past a 0.1 % threshold every few rounds and keeps
    # resetting the counter. Here every round gains exactly 0.0005 relative.
    steady = EarlyStopping(5, 1e-3)
    scores = accumulate((s, _) -> s * (1 - 0.0005), 1:200; init=1.0)
    @test all(keep_training!(steady, s) for s in scores)
    @test steady.best_round >= 196

    # An "improvement" inside the dead band leaves the best untouched, so `best_round`
    # marks the last round that really moved the score.
    es = EarlyStopping(3, 1e-2)
    keep_training!(es, 1.0); keep_training!(es, 0.999)
    @test es.best_round == 1 && es.best_score == 1.0
    keep_training!(es, 0.9)
    @test es.best_round == 3 && es.best_score == 0.9

    @test EarlyStopping(3).min_rel_delta == 0.0
end
