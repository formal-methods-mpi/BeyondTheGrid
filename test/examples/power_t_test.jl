using Test
using PowerAnalyses, Random, Distributions
using SimulationStrategies
using SimulationStrategies: one_sided_t_test, calc_power_t_simulated, calc_power_reps, power_noise_var, known_noise_var
using SimulationStrategies: PowerTOutput, outcome_noise_var, outcome_mcse, outcome_reps

@testset "one_sided_t_test computes one-sided pooled t-test" begin
    sample_1 = [2.0, 3.0, 4.0, 5.0]
    sample_2 = [1.0, 2.0, 2.0, 3.0]

    res = one_sided_t_test(sample_1, sample_2)

    @test res.t > 0
    @test 0.0 <= res.p <= 1.0
    @test isapprox(res.p, 1 - cdf(TDist(6), res.t); atol=1e-12)

    reversed_res = one_sided_t_test(sample_2, sample_1)

    @test reversed_res.t < 0
    @test reversed_res.p > 0.5
end

@testset "t-test and power analysis consistency" begin
    X_mat = [0.1 10 0.1;
        0.5 50 0.05;
        0.8 100 0.00001]

    power_t_test = calc_power_t.(X_mat[:, 1], Int.(X_mat[:, 2]), Int.(X_mat[:, 2]), X_mat[:, 3])

    @test isapprox(get_power(IndependentSamplesTTest(one_tail), es=X_mat[1, 1], n=X_mat[1, 2], alpha=X_mat[1, 3]), power_t_test[1], rtol=0.00001)
    @test isapprox(get_power(IndependentSamplesTTest(one_tail), es=X_mat[2, 1], n=X_mat[2, 2], alpha=X_mat[2, 3]), power_t_test[2], rtol=0.00001)
    @test isapprox(get_power(IndependentSamplesTTest(one_tail), es=X_mat[3, 1], n=X_mat[3, 2], alpha=X_mat[3, 3]), power_t_test[3], rtol=0.00001)
end

@testset "t-test power handles null effects, unequal groups, and monotonicity" begin
    @test isapprox(calc_power_t(0.0, 40, 40, 0.05), 0.05; atol=1e-12)

    unequal_power = calc_power_t(0.5, 30, 70, 0.05)

    @test 0.0 <= unequal_power <= 1.0
    @test unequal_power > calc_power_t(0.0, 30, 70, 0.05)

    @test calc_power_t(0.5, 50, 50, 0.05) >
          calc_power_t(0.2, 50, 50, 0.05)
    @test calc_power_t(0.5, 100, 100, 0.05) >
          calc_power_t(0.5, 30, 30, 0.05)
    @test calc_power_t(0.5, 50, 50, 0.10) >
          calc_power_t(0.5, 50, 50, 0.01)
end

@testset "jump power branch behavior" begin
    @test calc_power_t_jump(0.4, 20, 20, 0.01) == 0.004

    @test calc_power_t_jump(0.5, 20, 20, 0.01) ==
          calc_power_t(0.5, 20, 20, 0.01)
    @test calc_power_t_jump(0.4, 20, 20, 0.05) ==
          calc_power_t(0.4, 20, 20, 0.05)
end

@testset "hole power attenuates theoretical power near hole center" begin
    # At the centre the hole takes off 40 %; alpha = 0.05 lies outside the dent.
    @test calc_power_t_hole(0.6, 240, 240, 0.05) ≈ 0.6 * calc_power_t(0.6, 240, 240, 0.05)
    # Far from the centre it is the plain power.
    @test isapprox(calc_power_t_hole(0.6, 2000, 2000, 0.05), calc_power_t(0.6, 2000, 2000, 0.05); atol=1e-12)
end

@testset "Empirical power analysis is approximately equal to theoretical power" begin
    X_mat = [0.3 200 0.1;
        0.5 100 0.05;
        0.8 50 0.0000000001]

    rng = Random.Xoshiro(1234)
    @test isapprox(calc_power_t_simulated(X_mat[1, 1], Int(X_mat[1, 2]), Int(X_mat[1, 2]), X_mat[1, 3], 100000; rng=rng),
        get_power(IndependentSamplesTTest(one_tail), es=X_mat[1, 1], n=X_mat[1, 2], alpha=X_mat[1, 3]), rtol=0.01)
    @test isapprox(calc_power_t_simulated(X_mat[2, 1], Int(X_mat[2, 2]), Int(X_mat[2, 2]), X_mat[2, 3], 100000; rng=rng),
        get_power(IndependentSamplesTTest(one_tail), es=X_mat[2, 1], n=X_mat[2, 2], alpha=X_mat[2, 3]), rtol=0.01)
    @test isapprox(calc_power_t_simulated(X_mat[3, 1], Int(X_mat[3, 2]), Int(X_mat[3, 2]), X_mat[3, 3], 100000; rng=rng),
        get_power(IndependentSamplesTTest(one_tail), es=X_mat[3, 1], n=X_mat[3, 2], alpha=X_mat[3, 3]), atol=5e-4)
end

@testset "Empirical t-test power is reproducible with fixed seed" begin
    p1 = calc_power_t_simulated(0.3, 30, 30, 0.05, 1000; rng=Random.Xoshiro(42))
    p2 = calc_power_t_simulated(0.3, 30, 30, 0.05, 1000; rng=Random.Xoshiro(42))

    @test p1 == p2
end

@testset "Deterministic power_t y-functions match their scalar kernels" begin
    # The y-functions take a SimulationInput (not a raw matrix); rounding to an
    # integer n happens at DOE construction time rather than as a mutation on a
    # shared input matrix, so these tests only check the wrapping.
    X_t = [0.3 20.4 0.05; 0.5 30.6 0.01]
    X_vec = [PowerTInput(X_t[i, 1], round(Int, X_t[i, 2]), X_t[i, 3]) for i in 1:size(X_t, 1)]

    @test getfield.(X_vec, :n) == [20, 31]

    for (variant, kernel) in [(:analytical, calc_power_t), (:jump, calc_power_t_jump), (:hole, calc_power_t_hole)]
        @test outcome.(power_t(variant).(X_vec)) ==
              kernel.(X_t[:, 1], [20, 31], [20, 31], X_t[:, 3])

        # No replications behind an analytical value, so no noise to report either.
        outputs = power_t(variant).(X_vec)
        @test all(o -> o.reps === nothing, outputs)
        @test all(o -> outcome_noise_var(o) === nothing, outputs)
    end
end

@testset "power_t factory rejects bad variants and misplaced n_reps" begin
    @test_throws ArgumentError power_t(:nonsense)
    # :simulated needs n_reps, the deterministic variants must not be given one
    @test_throws ArgumentError power_t(:simulated)
    @test_throws ArgumentError power_t(:analytical; n_reps=100)
end

@testset "power_t(:simulated) matches the scalar implementation" begin
    X = [0.5 20.4 0.05; 0.3 15.6 0.01]
    n_reps = 500
    f = power_t(:simulated; n_reps=n_reps)

    # f now takes a PowerTInput (not a raw matrix); the shared rng is passed
    # once and threaded sequentially through the broadcast, same as build_training_data.
    X_vec = [PowerTInput(X[i, 1], round(Int, X[i, 2]), X[i, 3]) for i in 1:size(X, 1)]
    result = outcome.(f.(X_vec; rng=Random.Xoshiro(1)))

    @test length(result) == 2
    @test all(0.0 .<= result .<= 1.0)
    @test getfield.(X_vec, :n) == [20, 16]

    expected = calc_power_t_simulated.(
        X[:, 1], [20, 16], [20, 16], X[:, 3], n_reps;
        rng=Random.Xoshiro(1),
    )
    @test result == expected

    # Each point records the fixed budget it was simulated with, so the GP can read its
    # precision off the output without re-deriving the rep count from the config.
    outputs = f.(X_vec; rng=Random.Xoshiro(1))
    @test all(o -> o.reps == n_reps, outputs)
    @test outcome_noise_var.(outputs) == power_noise_var.(result, n_reps)

    # known_noise=false: the same estimates, but no noise for the GP.
    unreported = power_t(:simulated; n_reps=n_reps, known_noise=false).(X_vec; rng=Random.Xoshiro(1))
    @test outcome.(unreported) == expected
    @test known_noise_var(unreported) === nothing
end

@testset "calc_power_reps hits the target MCSE, floored at min_reps" begin
    # a tighter (smaller) target MCSE needs more reps
    @test calc_power_reps(0.01, 2, 0.5) > calc_power_reps(0.1, 2, 0.5)

    # min_reps floors it even when p*(1-p) is tiny (p near 0 or 1)
    @test calc_power_reps(0.5, 5, 0.001) == 5
    @test calc_power_reps(0.5, 5, 0.999) == 5
end

@testset "power_t(:adaptive) picks reps from each point's own analytical power" begin
    X = [0.5 20.4 0.05; 0.1 50.6 0.01]
    target_mcse = 0.02
    min_reps = 2
    f = power_t(:adaptive; target_mcse=target_mcse, min_reps=min_reps)

    X_vec = [PowerTInput(X[i, 1], round(Int, X[i, 2]), X[i, 3]) for i in 1:size(X, 1)]
    result = outcome.(f.(X_vec; rng=Random.Xoshiro(7)))

    @test length(result) == 2
    @test all(0.0 .<= result .<= 1.0)

    ns = getfield.(X_vec, :n)
    expected_reps = [calc_power_reps(target_mcse, min_reps, calc_power_t(X[i, 1], ns[i], ns[i], X[i, 3])) for i in 1:2]
    expected = calc_power_t_simulated.(
        X[:, 1], ns, ns, X[:, 3], expected_reps;
        rng=Random.Xoshiro(7),
    )
    @test result == expected

    # reproducible from a fixed seed
    @test outcome.(f.(X_vec; rng=Random.Xoshiro(7))) == result

    # Reps vary per point here, and the output carries the ones actually run -- that is
    # what makes the noise the GP sees point-specific.
    outputs = f.(X_vec; rng=Random.Xoshiro(7))
    @test getfield.(outputs, :reps) == expected_reps
    @test outcome_noise_var.(outputs) == power_noise_var.(result, expected_reps)
end

@testset "PowerTOutput reports the MCSE its GP noise uses, and its replications" begin
    p_hat = [0.3, 0.8]
    Y = PowerTOutput.(p_hat, 16)
    @test outcome_mcse.(Y) ≈ sqrt.(power_noise_var.(p_hat, 16))
    @test outcome_reps.(Y) == [16, 16]
    # The deterministic variants report neither.
    deterministic = PowerTOutput(0.3, nothing)
    @test outcome_mcse(deterministic) === nothing && outcome_reps(deterministic) === nothing
end

@testset "power_t y-functions ignore PowerTInput4's irrelevant dimension" begin
    X_t = [0.3 20.4 0.05 0.7; 0.5 30.6 0.01 1.2]
    X_vec = [PowerTInput4(X_t[i, 1], round(Int, X_t[i, 2]), X_t[i, 3], X_t[i, 4]) for i in 1:size(X_t, 1)]

    @test getfield.(X_vec, :n) == [20, 31]

    @test outcome.(power_t(:analytical).(X_vec)) ==
          calc_power_t.(X_t[:, 1], [20, 31], [20, 31], X_t[:, 3])

    # changing only `irrelevant` doesn't change the outcome
    X_vec_shifted = [PowerTInput4(x.d, x.n, x.alpha, x.irrelevant + 10.0) for x in X_vec]
    @test outcome.(power_t(:analytical).(X_vec)) ==
          outcome.(power_t(:analytical).(X_vec_shifted))
end

@testset "power_t(:simulated) on PowerTInput4 matches the scalar implementation" begin
    X = [0.5 20.4 0.05 0.1; 0.3 15.6 0.01 0.9]
    n_reps = 300
    f = power_t(:simulated; n_reps=n_reps)

    X_vec = [PowerTInput4(X[i, 1], round(Int, X[i, 2]), X[i, 3], X[i, 4]) for i in 1:size(X, 1)]
    result = outcome.(f.(X_vec; rng=Random.Xoshiro(3)))

    @test length(result) == 2
    @test all(0.0 .<= result .<= 1.0)
    @test getfield.(X_vec, :n) == [20, 16]

    expected = calc_power_t_simulated.(
        X[:, 1], [20, 16], [20, 16], X[:, 3], n_reps;
        rng=Random.Xoshiro(3),
    )
    @test result == expected
end
