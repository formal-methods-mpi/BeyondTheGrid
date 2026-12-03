using Test
using Random, Statistics
using SimulationStrategies
using SimulationStrategies: sobol_g_star_noise_sd, DOE_TYPES, SobolGInput, SobolGOutput, calc_sobol_g_star, outcome_noise_var

# Independent transcription of Saltelli et al. (2010), kept separate from
# calc_sobol_g_star so a slip in the implementation cannot cancel out here.
function reference_sobol_g_star(x, a, δ, α)
    prod(((1 + α[i]) * abs(2 * (x[i] + δ[i] - floor(x[i] + δ[i])) - 1)^α[i] + a[i]) / (1 + a[i]) for i in eachindex(x))
end

# The classic g-function of Sobol, the α = 1, δ = 0 special case.
reference_sobol_g(x, a) = prod((abs(4x[i] - 2) + a[i]) / (1 + a[i]) for i in eachindex(x))

random_sobol_input(rng) = SobolGInput(rand(rng, SOBOL_G_DIM)...)

@testset "calc_sobol_g_star matches the reference formulas" begin
    rng = Random.Xoshiro(7)
    for _ in 1:50
        x = rand(rng, SOBOL_G_DIM)
        a = rand(rng, SOBOL_G_DIM) .* 10
        δ = rand(rng, SOBOL_G_DIM)
        α = 0.5 .+ rand(rng, SOBOL_G_DIM) .* 2
        @test isapprox(calc_sobol_g_star(x, a, δ, α), reference_sobol_g_star(x, a, δ, α); rtol=1e-12)
        @test isapprox(calc_sobol_g_star(x, a, zeros(SOBOL_G_DIM), ones(SOBOL_G_DIM)), reference_sobol_g(x, a); rtol=1e-12)
        # The SobolGInput method is only a wrapper around the vector one.
        @test calc_sobol_g_star(SobolGInput(x...), a, δ, α) == calc_sobol_g_star(x, a, δ, α)
    end

    @test_throws ArgumentError calc_sobol_g_star(rand(rng, SOBOL_G_DIM), rand(rng, SOBOL_G_DIM - 1), rand(rng, SOBOL_G_DIM), ones(SOBOL_G_DIM))
end

@testset "g* is periodic in the shift and non-negative" begin
    rng = Random.Xoshiro(3)
    a = SOBOL_G_A_PRESETS.graded
    α = ones(SOBOL_G_DIM)
    for _ in 1:50
        x = rand(rng, SOBOL_G_DIM)
        δ = rand(rng, SOBOL_G_DIM)
        # Shifting by δ is the same as evaluating the unshifted function at frac(x + δ).
        @test isapprox(calc_sobol_g_star(x, a, δ, α), calc_sobol_g_star(mod.(x .+ δ, 1), a, zeros(SOBOL_G_DIM), α); rtol=1e-12)
        # A whole-number shift is no shift.
        @test isapprox(calc_sobol_g_star(x, a, δ .+ 1, α), calc_sobol_g_star(x, a, δ, α); rtol=1e-12)
        @test calc_sobol_g_star(x, a, δ, α) >= 0
    end

    # The unshifted vertex sits at 0.5 and, with a_i = 0, is a root of that factor.
    x = fill(0.5, SOBOL_G_DIM)
    @test calc_sobol_g_star(x, SOBOL_G_A_PRESETS.all_equal, zeros(SOBOL_G_DIM), α) == 0.0
    # Shifting by 0.5 moves the vertex to the boundary, so the centre is now a peak.
    @test isapprox(calc_sobol_g_star(x, SOBOL_G_A_PRESETS.all_equal, fill(0.5, SOBOL_G_DIM), α), 2.0^SOBOL_G_DIM; rtol=1e-12)
end

@testset "sobol_g_star_shift draws one Uniform(0, 1) shift per input" begin
    δ = sobol_g_star_shift(Random.Xoshiro(1))
    @test length(δ) == SOBOL_G_DIM
    @test all(0 .<= δ .< 1)
    @test sobol_g_star_shift(Random.Xoshiro(1)) == δ
    @test sobol_g_star_shift(Random.Xoshiro(2)) != δ
end

@testset "Analytic moments agree with Monte Carlo for every preset" begin
    rng = Random.Xoshiro(2024)
    n = 400_000
    X = rand(rng, n, SOBOL_G_DIM)
    for (name, a) in pairs(SOBOL_G_A_PRESETS), α in (ones(SOBOL_G_DIM), SOBOL_G_ALPHA)
        δ = sobol_g_star_shift(rng)
        g = [calc_sobol_g_star(view(X, i, :), a, δ, α) for i in 1:n]
        ind = sobol_g_star_indices(a, α)

        @test isapprox(mean(g), 1.0; atol=0.02)
        @test isapprox(var(g), ind.V; rtol=0.05)

        # First-order index of the first input from the conditional mean on bins; the
        # shift does not change it. Only checked where the index is large enough to
        # estimate this crudely.
        if ind.S1[1] > 0.1
            edges = range(0, 1, length=41)
            bin = clamp.(searchsortedlast.(Ref(edges), X[:, 1]), 1, 40)
            cond_means = [mean(g[bin .== b]) for b in 1:40]
            @test isapprox(var(cond_means; corrected=false) / var(g), ind.S1[1]; rtol=0.1)
        end
    end
end

@testset "sobol_g_star_indices has the documented structure" begin
    # Classic g-function: V_i = 1 / (3 (1 + a_i)^2).
    a = SOBOL_G_A_PRESETS.one_dominant
    ind = sobol_g_star_indices(a)
    Vi = 1 ./ (3 .* (1 .+ a) .^ 2)
    @test isapprox(ind.V, prod(1 .+ Vi) - 1; rtol=1e-12)
    @test isapprox(ind.S1, Vi ./ ind.V; rtol=1e-12)

    # Inert inputs carry nothing, total-order never falls below first-order, and the
    # interaction share grows with the number of active inputs across the presets --
    # under the study's shared curvature, which is what the presets are tuned for.
    @test all(ind.ST[5:end] .< 1e-3)
    @test all(ind.ST .>= ind.S1)
    first_order_share = [sum(sobol_g_star_indices(a, SOBOL_G_ALPHA).S1) for a in values(SOBOL_G_A_PRESETS)]
    @test issorted(first_order_share; rev=true)
    @test isapprox(first_order_share[1], 0.94; atol=0.01)
    @test isapprox(first_order_share[end], 0.18; atol=0.01)
    # With a common α, importance follows `a`: x1 is the dominant factor.
    @test argmax(sobol_g_star_indices(SOBOL_G_A_PRESETS.one_dominant, SOBOL_G_ALPHA).S1) == 1
    @test length(SOBOL_G_ALPHA) == SOBOL_G_DIM && all(>(0), SOBOL_G_ALPHA)

    # α enters only through V_i; α = 1 is the default.
    @test sobol_g_star_indices(a, ones(SOBOL_G_DIM)) == sobol_g_star_indices(a)
    @test sobol_g_star_indices(a, fill(2.0, SOBOL_G_DIM)).V > ind.V

    @test_throws ArgumentError sobol_g_star_indices(a, ones(SOBOL_G_DIM - 1))
end

@testset "sobol_g_star(:analytical) y-function wraps the scalar kernel" begin
    a = SOBOL_G_A_PRESETS.four_equal
    δ = sobol_g_star_shift(Random.Xoshiro(11))
    y = sobol_g_star(:analytical; a=a, δ=δ)
    rng = Random.Xoshiro(9)
    X = [random_sobol_input(rng) for _ in 1:5]
    outputs = y.(X)

    @test outputs isa Vector{SobolGOutput}
    @test outcome.(outputs) == calc_sobol_g_star.(X, Ref(a), Ref(δ), Ref(ones(SOBOL_G_DIM)))
    # An analytical value carries no noise to report.
    @test all(o -> outcome_noise_var(o) === nothing, outputs)
    # Deterministic: the rng keyword is accepted and ignored.
    @test outcome(y(X[1]; rng=Random.Xoshiro(1))) == outcome(y(X[1]))

    # The coefficients are frozen at construction.
    a_mut = copy(a)
    y_mut = sobol_g_star(:analytical; a=a_mut, δ=δ)
    before = outcome(y_mut(X[1]))
    a_mut[1] = 50.0
    @test outcome(y_mut(X[1])) == before

    # Defaults are the classic g-function.
    y_classic = sobol_g_star(:analytical; a=a)
    @test outcome(y_classic(X[1])) == reference_sobol_g(collect(getfield(X[1], i) for i in 1:SOBOL_G_DIM), a)

    @test_throws ArgumentError sobol_g_star(:unknown; a=a)
    @test_throws ArgumentError sobol_g_star(:analytical; a=a, n_reps=10)
    @test_throws ArgumentError sobol_g_star(:analytical; a=a, noise_ratio=0.5)
    @test_throws ArgumentError sobol_g_star(:analytical; a=a[1:end-1])
    @test_throws ArgumentError sobol_g_star(:analytical; a=a, α=zeros(SOBOL_G_DIM))
    @test_throws ArgumentError sobol_g_star(:analytical; a=-a .- 1)
end

@testset "sobol_g_star_noise_sd scales with the analytic sd of g*" begin
    for a in SOBOL_G_A_PRESETS
        @test sobol_g_star_noise_sd(a, 1.0) ≈ sqrt(sobol_g_star_indices(a).V)
        @test sobol_g_star_noise_sd(a, 0.5) ≈ 0.5 * sqrt(sobol_g_star_indices(a).V)
    end
    @test sobol_g_star_noise_sd(SOBOL_G_A_PRESETS.all_equal, 1.0, α=fill(2.0, SOBOL_G_DIM)) ≈
          sqrt(sobol_g_star_indices(SOBOL_G_A_PRESETS.all_equal, fill(2.0, SOBOL_G_DIM)).V)
    @test_throws ArgumentError sobol_g_star_noise_sd(SOBOL_G_A_PRESETS.graded, 0.0)
    @test_throws ArgumentError sobol_g_star_noise_sd(SOBOL_G_A_PRESETS.graded, -1.0)
end

@testset "sobol_g_star(:simulated) adds homoscedastic Monte Carlo noise around g*" begin
    a = SOBOL_G_A_PRESETS.graded
    δ = sobol_g_star_shift(Random.Xoshiro(3))
    n_reps, κ = 20, 0.5
    τ = sobol_g_star_noise_sd(a, κ)
    y = sobol_g_star(:simulated; a=a, δ=δ, n_reps=n_reps, noise_ratio=κ)

    @test_throws ArgumentError sobol_g_star(:simulated; a=a, noise_ratio=κ)          # n_reps missing
    @test_throws ArgumentError sobol_g_star(:simulated; a=a, n_reps=n_reps)           # noise_ratio missing
    @test_throws ArgumentError sobol_g_star(:simulated; a=a, n_reps=1, noise_ratio=κ)
    @test_throws ArgumentError sobol_g_star(:simulated; a=a, n_reps=n_reps, noise_ratio=0.0)

    x = random_sobol_input(Random.Xoshiro(5))
    g = calc_sobol_g_star(x, a, δ, ones(SOBOL_G_DIM))
    out = y(x; rng=Random.Xoshiro(7))
    @test out isa SobolGOutput
    @test out.reps == n_reps
    @test out.rep_var > 0
    @test outcome_noise_var(out) ≈ out.rep_var / n_reps
    # The same stream reproduces the draw; a fresh seed does not.
    @test outcome(y(x; rng=Random.Xoshiro(7))) == outcome(out)
    @test outcome(y(x; rng=Random.Xoshiro(8))) != outcome(out)

    # Over many training targets at the same point the mean is g* and the variance
    # of the targets is τ² / n_reps; the recorded MCSE estimates the same quantity.
    rng = Random.Xoshiro(11)
    outs = [y(x; rng=rng) for _ in 1:4000]
    ys = outcome.(outs)
    @test isapprox(mean(ys), g; atol=4 * τ / sqrt(n_reps * length(outs)))
    @test isapprox(var(ys), τ^2 / n_reps; rtol=0.1)
    @test isapprox(mean(outcome_noise_var.(outs)), τ^2 / n_reps; rtol=0.05)

    # Noise is homoscedastic: same spread where g* is small (vertex of every factor)
    # and where it is largest (peak of every factor).
    x_lo = SobolGInput(mod.(fill(0.5, SOBOL_G_DIM) .- δ, 1)...)
    x_hi = SobolGInput(mod.(fill(0.0, SOBOL_G_DIM) .- δ, 1)...)
    @test calc_sobol_g_star(x_lo, a, δ, ones(SOBOL_G_DIM)) < calc_sobol_g_star(x_hi, a, δ, ones(SOBOL_G_DIM))
    v_lo = var([outcome(y(x_lo; rng=rng)) for _ in 1:4000])
    v_hi = var([outcome(y(x_hi; rng=rng)) for _ in 1:4000])
    @test isapprox(v_lo, v_hi; rtol=0.15)

    # The simulated targets still work with the design pipeline's rng contract.
    X = build_doe(:lhs, Random.Xoshiro(2), SOBOL_G_LOWER, SOBOL_G_UPPER, 2)
    outs_doe = y.(X; rng=Random.Xoshiro(3))
    @test all(o -> o.reps == n_reps, outs_doe)
    @test all(v -> v > 0, outcome_noise_var.(outs_doe))

    # known_noise=false: the same means, no noise for the GP, and one replication is enough.
    y_unreported = sobol_g_star(:simulated; a=a, δ=δ, n_reps=n_reps, noise_ratio=κ, known_noise=false)
    @test outcome(y_unreported(x; rng=Random.Xoshiro(7))) == outcome(out)
    @test outcome_noise_var(y_unreported(x; rng=Random.Xoshiro(7))) === nothing
    @test outcome_noise_var(sobol_g_star(:simulated; a=a, n_reps=1, noise_ratio=κ, known_noise=false)(x; rng=Random.Xoshiro(7))) === nothing
end

@testset "Sobol g* design construction works for all DOE types" begin
    rng = Random.Xoshiro(2024)
    y = sobol_g_star(:analytical; a=SOBOL_G_A_PRESETS.one_dominant, δ=sobol_g_star_shift(rng))
    for doe in DOE_TYPES
        X = build_doe(doe, rng, SOBOL_G_LOWER, SOBOL_G_UPPER, 2)
        @test length(X) == 2^SOBOL_G_DIM
        @test eltype(X) == SobolGInput
        Xmat = SimulationStrategies.inputs_to_matrix(X)
        @test all(0 .<= Xmat .<= 1)
        gs = outcome.(y.(X))
        @test all(gs .>= 0.0)
    end
end
