using Test
using Random
using SimulationStrategies
using SimulationStrategies: to_input, inputs_from_matrix, inputs_from_unit_cube, box, _integer_grid_levels
using StatsBase: countmap

struct TestInput1 <: SimulationInput
        x1::Float64
    end

struct TestInput <: SimulationInput
        x1::Float64
        x2::Float64
    end

struct TestInput3 <: SimulationInput
        x1::Float64
        x2::Float64
        x3::Float64
    end

struct TestMixedInput <: SimulationInput
        integer::Int
        continuous::Float64
    end

struct TestIntInput <: SimulationInput
        x1::Int
        x2::Int
        x3::Float64
    end

## Helpers ---------------------------------------------------------------------

@testset "to_input" begin
    @test to_input(TestInput, [1.0, 2.0]) == TestInput(1.0, 2.0)
    @test to_input(TestInput3, [1.0, 2.0, 3.0]) == TestInput3(1.0, 2.0, 3.0)
    @test to_input(TestMixedInput, [1.5, 2.5]) == TestMixedInput(2, 2.5)

X = [29.6 0.5;
     40.2 0.8]

    @test inputs_from_matrix(TestMixedInput, X) == [TestMixedInput(30, 0.5), TestMixedInput(40, 0.8)]

end

@testset "box gives the bounds as Float64 vectors" begin
    @test box(TestMixedInput(2, 0.0), TestMixedInput(6, 1.0)) == ([2.0, 0.0], [6.0, 1.0])
    @test box(TestMixedInput(2, 0.0), TestMixedInput(2, 0.0)) == ([2.0, 0.0], [2.0, 0.0])   # lo == up is fine
end

@testset "inputs_from_unit_cube maps [0, 1] onto the bounds, one equal bin per integer level" begin
    lb, ub = TestMixedInput(2, 10.0), TestMixedInput(6, 20.0)   # integer field: levels 2..6, m = 5
    m = 5

    # the corners land on the bounds; u == 1 stays in the top level instead of ub + 1
    @test inputs_from_unit_cube([0.0 0.0; 1.0 1.0], lb, ub) ==
          [TestMixedInput(2, 10.0), TestMixedInput(6, 20.0)]

    @test inputs_from_unit_cube([0.0 0.5], lb, ub) == [TestMixedInput(2, 15.0)]

    # m = 5 bins of width 0.2: [0, 0.2) → 2, [0.2, 0.4) → 3, …, [0.8, 1) → 6.
    # Check each bin's start, centre and end; at the ends, rescale-and-round would
    # give the neighbouring level. The ends sit 1e-9 inside the bin, because whether
    # m * (k / m) is exactly k depends on floating-point rounding.
    for k in 0:(m - 1), u in (k / m + 1e-9, (k + 0.5) / m, (k + 1) / m - 1e-9)
        @test only(inputs_from_unit_cube([u 0.0], lb, ub)).integer == 2 + k
    end

    # binned, u = 0.15 is in the first bin; scaled and rounded, it would be 3 (2 + 4 * 0.15 = 2.6)
    @test only(inputs_from_unit_cube([0.15 0.0], lb, ub)).integer == 2
end

## build_grid_doe --------------------------------------------------------------

@testset "build_grid_doe even and uneven: n_per_dim^p points spanning the bounds" begin
    n_per_dim = 3
    lower_bounds = CorrelationInput(0.0, 100, 0.01, -12.0)
    upper_bounds = CorrelationInput(1.0, 200, 0.1, 909.0)
    lower_bounds_vec = [0.0, 100, 0.01, -12.0]
    upper_bounds_vec = [1.0, 200, 0.1, 909.0]
    rng = Random.Xoshiro(2024)

    doe_grid_even = build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=true)
    @test rng == Random.Xoshiro(2024) # no randomness inside

    doe_grid_uneven = build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=false)

    doe_grid_even_mat = SimulationStrategies.inputs_to_matrix(doe_grid_even)
    doe_grid_uneven_mat = SimulationStrategies.inputs_to_matrix(doe_grid_uneven)

    @test size(doe_grid_even_mat) == (n_per_dim^length(lower_bounds_vec), length(lower_bounds_vec))
    @test minimum(doe_grid_even_mat, dims=1)[:] == lower_bounds_vec
    @test maximum(doe_grid_even_mat, dims=1)[:] == upper_bounds_vec

    @test size(doe_grid_uneven_mat) == (n_per_dim^length(lower_bounds_vec), length(lower_bounds_vec))
    @test rng != Random.Xoshiro(2024) # randomness inside

    ## bounds are respected:
    @test minimum(doe_grid_uneven_mat, dims=1)[:] == lower_bounds_vec
    @test maximum(doe_grid_uneven_mat, dims=1)[:] == upper_bounds_vec
    @test size(unique(doe_grid_uneven_mat, dims=1)) == size(doe_grid_uneven_mat) # all points unique

end

@testset "build_grid_doe even-spacing produces linearly spaced values" begin
    doe = build_grid_doe(Random.Xoshiro(1), TestInput(0.0, 10.0), TestInput(1.0, 20.0), 3; even_spacing=true)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)

    @test sort(unique(doe_mat[:, 1])) ≈ [0.0, 0.5, 1.0]
    @test sort(unique(doe_mat[:, 2])) ≈ [10.0, 15.0, 20.0]
end

@testset "build_grid_doe handles 1D input" begin
    doe = build_grid_doe(Random.Xoshiro(1), TestInput1(0.0), TestInput1(1.0), 4; even_spacing=true)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)

    @test size(doe_mat) == (4, 1)
    @test sort(doe_mat[:, 1]) ≈ collect(range(0.0, 1.0, length=4))
end

@testset "build_grid_doe accepts lo == up (zero-width dimension)" begin
    doe = build_grid_doe(Random.Xoshiro(1), TestInput(0.0, 0.0), TestInput(1.0, 0.0), 3; even_spacing=true)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)

    @test size(doe_mat) == (9, 2)
    @test all(doe_mat[:, 2] .== 0.0)
    @test sort(unique(doe_mat[:, 1])) ≈ [0.0, 0.5, 1.0]
end

@testset "build_grid_doe uneven with n_per_dim = 2 is the corners alone, no RNG draws" begin

    rng = Random.Xoshiro(2024)

    grid = build_grid_doe(rng, TestInput(0.0, 10.0), TestInput(1.0, 20.0), 2; even_spacing=false)

    @test grid == [TestInput(0.0, 10.0), TestInput(1.0, 10.0), TestInput(0.0, 20.0), TestInput(1.0, 20.0)]
    @test rng == Random.Xoshiro(2024) # no randomness inside
end

@testset "_integer_grid_levels: both endpoints plus distinct integers in between" begin
    for seed in 1:10, n_per_dim in 2:7
        levels = _integer_grid_levels(Random.Xoshiro(seed), 2, 8, n_per_dim)

        @test length(levels) == n_per_dim
        @test first(levels) == 2 && last(levels) == 8
        @test issorted(levels) && allunique(levels)
    end

    @test _integer_grid_levels(Random.Xoshiro(1), 2, 3, 2) == [2, 3]   # nothing in between
    @test _integer_grid_levels(Random.Xoshiro(1), 2, 8, 7) == 2:8      # every integer taken
end

@testset "build_grid_doe uneven: integer levels are distinct and the grid has no duplicate points" begin
    lower_bounds = PowerAncovaInput(2, 20, 0.005, 1, 0.01)
    upper_bounds = PowerAncovaInput(8, 100, 0.1, 7, 0.05)

    for seed in 1:10, n_per_dim in 2:7
        doe = build_grid_doe(Random.Xoshiro(seed), lower_bounds, upper_bounds, n_per_dim; even_spacing=false)
        doe_mat = SimulationStrategies.inputs_to_matrix(doe)

        @test length(unique(doe_mat[:, 1])) == n_per_dim # G
        @test length(unique(doe_mat[:, 2])) == n_per_dim # n
        @test length(unique(doe_mat[:, 4])) == n_per_dim # P
        @test length(unique(doe)) == length(doe) == n_per_dim^5
    end
end

@testset "build_grid_doe uneven is reproducible with same seed" begin
    lb, ub = TestMixedInput(2, 0.0), TestMixedInput(8, 1.0)

    @test build_grid_doe(Random.Xoshiro(42), lb, ub, 5; even_spacing=false) ==
          build_grid_doe(Random.Xoshiro(42), lb, ub, 5; even_spacing=false)
end

## build_random_doe ------------------------------------------------------------

@testset "build_random_doe: n_total points within the bounds, advances the RNG" begin
    rng = Random.Xoshiro(42)
    lower_bounds = CorrelationInput(0.0, 100, 0.01, -0.5)
    upper_bounds = CorrelationInput(1.0, 200, 0.1, 0.5)
    lower_bounds_vec = [0.0, 100, 0.01, -0.5]
    upper_bounds_vec = [1.0, 200, 0.1, 0.5]
    n_points = 81

    doe_random = build_random_doe(rng, lower_bounds, upper_bounds, n_points)

    @test length(doe_random) == n_points
    @test rng != Random.Xoshiro(42) # ensure rng state is updated

    doe_random_mat = SimulationStrategies.inputs_to_matrix(doe_random)
    @test all(doe_random_mat .>= lower_bounds_vec')
    @test all(doe_random_mat .<= upper_bounds_vec')
end

@testset "build_random_doe is reproducible with same seed" begin
    lb, ub = TestInput(0.0, 10.0), TestInput(1.0, 20.0)

    @test build_random_doe(Random.Xoshiro(42), lb, ub, 10) ==
          build_random_doe(Random.Xoshiro(42), lb, ub, 10)

    lb_int, ub_int = TestMixedInput(2, 0.0), TestMixedInput(6, 10.0)   # integers 2..6
    @test build_random_doe(Random.Xoshiro(7), lb_int, ub_int, 50) ==
          build_random_doe(Random.Xoshiro(7), lb_int, ub_int, 50)
end

@testset "build_random_doe keeps Float64 fields continuous" begin
    lb, ub = TestInput(2.0, 0.0), TestInput(6.0, 10.0)
    lb_vec, ub_vec = [2.0, 0.0], [6.0, 10.0]

    doe = build_random_doe(Random.Xoshiro(7), lb, ub, 50)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)
    @test all(doe_mat .>= lb_vec')
    @test all(doe_mat .<= ub_vec')
    @test any(x -> x != round(x), doe_mat[:, 1])
end

@testset "build_random_doe integer fields stay in bounds and balance every level, edges included" begin
    # The bounds are the integer range itself; each level, edges included, gets an equal bin.
    lower_bounds = TestIntInput(2, 0, 0.01)   # x1 -> integers 2..6, x2 -> integers 0..10
    upper_bounds = TestIntInput(6, 10, 0.1)
    lower_bounds_vec = [2.0, 0.0, 0.01]
    upper_bounds_vec = [6.0, 10.0, 0.1]
    N = 20_000

    doe = build_random_doe(Random.Xoshiro(2026), lower_bounds, upper_bounds, N)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)

    # integer fields are integer-valued and stay within the original bounds
    for j in (1, 2)
        @test all(x -> x == round(x), doe_mat[:, j])
        @test all(lower_bounds_vec[j] .<= doe_mat[:, j] .<= upper_bounds_vec[j])
    end

    # every target integer is represented, including both edges
    @test sort(unique(doe_mat[:, 1])) == collect(2.0:6.0)
    @test sort(unique(doe_mat[:, 2])) == collect(0.0:10.0)

    # edges are not under-sampled: each integer's count is within ±5% of
    # the uniform expectation (N / number_of_levels)
    for (j, levels) in ((1, 2:6), (2, 0:10))
        expected = N / length(levels)
        for k in levels
            c = count(==(float(k)), doe_mat[:, j])
            @test 0.95 * expected <= c <= 1.05 * expected
        end
    end

    # continuous dim is untouched (still in [lo, hi], not rounded)
    @test all(0.01 .<= doe_mat[:, 3] .<= 0.1)
    @test any(x -> x != round(x), doe_mat[:, 3])
end

## build_lhs_doe ---------------------------------------------------------------

@testset "build_lhs_doe: n_total points within the bounds, advances the RNG" begin
    rng = Random.Xoshiro(123)
    lower_bounds = TestInput3(0.0, 100, 0.01)
    upper_bounds = TestInput3(1.0, 200, 0.1)
    lower_bounds_vec = [0.0, 100, 0.01]
    upper_bounds_vec = [1.0, 200, 0.1]
    n_points = 50
    doe_lhs = build_lhs_doe(rng, lower_bounds, upper_bounds, n_points)

    @test length(doe_lhs) == n_points
    @test rng != Random.Xoshiro(123) # ensure rng state is updated

    doe_lhs_mat = SimulationStrategies.inputs_to_matrix(doe_lhs)
    @test all(doe_lhs_mat .>= lower_bounds_vec')
    @test all(doe_lhs_mat .<= upper_bounds_vec')
end

@testset "build_lhs_doe is reproducible with same seed" begin
    lb, ub = TestInput(0.0, 10.0), TestInput(1.0, 20.0)

    @test build_lhs_doe(Random.Xoshiro(99), lb, ub, 10) ==
          build_lhs_doe(Random.Xoshiro(99), lb, ub, 10)

    # the design of the integer balance test below
    lb_int, ub_int = TestIntInput(2, 0, 0.01), TestIntInput(6, 10, 0.1)
    @test build_lhs_doe(Random.Xoshiro(99), lb_int, ub_int, 20_000) ==
          build_lhs_doe(Random.Xoshiro(99), lb_int, ub_int, 20_000)
end

@testset "build_lhs_doe puts exactly one point in each stratum, at its centre" begin
    lb = TestInput(0.0, 100.0)
    ub = TestInput(1.0, 200.0)
    lb_vec = [0.0, 100.0]
    ub_vec = [1.0, 200.0]
    n = 20
    doe_mat = SimulationStrategies.inputs_to_matrix(build_lhs_doe(Random.Xoshiro(7), lb, ub, n))

    midpoints = ((1:n) .- 0.5) ./ n
    for j in eachindex(lb_vec)
        normalized = (doe_mat[:, j] .- lb_vec[j]) ./ (ub_vec[j] - lb_vec[j])
        bins = clamp.(floor.(Int, normalized .* n), 0, n - 1)
        @test length(unique(bins)) == n # one point per stratum
        @test sort(normalized) ≈ midpoints # at the centre of its stratum (no jitter)
    end
end

@testset "build_lhs_doe integer fields stay in bounds and balance every level, edges included" begin
    lower_bounds = TestIntInput(2, 0, 0.01)
    upper_bounds = TestIntInput(6, 10, 0.1)
    lower_bounds_vec = [2.0, 0.0, 0.01]
    upper_bounds_vec = [6.0, 10.0, 0.1]
    N = 20_000

    doe = build_lhs_doe(Random.Xoshiro(99), lower_bounds, upper_bounds, N)
    doe_mat = SimulationStrategies.inputs_to_matrix(doe)

    for j in (1, 2)
        @test all(x -> x == round(x), doe_mat[:, j])
        @test all(lower_bounds_vec[j] .<= doe_mat[:, j] .<= upper_bounds_vec[j])
    end

    ## integer dims, so bounds should be the only ones selected ...
    @test sort(unique(doe_mat[:, 1])) == collect(2.0:6.0)
    @test sort(unique(doe_mat[:, 2])) == collect(0.0:10.0)


    ## ... and, by the LHS stratification, each level gets N / length(levels) points,
    ## up to rounding when N is not divisible by the number of levels.
    for (j, levels) in ((1, 2:6), (2, 0:10))
        expected = N / length(levels)
        counts = countmap(doe_mat[:, j])
        ## If expected is a non-integer, the levels can have 1 point difference:
        @test all(c -> floor(expected) <= c <= ceil(expected), values(counts))
    end
end

## build_doe -------------------------------------------------------------------

@testset "build_doe :grid_even / :grid_uneven" begin
    lower_bounds = TestInput(0.0, 10.0)
    upper_bounds = TestInput(1.0, 20.0)
    n_per_dim = 4

    grid_even = build_doe(:grid_even, Random.Xoshiro(7), lower_bounds, upper_bounds, n_per_dim)
    @test grid_even == build_grid_doe(Random.Xoshiro(7), lower_bounds, upper_bounds, n_per_dim; even_spacing=true)

    grid_uneven = build_doe(:grid_uneven, Random.Xoshiro(7), lower_bounds, upper_bounds, n_per_dim)
    @test grid_uneven == build_grid_doe(Random.Xoshiro(7), lower_bounds, upper_bounds, n_per_dim; even_spacing=false)
    @test grid_uneven != grid_even
    # the only difference is the interior levels: same size, same corners
    @test length(grid_uneven) == length(grid_even)
    @test extrema(x.x1 for x in grid_uneven) == extrema(x.x1 for x in grid_even)
end

@testset "build_doe draws :random and :lhs with as many points as the grid" begin
    lower_bounds = TestMixedInput(2, 0.0)
    upper_bounds = TestMixedInput(6, 1.0)
    n_per_dim = 5
    n_total = n_per_dim^fieldcount(TestMixedInput)

    @test build_doe(:random, Random.Xoshiro(2026), lower_bounds, upper_bounds, n_per_dim) ==
          build_random_doe(Random.Xoshiro(2026), lower_bounds, upper_bounds, n_total)
    @test build_doe(:lhs, Random.Xoshiro(99), lower_bounds, upper_bounds, n_per_dim) ==
          build_lhs_doe(Random.Xoshiro(99), lower_bounds, upper_bounds, n_total)
end

