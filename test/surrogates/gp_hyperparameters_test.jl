@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
@testset "KernelHyperparameters derives ARD starts from the data" begin
    xs = [1.0 2.0; 3.0 4.0]
    y = [0.5, 1.5]
    hyperparameters = KernelHyperparameters(xs, y, ℓ_div=4.0, noise_div=5.0)
    expected_signal_variance = var(y)

    @test parameter_value(hyperparameters.σ2) ≈ expected_signal_variance
    @test isapprox(
        parameter_value(hyperparameters.ℓ),
        sqrt.(vec(var(xs; dims=1))) / 4.0,
    )
    @test parameter_value(hyperparameters.noise_var) ≈ expected_signal_variance / 5.0^2

    scalar_lengthscale = KernelHyperparameters(1.0, 2.0, 3.0)
    @test parameter_value.(scalar_lengthscale.ℓ) == [2.0]
end

@testset "sample_hyperparameter_divs is reproducible and respects its search box" begin
    first_sample = exact_gp_divs(20212, 20)
    second_sample = exact_gp_divs(20212, 20)

    @test first_sample == second_sample
    @test length(first_sample) == 20
    @test all(divs -> 1.0 <= divs[1] <= 10.0, first_sample)
    @test all(divs -> 2.0 <= divs[2] <= 100.0, first_sample)
    # A Latin hypercube on log scale: one start in each of the 20 strata of log(noise_div).
    @test sort(ceil.(Int, 20 .* log.(getindex.(first_sample, 2) ./ 2.0) ./ log(50.0))) == 1:20

    custom_box = sample_hyperparameter_divs(Random.Xoshiro(20212), 20; ℓ_div_bounds=(0.25, 1.0), noise_div_bounds=(3.0, 4.0))
    @test all(divs -> 0.25 <= divs[1] <= 1.0, custom_box)
    @test all(divs -> 3.0 <= divs[2] <= 4.0, custom_box)
end

@testset "each fit config draws its starts from its own divisor box" begin
    exact = FitGPConfig(; hyperparameter_seed=Random.Xoshiro(5), n_hyperparameter_starts=4)
    sparse = FitSparseGPConfig(; hyperparameter_seed=Random.Xoshiro(5), n_hyperparameter_starts=4)

    # The exact GP keeps the documented box, and the config's seed is snapshotted, so the
    # same config draws the same starts twice.
    @test sample_hyperparameter_divs(exact) == exact_gp_divs(5, 4)
    @test sample_hyperparameter_divs(exact) == sample_hyperparameter_divs(exact)

    # The sparse GP starts at lengthscales of at least one standardized unit (ℓ = sd / ℓ_div).
    sparse_box = SimulationStrategies.hyperparameter_div_bounds(sparse)
    @test sparse_box.ℓ_div_bounds[2] <= 1.0
    @test all(divs -> sparse_box.ℓ_div_bounds[1] <= divs[1] <= sparse_box.ℓ_div_bounds[2], sample_hyperparameter_divs(sparse))
    @test sample_hyperparameter_divs(sparse) != sample_hyperparameter_divs(exact)
end

@testset "build_hyperparameter_sets applies every divisor pair" begin
    xs = [1.0 2.0; 3.0 4.0]
    y = [0.5, 1.5]
    hyperparameter_divs = [[2.0, 5.0], [4.0, 10.0]]

    sets = build_hyperparameter_sets(xs, y, hyperparameter_divs)

    @test length(sets) == 2
    @test all(s -> s isa KernelHyperparameters, sets)
    @test parameter_value(sets[1].σ2) ≈ var(y)
    @test parameter_value.(sets[1].ℓ) ≈ sqrt.(vec(var(xs; dims=1))) / 2.0
    @test parameter_value(sets[1].noise_var) ≈ var(y) / 5.0^2
    @test parameter_value.(sets[2].ℓ) ≈ sqrt.(vec(var(xs; dims=1))) / 4.0
    @test parameter_value(sets[2].noise_var) ≈ var(y) / 10.0^2
end

@testset "function-level non-convergence logging warns only for the selected failed fit" begin
    set_single_blas_thread!()

    xs_vec, y_s, _ = small_standardized_training_set()
    Xmat_s = permutedims(reduce(hcat, xs_vec))
    hyper_sets = build_hyperparameter_sets(Xmat_s, y_s, [[5.0, 10.0]])

    @testset "log_nonconvergence warns with the chosen run's diagnostics" begin
        # Cap the optimizer at one iteration so Optim genuinely fails its convergence test.
        θ, res = SimulationStrategies.optimize_loss_analytic(
            xs_vec, y_s, hyper_sets[1], Matern52Kernel; maxiter=1,
        )
        @test !Optim.converged(res)

        @test_logs (:warn, r"did not converge") SimulationStrategies.log_nonconvergence(
            (n_per_dim=2, DOE=:grid_even, run=7), Matern52Kernel, 1,
            hyper_sets[1], θ, res; gradient=:analytic,
        )
    end

end
