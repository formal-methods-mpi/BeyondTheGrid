using Test, Logging

# The pipeline's @info messages are for the cluster logs; here only warnings show.
global_logger(ConsoleLogger(stderr, Logging.Warn))

println("Starting tests")
ti = time()

@testset "SimulationStrategies tests" begin
    include("study_test.jl")
    include("data_test.jl")
    include("results_io_test.jl")
    include("doe_test.jl")

    include(joinpath("surrogates", "gp_hyperparameters_test.jl"))
    include(joinpath("surrogates", "gp_loss_test.jl"))
    include(joinpath("surrogates", "gp_gradients_test.jl"))
    include(joinpath("surrogates", "gp_test.jl"))
    include(joinpath("surrogates", "sparse_gp_test.jl"))
    include(joinpath("surrogates", "early_stopping_test.jl"))
    include(joinpath("surrogates", "xgboost_test.jl"))
    include(joinpath("surrogates", "neuralNet_test.jl"))
    include(joinpath("surrogates", "interface_test.jl"))

    include("evaluation_test.jl")
    include("summarize_test.jl")
    include("sensitivity_test.jl")
    include("pipeline_test.jl")
    include("precision_test.jl")

    include(joinpath("examples", "power_t_test.jl"))
    include(joinpath("examples", "power_ancova_test.jl"))
    include(joinpath("examples", "correlation_test.jl"))
    include(joinpath("examples", "sobol_test.jl"))

    include("walkthrough_test.jl")
    include("precompile_exec_test.jl")
end

ti = time() - ti
println("\nTest took total time of:")
println(round(ti / 60, digits=3), " minutes")
