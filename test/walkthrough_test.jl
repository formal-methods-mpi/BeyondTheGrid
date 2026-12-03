## Runs pipeline_walkthrough.jl, the starting point for reading the code, so it keeps up
## with the package.
using Test
using SimulationStrategies

@testset "pipeline walkthrough" begin
    walkthrough = @eval module Walkthrough end   # unlike Module(), it defines `include`
    redirect_stdout(devnull) do
        Base.include(walkthrough, joinpath(@__DIR__, "..", "pipeline_walkthrough.jl"))
    end
    @test outcome.(walkthrough.training_data.Y) == outcome.(walkthrough.Y)
    @test nrow(walkthrough.results.jobs) == length(walkthrough.jobs)
end
