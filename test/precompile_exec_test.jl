## Runs apptainer/precompile_exec.jl, which only the image build runs otherwise, so that a change
## to the package or an example file cannot break the build unnoticed.
using Test, Logging

@testset "image build: precompile script" begin
    # Its fits on eight points warn; only whether the script runs matters here.
    @test (with_logger(NullLogger()) do
        Base.include(Module(), joinpath(@__DIR__, "..", "apptainer", "precompile_exec.jl"))
    end; true)
end
