## SobolExactPilot: every design of SobolExactExample once, with other seeds, to test and time the
## exact fits before the study runs. See README.md, "Pilot and benchmark".

using SimulationStrategies

pilot(load_example(joinpath(@__DIR__, "SobolExactExample.jl")))
