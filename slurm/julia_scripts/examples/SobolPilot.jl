## SobolPilot: every design of SobolExample once, with other seeds, to test and time the
## pipeline before the study runs. See README.md, "Pilot and benchmark".

using SimulationStrategies

pilot(load_example(joinpath(@__DIR__, "SobolExample.jl")))
