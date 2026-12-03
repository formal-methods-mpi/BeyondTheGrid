## PowerANCOVAPilot: every design of PowerANCOVAExample once, with other seeds, to test and time the
## pipeline before the study runs. See README.md, "Pilot and benchmark".

using SimulationStrategies

pilot(load_example(joinpath(@__DIR__, "PowerANCOVAExample.jl")))
