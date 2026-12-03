# Builds a PackageCompiler sysimage from the packages run_single_job.jl's pipeline actually
# loads (SimulationStrategies and its `using`s, plus JLD2/KernelFunctions/Random, which the
# example files and the smoke test load directly). Project.toml holds just those, so this list
# should track it closely; it stays explicit because anything missing from here falls
# through to a depot cache lookup at job time, which is the fragile path on a read-only
# image. Run during Apptainer image construction (%post), not at job runtime.
#
# The sysimage is written to /usr/local/share/julia/sys.so.
# At runtime: julia --sysimage /usr/local/share/julia/sys.so ...

using Pkg, PackageCompiler

project = "/opt/project"
packages = [
    # The package itself. Baking it in means `using SimulationStrategies` resolves
    # straight out of sys.so at job time instead of going through a depot cache
    # lookup -- which is the step that has to revalidate every .ji/.so against the
    # node's CPU, and the step that fails with EROFS when it decides to rebuild.
    # Cost: any change to src/ requires rebuilding the image.
    :SimulationStrategies,
    :JLD2, :KernelFunctions, :Random,                            # the example files and the smoke test
    :Reexport, :LinearAlgebra, :Statistics, :DataFrames,          # SimulationStrategies.jl
    :Distributions,
    :ParameterHandling, :AbstractGPs,
    :Optim, :Zygote, :StaticArrays, :QuadGK, :Distributed,
    :StatsBase,                                                         # src/examples/correlation.jl
]

@info "Building sysimage for: $(join(packages, ", "))"

create_sysimage(
    packages;
    sysimage_path              = "/usr/local/share/julia/sys.so",
    precompile_execution_file  = "/precompile_exec.jl",   # copied to / by the sysimage .def
    project                    = project,
    cpu_target                 = "generic",   # maximise portability across cluster nodes
    # Flags for the child julia that does the "compiling incremental system image" step,
    # the build's memory peak. The heap hint makes its GC collect early instead of letting
    # garbage pile up to the machine's limit; without it the build gets OOM-killed (SIGTERM
    # to the parent, no Julia error) on a 16 GB WSL2 VM. Costs a little build time.
    sysimage_build_args        = `--heap-size-hint=10G`,
)

@info "Sysimage written to /usr/local/share/julia/sys.so"
