## Runs while image.sif is built (`precompile_execution_file` in build_sysimage.jl), so that the
## sysimage holds what every job would otherwise compile, above all the first Zygote and Flux
## calls. Runs each example's own fit configs on tiny data, one design per y_kind and input type,
## since those are the separate code paths. test/precompile_exec_test.jl runs this file:
## PackageCompiler aborts the build if it fails.

using SimulationStrategies

examples_dir = joinpath(pkgdir(SimulationStrategies), "slurm", "julia_scripts", "examples")
examples = load_example.(readdir(examples_dir; join=true))

## The loop is a statement of its own, because it could not call what load_example has defined
## while the loop was already running.
for example in examples
    designs = unique(((config, _),) -> (typeof(config.lower_bounds), config.y_kind), example.designs())
    for (design, truth) in designs
        config = StudyConfig(design; n_per_dim=2:2, n_training_runs=1, n_test_points=2)
        test_truth = truth isa Symbol ? ((x; rng) -> example.test_sets[truth].truth(x; rng)[truth]) : truth
        test_data = build_test_data(config, config.n_test_points, test_truth)
        for job in build_job_list(config)   # one per DOE
            training_data = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
            job.DOE === :random || continue
            ## The fits take the time: on the 128 points of Sobol's smallest grid the sparse GP
            ## runs for hours. Eight random points reach the same code (a grid's first eight
            ## would leave constant columns).
            tiny_data = SimulationData(training_data.X[1:8], training_data.Y[1:8], job)
            for fit_config in example.fit_configs(tiny_data)
                fit_and_evaluate(tiny_data, test_data, fit_config; sobol=SobolConfig(config; n_samples=2^4))
            end
        end
    end
end
