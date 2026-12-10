## SobolExactExample: the robustness check of SobolExample's sparse GP. Its two graded designs,
## noise-free and noisy, with the exact GP, up to the largest size that one can fit.
##
## Every job is the study's job of the same design and job id, with the same training data and
## test points: `build_job_list` numbers the sizes in order, so leaving out the largest keeps the
## ids of the others. The config ids differ, so the results have a folder of their own,
## data/SobolExactExample/. See README.md, "Exact GP check of the Sobol example".

using SimulationStrategies

checked_designs = (:graded_noise_free, :graded_noisy)
max_exact_size = 4   # with 7 factors, 4^7 = 16384 training points

study = load_example(joinpath(@__DIR__, "SobolExample.jl"))

designs() = [StudyConfig(config; n_per_dim=first(config.n_per_dim):max_exact_size) => truth
             for (config, truth) in study.designs() if config.design_tag in checked_designs]

## The study's primary surrogate, fitted exactly: Matérn-5/2, known noise plus a nugget.
fit_configs(training_data) = FitConfig[FitGPConfig(; kernel_functions=[Matern52Kernel])]

## A job has one fit, so `run_job` gives it all the CPUs as BLAS threads. With 8, the fits of the
## largest size took 5 to 13 hours (gp_calibration on the pilot, December 2026). The smaller
## size takes minutes on one.
Example(;
    designs,
    y_factory=study.y_factory,
    fit_configs,
    sobol=study.sobol,
    sbatch=m -> m == max_exact_size ? "--partition=long --cpus-per-task=8 --mem=48G --time=2-00:00:00" :
                                      "--cpus-per-task=1 --mem=8G --time=02:00:00",
)
