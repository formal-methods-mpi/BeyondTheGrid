## Module to run at beginning of scripts so everything needed is available
module SimulationStrategies

using Reexport
@reexport using Random, KernelFunctions, LinearAlgebra, Statistics, DataFrames
using Distributions, ParameterHandling, AbstractGPs, Optim, Zygote, StaticArrays
using QuadGK
using GlobalSensitivity, QuasiMonteCarlo
import StatsBase
using SpecialFunctions: loggamma
using Roots: find_zero, A42
import XGBoost
import Flux
import NLSolversBase
import SHA
import JLD2
import CSV
import Distributed

include("study.jl")
include("data.jl")
include("results_io.jl")
include("doe.jl")
# Before the surrogates: their fit/evaluate signatures name SobolConfig.
include("sensitivity.jl")
# Surrogates
include("surrogates/gp_hyperparameters.jl")
include("surrogates/interface.jl")
include("surrogates/gp_gradients.jl")
include("surrogates/gp_loss.jl")
include("surrogates/gp.jl")
include("surrogates/sparse_gp.jl")
include("surrogates/early_stopping.jl")
include("surrogates/xgboost.jl")
include("surrogates/neuralNet.jl")
include("examples/power_t.jl")
include("examples/power_ancova.jl")
include("examples/correlation.jl")
include("examples/sobol.jl")
# Results
include("evaluation.jl")
include("summarize.jl")
# The precision criterion of the sequential replication (before pipeline.jl: `Example` uses it).
include("precision.jl")
# The shared bodies of the Slurm scripts, and the Example each example file defines.
include("pipeline.jl")

export SimulationInput, SimulationOutput, outcome
export StudyConfig, config_fingerprint, config_id, replications, SimulationJob, build_job_list, rng_purpose, job_rngs
export SimulationData, training_data_key, build_training_data, build_training_data_per_job, build_test_data
export Standardization, standardize, inputs_to_matrix, X_to_svectors
export load_results, results_by_design, load_config

export build_doe, build_grid_doe, build_random_doe, build_lhs_doe

export FitConfig, FitGPConfig, FitSparseGPConfig, FitXGBoostConfig, KernelHyperparameters
export fit_and_evaluate, predict_surrogate, evaluate_surrogate, gp_result_key, GPSurrogate
export build_gp_prior, find_hyperparameters, sample_hyperparameter_divs, build_hyperparameter_sets, as_namedtuple
export FitNeuralNetConfig

export SobolIndices, SobolConfig, DEFAULT_SOBOL_SAMPLES

export calc_power_t, calc_power_t_jump, calc_power_t_hole
export PowerTInput, PowerTInput4, power_t

export calc_power_ancova
export PowerAncovaInput, power_ancova

export SOBOL_G_DIM, SOBOL_G_LOWER, SOBOL_G_UPPER, SOBOL_G_A_PRESETS, SOBOL_G_ALPHA
export sobol_g_star_indices, sobol_g_star_shift, sobol_g_star

export CorrelationInput, CorrelationOutput, spearman_brown_reliability, correlation_mse, correlation_mse_variants, CORRELATION_TOTAL_ITEMS

export SurrogateEvaluation, error_metrics, pointwise_errors
export tabulate_evaluations, sobol_result_rows
export summarize_runs, summarize_sobol_runs, summarize_ratio_runs, summarize_difference_runs
export PrecisionSettings

export pilot, summarize_benchmark, slurm_hours, slurm_gb
export datadir, Example, load_example, PrebuiltTestSet, build_prebuilt_test_set, build_sobol_reference, prepare_jobs, job_y_function, anova_sobol_rows, true_sobol_indices
export default_fit_configs
export write_design, write_job_list, run_job, summarize_results, next_batch

end
