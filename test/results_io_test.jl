using Test
using DataFrames
using SimulationStrategies
using SimulationStrategies: read_job_results
using SimulationStrategies: RESULT_TABLE_KEYS, write_result_tables

function results_io_job(job_id, dim_size, DOE, y_kind)
    job = SimulationJob(job_id, dim_size, 1, DOE, y_kind, "abc")
    X = [PowerTInput(0.5, 50, 0.05)]
    Y = SimulationStrategies.PowerTOutput.([0.3], nothing)
    return SimulationData(X, Y, job)
end

@testset "read_job_results visits every job file, in the form tabulate_evaluations takes" begin
    mktempdir() do dir
        tds = [results_io_job(1, 3, :grid_even, :analytical), results_io_job(2, 3, :random, :simulated)]
        for td in tds
            SimulationStrategies.JLD2.jldsave(joinpath(dir, "job_$(td.job.job_id).jld2");
                training_data_point=td, fit_results=Dict{Any,SurrogateEvaluation}(), config_id="abc")
        end
        seen = collect(read_job_results([dir]))
        @test [r.training_data.job for r in seen] == [td.job for td in tds]
        @test all(r -> isempty(r.fit_results), seen)
    end
end

## Two designs: the budget design's jobs have replications, the other's not. The budget
## design's config id is all digits, which CSV would read as a number.
function results_io_tables()
    designs = DataFrame(config_id=["000000000123", "abcdef012345"], design_tag=["budget_64", "full"])
    jobs = DataFrame(config_id=["000000000123", "abcdef012345"], job_id=[1, 1], DOE=[:random, :lhs],
        n_per_dim=[2, 3], run=[1, 1], y_kind=[:simulated, :simulated], n_emp=[8, missing])
    fits = DataFrame(config_id=["000000000123", "abcdef012345"], job_id=[1, 1], kernel=[:Matern52Kernel, :xgboost],
        metric=[:RMSE, :RMSE], value=[0.1, 1 / 3])
    sobol = DataFrame(config_id=["abcdef012345", "abcdef012345"], job_id=[1, 1], kernel=[:xgboost, :xgboost],
        index=[:S1, :S2], factor=["d", "d"], factor2=[missing, "n"], value=[0.5, 0.1], n_samples=[16, 16])
    local_comparison = DataFrame(config_id=["abcdef012345"], job_id=[1], job_id_grid=[1], kernel=[:xgboost],
        win_rate=[0.6])
    test_sets = DataFrame(test_set=["full", "budget"], run=[1, 1], reference_nrmse=[0.004, 0.01])
    binned_errors = DataFrame(config_id=["000000000123", "000000000123"], DOE=[:random, :random], n_per_dim=[2, 2],
        kernel=[:Matern52Kernel_het, :Matern52Kernel_het], factor=["d", "d"], factor2=["n", "n"],
        x=[0.1, 0.3], y=[20.0, 20.0], n=[12, 9], rmse=[0.02, 1 / 30])
    return (; designs, jobs, fits, sobol, local_comparison, test_sets, binned_errors)
end

@testset "write_result_tables and load_results round-trip the summary tables through CSV" begin
    mktempdir() do dir
        tables = results_io_tables()
        write_result_tables(dir; tables...)
        @test Set(readdir(dir)) == Set(["designs.csv", "jobs.csv", "fits.csv", "sobol.csv", "local_comparison.csv",
            "test_sets.csv", "binned_errors.csv"])

        # Same values and column types: ids stay text, labels come back as Symbols, floats exact.
        loaded = load_results(dir)
        for name in keys(tables)
            @test isequal(loaded[name], sort(tables[name], intersect(RESULT_TABLE_KEYS[name], propertynames(tables[name]))))
        end
        @test eltype(loaded.designs.config_id) == String
        @test eltype(loaded.fits.kernel) == Symbol

        # A table that is absent now has its file removed, not left from an earlier run.
        write_result_tables(dir; tables.designs, tables.jobs, tables.fits)
        @test load_results(dir).sobol === nothing && load_results(dir).local_comparison === nothing &&
              load_results(dir).test_sets === nothing && load_results(dir).binned_errors === nothing
    end
    mktempdir() do dir
        @test_throws ErrorException load_results(dir)
    end
end

@testset "results_by_design joins the job columns onto every row, one table per design" begin
    tables = results_io_tables()
    (; fit_results, sobol_results, local_results, binned_results) = results_by_design(tables)
    @test Set(keys(fit_results)) == Set(["budget_64", "full"])
    # The binned errors have no job: they are split by design only.
    @test collect(keys(binned_results)) == ["budget_64"] && binned_results["budget_64"].rmse == tables.binned_errors.rmse

    budget = fit_results["budget_64"]
    @test (budget.DOE, budget.n_per_dim, budget.n_emp, budget.value) == ([:random], [2], [8], [0.1])
    # A job column missing throughout a design is left out of that design's table.
    @test !hasproperty(fit_results["full"], :n_emp)
    @test !hasproperty(budget, :design_tag)

    @test collect(keys(sobol_results)) == ["full"]
    @test sobol_results["full"].DOE == [:lhs, :lhs]
    # The comparison rows get their job's design coordinates, like the fits.
    @test collect(keys(local_results)) == ["full"]
    @test (local_results["full"].DOE, local_results["full"].n_per_dim, local_results["full"].run) == ([:lhs], [3], [1])
    @test !hasproperty(local_results["full"], :design_tag)
end

@testset "results_by_design leaves out the fits that did not converge" begin
    tables = results_io_tables()
    converged_rows = DataFrame(config_id=["000000000123", "abcdef012345"], job_id=[1, 1],
        kernel=[:Matern52Kernel, :xgboost], metric=[:converged, :converged], value=[1.0, 0.0])
    (; fit_results, sobol_results, local_results) =
        results_by_design(merge(tables, (fits=vcat(tables.fits, converged_rows),)))
    # The budget design's fit converged: kept, without its converged row.
    @test fit_results["budget_64"].metric == [:RMSE]
    # The other design's only fit did not: its metrics, Sobol indices and win rate are left out.
    @test !haskey(fit_results, "full") && isempty(sobol_results) && isempty(local_results)

    # A win rate also needs the grid's fit to have converged.
    grid_failed = DataFrame(config_id=["abcdef012345"], job_id=[2], kernel=[:xgboost], metric=[:converged], value=[0.0])
    local_comparison = DataFrame(config_id=["abcdef012345"], job_id=[1], job_id_grid=[2], kernel=[:xgboost], win_rate=[0.6])
    results = results_by_design(merge(tables, (fits=vcat(tables.fits, grid_failed), local_comparison)))
    @test haskey(results.fit_results, "full") && isempty(results.local_results)
end
