@isdefined(ttest_config) || include("test_helpers.jl")
using .SimulationStrategies: metric_rows, mcse_columns, tabulate_evaluations, summarize_local_runs, ERROR_METRICS, FitFailure
using Distributions: TDist

## Test objects that are used multiple times: 
three_factor_sobol() = SobolIndices([:d, :n, :alpha], [0.7, 0.2, 0.04], [0.75, 0.25, 0.06],
    [0.0 0.03 0.01; 0.0 0.0 0.02; 0.0 0.0 0.0], 2^10)
stats_evaluation(sobol=nothing) = SurrogateEvaluation([0.1, -0.2], 1.0, nothing, true, nothing, sobol,
    1.5, sobol === nothing ? nothing : 0.5)
## The jobs table's MCSE columns of a job whose outputs report no Monte Carlo error.
const NO_MCSE = (n_emp=missing, actual_budget=missing, mean_mcse_training=missing, max_mcse_training=missing)

## One job's result, in the form tabulate_evaluations takes: of its training set only the
## job matters. GP fits are keyed by kernel type, the other families by a Symbol; run_job
## merges both kinds into one dictionary.
function job_result(fits::Pair...; job_id=1, n_per_dim=3, DOE=:grid_even, run=2, y_kind=:analytical)
    td = small_training_data()
    job = SimulationJob(job_id, n_per_dim, run, DOE, y_kind, "abc")
    return (training_data=SimulationData(td.X, td.Y, job), fit_results=Dict{Any,Any}(fits...))
end

##################################
## One evaluation as table rows ##
##################################

@testset "one evaluation as table rows" begin
    key = (config_id="abc", job_id=7)
    evaluation = stats_evaluation(three_factor_sobol())

    @testset "metric_rows: one row per error statistic, whether the fit converged and its times" begin
        rows = metric_rows(key, Matern52Kernel, evaluation)
        @test length(rows) == length(ERROR_METRICS) + 3
        @test first(rows) == (config_id="abc", job_id=7, kernel=:Matern52Kernel, metric=:MSE, value=mean(abs2, [0.1, -0.2]))
        @test [r.metric for r in rows] == [collect(keys(ERROR_METRICS)); :converged; :fit_seconds; :sobol_seconds]
        @test [r.value for r in rows[end-2:end]] == [1.0, 1.5, 0.5]
        # Without Sobol indices, no sobol_seconds row.
        @test last(metric_rows(key, Matern52Kernel, stats_evaluation())).metric == :fit_seconds
        # A failed fit has no errors, only its converged row.
        @test metric_rows(key, :xgboost, FitFailure("diverged")) ==
              [(config_id="abc", job_id=7, kernel=:xgboost, metric=:converged, value=0.0)]
    end

    @testset "sobol_result_rows: S1 and ST per factor, S2 per pair" begin
        rows = sobol_result_rows(key, Matern52Kernel, evaluation.sobol)
        @test length(rows) == 3 + 3 + 3
        @test keys(first(rows))[1:3] == (:config_id, :job_id, :kernel)
        # Non-surrogate indices are labelled by name.
        @test unique(getfield.(sobol_result_rows(key, :ANOVA, evaluation.sobol), :kernel)) == [:ANOVA]
    end
end

#################################
## Many evaluations as tables  ##
#################################

@testset "tabulate_evaluations" begin
    mixed = job_result(Matern52Kernel => stats_evaluation(three_factor_sobol()), :xgboost => stats_evaluation())

    @testset "the jobs table holds the design coordinates, the metric table every error statistic" begin
        summary = tabulate_evaluations([job_result(RBFKernel => stats_evaluation())])
        @test nrow(summary.local_df) == 0 && summary.sobol_df === nothing
        @test isequal(summary.jobs_df,
            DataFrame([(config_id="abc", job_id=1, DOE=:grid_even, n_per_dim=3, run=2, y_kind=:analytical, NO_MCSE...)]))

        result = summary.fit_results_df
        expected_metrics = merge(Dict(pairs(error_metrics(stats_evaluation()))), Dict(:converged => 1.0, :fit_seconds => 1.5))
        # The fit rows carry only the job key; the design coordinates sit once in the jobs table.
        @test names(result) == ["config_id", "job_id", "kernel", "metric", "value"]
        @test nrow(result) == length(expected_metrics)
        @test Dict(row.metric => row.value for row in eachrow(result)) == expected_metrics
        @test unique(result.kernel) == [nameof(RBFKernel)]

        # Both key kinds become Symbol labels, and Sobol indices stay out of the metric table.
        df = tabulate_evaluations([mixed]).fit_results_df
        @test Set(df.kernel) == Set([:Matern52Kernel, :xgboost])
        @test eltype(df.value) == Float64
        @test nrow(df) == 2 * (length(ERROR_METRICS) + 2) + 1   # sobol_seconds for the Matérn only
        @test !any(m -> startswith(String(m), "S1_") || startswith(String(m), "ST_"), df.metric)

        # A failed fit leaves only its converged row: no errors, Sobol indices or win rates.
        failed = job_result(Matern52Kernel => FitFailure("no finite start"), :xgboost => stats_evaluation(); DOE=:random)
        tables = tabulate_evaluations([failed, job_result(Matern52Kernel => stats_evaluation(three_factor_sobol()); job_id=2)])
        rows = filter(row -> row.job_id == 1 && row.kernel == :Matern52Kernel, tables.fit_results_df)
        @test (rows.metric, rows.value) == ([:converged], [0.0])
        @test !any(row -> row.job_id == 1, eachrow(tables.sobol_df))
        @test nrow(tables.local_df) == 0   # the grid's Matérn fit has no partner
    end

    @testset "the Sobol table holds every index, and is absent without any" begin
        sdf = tabulate_evaluations([mixed]).sobol_df
        @test names(sdf) == ["config_id", "job_id", "kernel", "index", "factor", "factor2", "value", "n_samples"]
        @test nrow(sdf) == 9
        @test unique(sdf.kernel) == [:Matern52Kernel]
        @test unique(sdf.n_samples) == [2^10]

        s1 = sort(filter(r -> r.index == :S1, sdf), :factor)
        @test s1.factor == ["alpha", "d", "n"] && all(ismissing, s1.factor2)
        @test s1.value == [0.04, 0.7, 0.2]
        st = filter(r -> r.index == :ST && r.factor == "n", sdf)
        @test only(st.value) == 0.25
        s2 = filter(r -> r.index == :S2, sdf)
        @test Set(zip(s2.factor, s2.factor2)) == Set([("d", "n"), ("d", "alpha"), ("n", "alpha")])
        dn = only(filter(r -> r.factor == "d" && r.factor2 == "n", s2))
        @test dn.value == 0.03

        @test tabulate_evaluations([job_result(:xgboost => stats_evaluation())]).sobol_df === nothing
    end

    @testset "a noisy job's MCSE columns go to its row in the jobs table" begin
        td = small_training_data()
        Y = SimulationStrategies.PowerTOutput.(0.5, 26)   # p = 0.5 from 26 replications
        noisy = (training_data=SimulationData(td.X, fill(Y, length(td.X)), SimulationJob(1, 3, 2, :random, :simulated, "abc", 26)),
                 fit_results=mixed.fit_results)
        jobs = tabulate_evaluations([noisy]).jobs_df
        @test jobs.n_emp == [26] && jobs.actual_budget == [26 * length(td.X)]
        mcse = sqrt(SimulationStrategies.power_noise_var(0.5, 26))
        @test jobs.mean_mcse_training ≈ [mcse] && jobs.max_mcse_training ≈ [mcse]
    end

    @testset "job files are streamed into the same tables" begin
        # Written the way run_job writes them; the struct with its `sobol` field must survive
        # the JLD2 round trip.
        mktempdir() do dir
            job_dir = mkpath(joinpath(dir, "jobs_test_results"))
            SimulationStrategies.JLD2.jldsave(joinpath(job_dir, "job_1.jld2");
                training_data_point=mixed.training_data, fit_results=mixed.fit_results, config_id="abc")

            from_files = tabulate_evaluations([job_dir])
            in_memory = tabulate_evaluations([mixed])
            @test isequal(from_files.jobs_df, in_memory.jobs_df)
            by_fit(df) = sort(df, [:kernel, :metric])
            @test by_fit(from_files.fit_results_df) == by_fit(in_memory.fit_results_df)
            @test only(filter(r -> r.index == :ST && r.factor == "d", from_files.sobol_df)).value == 0.75
            @test nrow(from_files.local_df) == 0   # a single DOE, nothing to compare locally
        end
        @test tabulate_evaluations(String[]) === nothing
    end

    @testset "binned errors: where in the box the primary surrogate errs, over the runs" begin
        config = ttest_config(n_test_points=30)
        evaluation(converged=true) = SurrogateEvaluation(fill(0.5, 30), 1.0, nothing, converged, nothing, nothing, NaN, nothing)
        result(run; converged=true) = job_result(:Matern52Kernel_het => evaluation(converged), :xgboost => evaluation(); run)
        binned = tabulate_evaluations([result(1), result(2), result(3; converged=false)]; config).binned_df

        @test unique(binned.config_id) == [config.id]
        @test unique(binned.kernel) == [:Matern52Kernel_het]   # the primary surrogate only
        @test all(binned.rmse .≈ 0.5)
        by_pair = groupby(binned, [:factor, :factor2])
        @test Set((first(g.factor), first(g.factor2)) for g in by_pair) == Set([("d", "n"), ("d", "alpha"), ("n", "alpha")])
        # Every test point of the two converged runs lies in one bin of each pair, inside the box.
        @test all(sum(g.n) == 2 * 30 for g in by_pair)
        d_n = filter(r -> r.factor == "d" && r.factor2 == "n", binned)
        @test all(TTEST_LOWER.d .< d_n.x .< TTEST_UPPER.d) && all(TTEST_LOWER.n .< d_n.y .< TTEST_UPPER.n)

        # Without the config there is no box to bin over.
        @test tabulate_evaluations([result(1)]).binned_df === nothing
    end
end

##########################
## Pointwise comparison ##
##########################

@testset "compare_DOEs_locally: random and LHS against the even grid" begin
    # One job per ((DOE, run), fits) entry, numbered in turn; each fit has the given test errors.
    jobs_with(cells) = [job_result((K => evaluation_with_diff(diff) for (K, diff) in fits)...; job_id=i, DOE, run)
                        for (i, ((DOE, run), fits)) in enumerate(cells)]
    # The comparison rows with their job's design coordinates, and each job's DOE and run.
    function compared(cells)
        tables = tabulate_evaluations(jobs_with(cells))
        return innerjoin(tables.local_df, tables.jobs_df; on=[:config_id, :job_id]), tables.jobs_df
    end

    @testset "one row per compared fit, then summarized over runs" begin
        errors = (
            ([1.0, 2.0], [0.5, 3.0], [2.0, 1.0]),
            ([2.0, 2.0], [1.0, 1.0], [3.0, 2.0]),
        )
        cells = [((DOE, run), [RBFKernel => e])
                 for (run, (grid, random, lhs)) in enumerate(errors) for (DOE, e) in ((:grid_even, grid), (:random, random), (:lhs, lhs))]

        tables = tabulate_evaluations(jobs_with(cells))
        # One row per random and LHS fit, keyed by its job, plus the grid job it is compared against.
        @test names(tables.local_df) == ["config_id", "job_id", "job_id_grid", "kernel", "win_rate"]
        @test nrow(tables.local_df) == 2 * 2

        local_rows, jobs = compared(cells)
        job(id) = only(filter(r -> r.job_id == id, jobs))
        @test all(job(r.job_id_grid).DOE == :grid_even && job(r.job_id_grid).run == r.run for r in eachrow(local_rows))
        row(doe, run) = only(filter(r -> r.DOE == doe && r.run == run, local_rows))
        # run 1: random - grid = [-0.5, 1.0], lhs - grid = [1.0, -1.0]
        @test row(:random, 1).win_rate == 0.5 && row(:lhs, 1).win_rate == 0.5

        # The win rates over the runs, with the t-based CI of the other summaries.
        # random: run 1 0.5, run 2 1.0 (grid [2, 2]); lhs: run 1 0.5, run 2 0.0 (lhs [3, 2])
        summary = summarize_local_runs(local_rows)
        @test names(summary) == ["DOE", "kernel", "n_per_dim", "mean", "sd", "R", "min", "max", "mcse", "lower", "upper"]
        random = only(filter(r -> r.DOE == :random, summary))
        lhs = only(filter(r -> r.DOE == :lhs, summary))
        @test random.R == 2 && lhs.R == 2
        @test random.mean ≈ 0.75 && lhs.mean ≈ 0.25
        @test random.mcse ≈ 0.25 && lhs.mcse ≈ 0.25
        @test random.lower ≈ 0.75 - quantile(TDist(1), 0.975) * 0.25
    end

    @testset "the grid is paired run by run only" begin
        # Each run has its own test points. Random run 3 has no grid of its run, and grid
        # run 1 has other test points.
        cells = [((:grid_even, 1), [RBFKernel => [1.0, 2.0]]), ((:grid_even, 2), [RBFKernel => [2.0, 2.0]]),
                 ((:random, 1), [RBFKernel => [0.5, 3.0]]), ((:random, 2), [RBFKernel => [1.0, 1.0]]),
                 ((:random, 3), [RBFKernel => [9.0, 9.0]])]

        local_rows, jobs = compared(cells)
        job(id) = only(filter(r -> r.job_id == id, jobs))
        @test sort(local_rows.run) == [1, 2]
        @test all(job(r.job_id_grid).run == r.run for r in eachrow(local_rows))
    end

    @testset "each design is compared on its own, GP and XGBoost alike" begin
        # Without LHS fits, the random fits are still compared against the grid.
        cells = [((DOE, run), [SqExponentialKernel => e, :xgboost => e])
                 for run in 1:2 for (DOE, e) in ((:grid_even, [1.0, 2.0]), (:random, [0.5, 3.0]))]
        summary = summarize_local_runs(first(compared(cells)))
        @test summary.DOE == [:random, :random]
        @test sort(summary.kernel) == [:SqExponentialKernel, :xgboost]
    end
end

#################
## Across runs ##
#################

@testset "summaries over runs" begin
    @testset "summarize_runs: per surrogate, over its own runs" begin
        # Two GP kernels and XGBoost, with one value per run; XGBoost has a run fewer.
        values_per_surrogate = Dict(
            :RBFKernel => [1.0, 3.0, 5.0],
            :Matern52Kernel => [0.0, 4.0, 8.0],
            :xgboost => [10.0, 20.0],
        )
        input = DataFrame([
            (DOE=:grid_even, kernel=K, n_per_dim=3, metric=:RMSE, value=v)
            for (K, values) in values_per_surrogate for v in values
        ])

        result = summarize_runs(input)
        by_kernel = Dict(row.kernel => row for row in eachrow(result))
        @test nrow(result) == 3
        @test Set(keys(by_kernel)) == Set(keys(values_per_surrogate))

        rbf = by_kernel[:RBFKernel]
        @test rbf.mean == 3.0
        @test rbf.sd == 2.0
        @test rbf.R == 3
        @test rbf.min == 1.0
        @test rbf.max == 5.0
        @test rbf.mcse ≈ 2 / sqrt(3)
        # The t-based 95% CI of the mean.
        half_width = quantile(TDist(2), 0.975) * 2 / sqrt(3)
        @test rbf.lower ≈ 3.0 - half_width && rbf.upper ≈ 3.0 + half_width

        matern = by_kernel[:Matern52Kernel]
        @test matern.mean == 4.0 && matern.sd == 4.0 && matern.R == 3
        @test matern.min == 0.0 && matern.max == 8.0
        @test matern.mcse ≈ 4 / sqrt(3)

        # R and the MCSE follow each group's own number of runs.
        xgb = by_kernel[:xgboost]
        @test xgb.mean == 15.0 && xgb.R == 2
        @test xgb.sd ≈ sqrt(50)
        @test xgb.mcse ≈ 5.0
    end

    @testset "summarize_ratio_runs: each run paired with the grid's run" begin
        row(DOE, run, value) = (DOE=DOE, kernel=:Matern52Kernel, n_per_dim=3, metric=:RMSE, run=run, value=value)

        # The grid differs between runs, so a wrong pairing changes the ratios (0.5, 1, 2 here).
        # LHS run 4 has no grid run to pair with and is left out.
        df = DataFrame([row(:grid_even, 1, 0.2), row(:grid_even, 2, 0.4), row(:grid_even, 3, 0.8),
                        row(:lhs, 1, 0.1), row(:lhs, 2, 0.4), row(:lhs, 3, 1.6), row(:lhs, 4, 9.0)])
        lhs = only(eachrow(summarize_ratio_runs(df)))
        log_ratios = log.([0.5, 1.0, 2.0])
        half_width = quantile(TDist(2), 0.975) * std(log_ratios) / sqrt(3)
        @test lhs.DOE == :lhs && lhs.R == 3 && lhs.ratio ≈ 1.0
        @test lhs.half_width ≈ half_width
        @test lhs.lower ≈ exp(-half_width) && lhs.upper ≈ exp(half_width)
        # Worse than the grid only in run 3 (ratio 2); a tie (run 2) is not worse.
        @test lhs.share_worse ≈ 1 / 3
    end

    @testset "summarize_difference_runs: each run paired with the grid's run" begin
        row(DOE, run, value) = (DOE=DOE, kernel=:Matern52Kernel, n_per_dim=3, metric=:NRMSE, run=run, value=value)

        # The grid differs between runs, so a wrong pairing changes the spread of the
        # differences (-0.1, 0, 0.2 here). LHS run 4 has no grid run to pair with and is left out.
        df = DataFrame([row(:grid_even, 1, 0.2), row(:grid_even, 2, 0.4), row(:grid_even, 3, 0.8),
                        row(:lhs, 1, 0.1), row(:lhs, 2, 0.4), row(:lhs, 3, 1.0), row(:lhs, 4, 9.0)])
        lhs = only(eachrow(summarize_difference_runs(df)))
        differences = [-0.1, 0.0, 0.2]
        half_width = quantile(TDist(2), 0.975) * std(differences) / sqrt(3)
        @test lhs.DOE == :lhs && lhs.R == 3 && lhs.difference ≈ mean(differences)
        @test lhs.half_width ≈ half_width
        @test lhs.lower ≈ mean(differences) - half_width && lhs.upper ≈ mean(differences) + half_width
    end

    @testset "summarize_sobol_runs: per index and factor" begin
        key(run) = (n_per_dim=3, DOE=:grid_even, run=run)
        indices(S1) = SobolIndices([:d, :n], S1, S1 .+ 0.1, [0.0 0.05; 0.0 0.0], 2^10)
        rows = reduce(vcat, [sobol_result_rows(key(r), Matern52Kernel, indices(S1))
                             for (r, S1) in enumerate([[0.6, 0.3], [0.7, 0.2], [0.8, 0.1]])])
        single = sobol_result_rows((n_per_dim=4, DOE=:grid_even, run=1), Matern52Kernel, indices([0.5, 0.5]))

        s = summarize_sobol_runs(DataFrame(vcat(rows, single)))
        @test names(s) == ["DOE", "kernel", "n_per_dim", "index", "factor", "factor2", "mean", "sd", "R", "min", "max", "mcse", "lower", "upper"]
        @test nrow(s) == 2 * (2 + 2 + 1)   # two cells × (S1, ST per factor + one S2 pair)
        d = only(filter(r -> r.n_per_dim == 3 && r.index == :S1 && r.factor == "d", s))
        @test d.R == 3 && d.mean ≈ 0.7 && d.sd ≈ 0.1 && d.mcse ≈ 0.1 / sqrt(3) && d.min == 0.6 && d.max == 0.8
        st = only(filter(r -> r.n_per_dim == 3 && r.index == :ST && r.factor == "n", s))
        @test st.mean ≈ 0.3 && st.sd ≈ 0.1
        s2 = only(filter(r -> r.n_per_dim == 3 && r.index == :S2, s))
        @test s2.factor == "d" && s2.factor2 == "n" && s2.mean ≈ 0.05 && abs(s2.sd) < 1e-12
        # A single run has a mean but no spread, and an unbounded CI.
        one = only(filter(r -> r.n_per_dim == 4 && r.index == :S1 && r.factor == "d", s))
        @test one.R == 1 && one.mean == 0.5 && isnan(one.sd) && isnan(one.mcse)
        @test one.lower == -Inf && one.upper == Inf
    end
end

##################
## MCSE columns ##
##################

@testset "mcse_columns: the replications and Monte Carlo error of a job's training targets" begin
    X = [CorrelationInput(0.3, 50, 0.8, 5.0), CorrelationInput(0.6, 100, 0.9, 10.0)]

    # Outputs that report their own noise variance: the MCSE is its square root, and a job
    # with one replication count per point spent that count at every point.
    mcse_mse = [0.02, 0.05]
    Y = [CorrelationOutput(0.1, m) for m in mcse_mse]
    row = mcse_columns(SimulationData(X, Y, SimulationJob(1, 3, 2, :random, :simulated, nothing, 12)))
    @test keys(row) == (:n_emp, :actual_budget, :mean_mcse_training, :max_mcse_training)
    @test row.n_emp == 12 && row.actual_budget == 2 * 12
    @test row.mean_mcse_training ≈ mean(mcse_mse)
    @test row.max_mcse_training ≈ maximum(mcse_mse)

    # Replications that vary between points (power_t(:adaptive)): no single n_emp, and the
    # total is what each output reports.
    adaptive = SimulationStrategies.PowerTOutput.([0.5, 0.2], [26, 101])
    xs = [PowerTInput(0.5, 50, 0.05), PowerTInput(0.2, 80, 0.05)]
    row_ad = mcse_columns(SimulationData(xs, adaptive, SimulationJob(1, 2, 1, :random, :adaptive)))
    @test ismissing(row_ad.n_emp) && row_ad.actual_budget == 26 + 101
    @test row_ad.max_mcse_training ≈ sqrt(SimulationStrategies.power_noise_var(0.5, 26))

    # Simulated outputs that report no noise (power_t(:simulated; known_noise=false)) still
    # spent the job's replications.
    unreported = SimulationStrategies.PowerTOutput.([0.5, 0.2], nothing)
    row_un = mcse_columns(SimulationData(xs, unreported, SimulationJob(1, 2, 1, :random, :simulated, nothing, 12)))
    @test row_un.n_emp == 12 && row_un.actual_budget == 2 * 12
    @test ismissing(row_un.mean_mcse_training) && ismissing(row_un.max_mcse_training)

    # A deterministic y-function reports no Monte Carlo error at all.
    @test isequal(mcse_columns(small_training_data()), NO_MCSE)
end
