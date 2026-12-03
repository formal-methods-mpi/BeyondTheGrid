"""
    tabulate_evaluations(job_results; config=nothing, surrogate=PrecisionSettings().surrogate)
        -> (; jobs_df, fit_results_df, local_df, sobol_df, binned_df)
    tabulate_evaluations(resultsdirs::AbstractVector{<:AbstractString}; kwargs...)

The tables of a set of jobs, from their `(; training_data, fit_results)` or read one at a time
from the job files in `resultsdirs`; `nothing` without fits. `jobs_df` has one row per job; the
others (the metrics, the win rates against the grid, the Sobol indices or `nothing`) name their
job by `(config_id, job_id)`. Given the jobs' `config`, `binned_df` holds the `binned_errors`
of the converged fits whose name starts with `surrogate` (else `nothing`).
"""
function tabulate_evaluations(job_results; config::Union{StudyConfig,Nothing}=nothing,
                              surrogate::AbstractString=PrecisionSettings().surrogate)
    job_rows, metric_table, sobol_table = NamedTuple[], NamedTuple[], NamedTuple[]
    # For the binned errors: per (DOE, n_per_dim, kernel) the squared errors and the test points
    # in each bin of each factor pair, and the bins of each run's test points.
    binned, test_bins = Dict{Tuple,NamedTuple}(), Dict{Int,Matrix{Int}}()
    # Each fit's job and pointwise errors, by design cell and surrogate, for the pointwise
    # comparison.
    errors = Dict{Tuple,NamedTuple}()
    for job_result in job_results
        training_data, fit_results = job_result.training_data, job_result.fit_results
        job = training_data.job
        job_key = (config_id=job.config_id, job_id=job.job_id)
        cell = training_data_key(training_data)
        push!(job_rows, (; job_key..., DOE=job.DOE, n_per_dim=job.dim_size, run=job.run, y_kind=job.y_kind,
            mcse_columns(training_data)...))
        for (K, evaluation) in fit_results
            append!(metric_table, metric_rows(job_key, K, evaluation))
            evaluation isa FitFailure && continue   # no test errors
            evaluation.sobol === nothing || append!(sobol_table, sobol_result_rows(job_key, K, evaluation.sobol))
            errors[(cell, K)] = (; job_key, abs_error=abs.(evaluation.diff))
            if config !== nothing && evaluation.converged && startswith(String(surrogate_name(K)), surrogate)
                bins = get!(() -> test_point_bins(config, job.run), test_bins, job.run)
                p = size(bins, 2)
                sums = get!(() -> (sq=zeros(p, p, ERROR_BINS, ERROR_BINS), n=zeros(Int, p, p, ERROR_BINS, ERROR_BINS)),
                    binned, (job.DOE, job.dim_size, surrogate_name(K)))
                for i in eachindex(evaluation.diff), a in 1:p, b in (a + 1):p
                    sums.sq[a, b, bins[i, a], bins[i, b]] += abs2(evaluation.diff[i])
                    sums.n[a, b, bins[i, a], bins[i, b]] += 1
                end
            end
        end
    end
    isempty(metric_table) && return nothing

    return (
        jobs_df=DataFrame(job_rows),
        fit_results_df=DataFrame(metric_table),
        local_df=compare_DOEs_locally(errors),
        sobol_df=isempty(sobol_table) ? nothing : DataFrame(sobol_table),
        binned_df=isempty(binned) ? nothing : binned_errors(config, binned),
    )
end

tabulate_evaluations(resultsdirs::AbstractVector{<:AbstractString}; kwargs...) =
    tabulate_evaluations(read_job_results(resultsdirs); kwargs...)

## How many bins `binned_errors` divides each factor's range into.
const ERROR_BINS = 10

## The bin (1 to ERROR_BINS, of equal width over the box of `config`) of every test point of
## run `run`, one column per factor. The points are redrawn (`build_test_doe`): no job file
## keeps its test set. A factor the box holds fixed has all its points in bin 1.
function test_point_bins(config::StudyConfig, run::Integer)
    X = inputs_to_matrix(build_test_doe(config, config.n_test_points; run))
    lower, upper = vec(inputs_to_matrix([config.lower_bounds])), vec(inputs_to_matrix([config.upper_bounds]))
    width = max.(upper .- lower, eps())
    return clamp.(floor.(Int, (X .- lower') ./ width' .* ERROR_BINS) .+ 1, 1, ERROR_BINS)
end

"""
    binned_errors(config, binned) -> DataFrame

Where in the box of `config` a surrogate errs: for each `(DOE, n_per_dim, kernel)` in `binned`
and each pair of varied factors (`factor`, `factor2`), the `rmse` of the test errors of all
runs in each bin of an `ERROR_BINS` × `ERROR_BINS` grid, averaged over the other factors, with
the bin centres `x`, `y` and its number of test errors `n`. Empty bins have no row.
"""
function binned_errors(config::StudyConfig, binned::AbstractDict)
    factors = fieldnames(typeof(config.lower_bounds))
    lower, upper = vec(inputs_to_matrix([config.lower_bounds])), vec(inputs_to_matrix([config.upper_bounds]))
    centre(f, bin) = lower[f] + (bin - 0.5) * (upper[f] - lower[f]) / ERROR_BINS
    varied = findall(upper .> lower)
    return DataFrame([(; config_id=config.id, DOE, n_per_dim, kernel, factor=String(factors[a]), factor2=String(factors[b]),
                        x=centre(a, i), y=centre(b, j), n=sums.n[a, b, i, j], rmse=sqrt(sums.sq[a, b, i, j] / sums.n[a, b, i, j]))
                      for ((DOE, n_per_dim, kernel), sums) in binned
                      for a in varied for b in varied if a < b
                      for i in 1:ERROR_BINS for j in 1:ERROR_BINS if sums.n[a, b, i, j] > 0])
end

## The jobs table's columns on the Monte Carlo error of one job's training targets: the
## replications per point `n_emp` (missing when they vary between points), their total
## `actual_budget`, and the mean and largest MCSE, missing when the outputs report none.
function mcse_columns(training_data::SimulationData)
    n_emp = training_data.job.n_emp
    reps = outcome_reps.(training_data.Y)
    actual_budget = n_emp !== nothing ? n_emp * length(training_data.Y) :
                    any(isnothing, reps) ? missing : sum(reps)
    mcse = outcome_mcse.(training_data.Y)
    reported = !any(isnothing, mcse)
    return (n_emp=something(n_emp, missing), actual_budget,
            mean_mcse_training=reported ? mean(mcse) : missing, max_mcse_training=reported ? maximum(mcse) : missing)
end

################################
## One evaluation, table rows ##
################################

"""
    metric_rows(key, kernel, evaluation) -> Vector{NamedTuple}

One evaluation's error statistics (`error_metrics`) as rows of the long metric table, one
per metric, then the rows `converged` (1 or 0), `fit_seconds` and, with Sobol indices,
`sobol_seconds`, labelled with the columns of `key` and the surrogate's name. A `FitFailure`
has only the `converged` row, 0.
"""
function metric_rows(key::NamedTuple, kernel, evaluation::SurrogateEvaluation)
    base = (; key..., kernel=surrogate_name(kernel))
    seconds = evaluation.sobol_seconds === nothing ? NamedTuple[] : [(; base..., metric=:sobol_seconds, value=evaluation.sobol_seconds)]
    return [[(; base..., metric, value) for (metric, value) in pairs(error_metrics(evaluation))];
            (; base..., metric=:converged, value=Float64(evaluation.converged));
            (; base..., metric=:fit_seconds, value=evaluation.fit_seconds);
            seconds]
end

metric_rows(key::NamedTuple, kernel, ::FitFailure) =
    [(; key..., kernel=surrogate_name(kernel), metric=:converged, value=0.0)]

"""
    sobol_result_rows(key, method, indices::SobolIndices) -> Vector{NamedTuple}

Everything in one `SobolIndices`, as long rows: `S1` and `ST` (one row per
`factor`, `factor2 = missing`) and `S2` (one row per pair `factor` × `factor2`, `i < j`),
each with the estimate and the sample size behind it, labelled with the columns of `key`.
The Sobol counterpart of `metric_rows`.
"""
function sobol_result_rows(key::NamedTuple, kernel, s::SobolIndices)

    base = (; key..., kernel=surrogate_name(kernel))

    ## function for turning the Sobol indices into a tuple, which can then easily be merged into a dataframe.
    row(index, f, f2, value) =
        (; base..., index, factor=f, factor2=f2, value, n_samples=s.n_samples)

    rows = NamedTuple[]
    p = length(s.factors)
    for i in 1:p
        f = String(s.factors[i])
        push!(rows, row(:S1, f, missing, s.S1[i]))
        push!(rows, row(:ST, f, missing, s.ST[i]))
    end
    ## For interactions:
    for i in 1:p, j in (i + 1):p
        push!(rows, row(:S2, String(s.factors[i]), String(s.factors[j]), s.S2[i, j]))
    end
    return rows
end

##########################
## Pointwise comparison ##
##########################

## The design every other design is compared against, point by point, and the designs
## compared against it.
const GRID_REFERENCE_DOE = :grid_even
const COMPARED_DOES = (:random, :lhs)

"""
    compare_DOEs_locally(errors) -> DataFrame

The win rate of every random and LHS fit against the even grid of the same size, run and
surrogate: the share of the run's test points where its absolute error is smaller. One row
per compared fit, with the `job_id_grid` of the grid fit. `errors` maps `(cell, surrogate)`
to the fit's `job_key` and absolute test errors (`abs_error`).
"""
function compare_DOEs_locally(errors::AbstractDict{<:Tuple,<:NamedTuple})
    comparisons = NamedTuple[]
    for ((cell, kernel), fit) in errors
        cell.DOE in COMPARED_DOES || continue

        # The grid of the same run: only it was scored on the same test points.
        grid = get(errors, (merge(cell, (DOE=GRID_REFERENCE_DOE,)), kernel), nothing)
        grid === nothing && continue

        push!(comparisons, (; fit.job_key..., job_id_grid=grid.job_key.job_id, kernel=surrogate_name(kernel),
            win_rate=mean(fit.abs_error .< grid.abs_error)))
    end
    return DataFrame(comparisons)
end

#################
## Across runs ##
#################

"""
    summarize_runs(df::DataFrame) -> DataFrame

The long metric table (`fit_results_df`) summarized over the runs of each design cell: per
`(DOE, kernel, n_per_dim, metric)` the `mean`, `sd`, `min`, `max` of the values over the
`R` runs, the `mcse` of that mean (`sd / √R`), and its 95% CI from `lower` to `upper`
(`mean ± t * mcse`; unbounded for a cell with a single run).
"""
summarize_runs(df::DataFrame) = _summarize_over_runs(df, [:DOE, :kernel, :n_per_dim, :metric])

"""
    summarize_sobol_runs(sobol_df::DataFrame) -> DataFrame

The Sobol table (`sobol_df`) summarized over the runs of each design cell, the way
`summarize_runs` summarizes the metrics: per `(DOE, kernel, n_per_dim, index, factor,
factor2)` the `mean`, `sd`, `min`, `max` of the estimates over the `R` runs, the `mcse`
of that mean (`sd / √R`), and its 95% CI from `lower` to `upper`.
"""
summarize_sobol_runs(sobol_df::DataFrame) =
    _summarize_over_runs(sobol_df, [:DOE, :kernel, :n_per_dim, :index, :factor, :factor2])

"""
    summarize_local_runs(local_df::DataFrame) -> DataFrame

The win rates (`local_df`, one row per compared fit) summarized over the runs of each
design cell, the way `summarize_runs` summarizes the metrics: per `(DOE, kernel,
n_per_dim)` the `mean` win rate, its `sd`, `min`, `max`, `R`, `mcse` and 95% CI.
"""
summarize_local_runs(local_df::DataFrame) =
    _summarize_over_runs(select(local_df, Not(:win_rate), :win_rate => :value), [:DOE, :kernel, :n_per_dim])

"""
    summarize_ratio_runs(df::DataFrame; by=:DOE, reference=GRID_REFERENCE_DOE) -> DataFrame

Each cell's metric relative to the reference cell whose `by` column equals `reference`: by
default each DOE's relative to the even grid's (Hypothesis 1), with `by=:n_per_dim,
reference=m_0` each size's relative to the base size of its DOE (Hypothesis 2); over the runs
(one design's long metric table, as `summarize_runs` takes it): per `(DOE, kernel,
n_per_dim, metric)` the `ratio` (`exp` of the mean log ratio), its 95% CI from `lower`
to `upper` (the t-based CI of the mean log ratio, back-transformed), its `half_width` on
the log scale, the number `R` of paired runs, and `share_worse`, the share of those runs in
which the cell's value exceeds the reference's: the risk for a single study, which unlike the
CI does not shrink with `R`. Run `r` is paired with the reference's run `r`; runs without a
partner are left out.
"""
function summarize_ratio_runs(df::DataFrame; by::Symbol=:DOE, reference=GRID_REFERENCE_DOE)
    ref = df[df[!, by] .== reference, :]
    others = df[df[!, by] .!= reference, :]

    # Put the reference's value next to each run of the other cells: the same surrogate,
    # metric and run, and the same DOE or size, whichever `by` does not vary.
    pair_on = setdiff([:DOE, :kernel, :metric, :n_per_dim, :run], [by])
    paired = innerjoin(others, select(ref, pair_on..., :value => :reference_value); on=pair_on)
    paired.log_ratio = log.(paired.value) .- log.(paired.reference_value)

    summary = combine(groupby(paired, [:DOE, :kernel, :n_per_dim, :metric]),
        :log_ratio => mean => :mean_log,
        :log_ratio => ci_half_width => :half_width,
        :log_ratio => (l -> mean(l .> 0)) => :share_worse,
        nrow => :R)
    summary.ratio = exp.(summary.mean_log)
    summary.lower = exp.(summary.mean_log .- summary.half_width)
    summary.upper = exp.(summary.mean_log .+ summary.half_width)
    return select(summary, :DOE, :kernel, :n_per_dim, :metric, :R, :ratio, :lower, :upper, :half_width, :share_worse)
end

"""
    summarize_difference_runs(df::DataFrame; by=:DOE, reference=GRID_REFERENCE_DOE) -> DataFrame

Each cell's metric minus the reference cell's, paired by run as in `summarize_ratio_runs`:
per `(DOE, kernel, n_per_dim, metric)` the mean `difference` over the paired runs, its 95% CI
from `lower` to `upper` (the t-based CI of the mean difference), its `half_width`, and the
number `R` of paired runs. For the NRMSE, the difference is in units of the standard
deviation of the true function over the test set.
"""
function summarize_difference_runs(df::DataFrame; by::Symbol=:DOE, reference=GRID_REFERENCE_DOE)
    ref = df[df[!, by] .== reference, :]
    others = df[df[!, by] .!= reference, :]
    pair_on = setdiff([:DOE, :kernel, :metric, :n_per_dim, :run], [by])
    paired = innerjoin(others, select(ref, pair_on..., :value => :reference_value); on=pair_on)
    paired.difference = paired.value .- paired.reference_value

    summary = combine(groupby(paired, [:DOE, :kernel, :n_per_dim, :metric]),
        :difference => mean => :difference,
        :difference => ci_half_width => :half_width,
        nrow => :R)
    summary.lower = summary.difference .- summary.half_width
    summary.upper = summary.difference .+ summary.half_width
    return select(summary, :DOE, :kernel, :n_per_dim, :metric, :R, :difference, :lower, :upper, :half_width)
end

function _summarize_over_runs(df::DataFrame, group_cols)
    summary = combine(
        groupby(df, group_cols),
        :value => mean => :mean,
        :value => std => :sd,
        :value => length => :R,
        :value => minimum => :min,
        :value => maximum => :max,
        :value => (x -> std(x) / sqrt(length(x))) => :mcse,
        :value => ci_half_width => :half_width,
    )
    summary.lower = summary.mean .- summary.half_width
    summary.upper = summary.mean .+ summary.half_width
    return select!(summary, Not(:half_width))
end

## Half-width of the t-based CI of the mean of `x` (@eq-ciT); Inf below two values.
function ci_half_width(x, level=0.95)
    n = length(x)
    n < 2 && return Inf
    return quantile(TDist(n - 1), (1 + level) / 2) * std(x) / sqrt(n)
end
