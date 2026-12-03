## Reading results back from disk: the per-job files run_job writes, the summary tables
## summarize_results writes (both pipeline.jl), and the saved StudyConfigs.

#################
## Job results ##
#################
"""
    read_job_results(dirs)

The job files in `dirs` as `(; training_data, fit_results)`, the form `tabulate_evaluations`
takes, each file read only when the iteration reaches it and dropped again after. Peak
memory is one job file instead of the whole directories, which is what makes summarising
all designs in one session possible at all.
"""
read_job_results(dirs) = (
    (training_data=d["training_data_point"], fit_results=d["fit_results"])
    for d in (JLD2.load(file) for dir in dirs for file in readdir(dir; join=true))
)

####################
## Summary tables ##
####################
## Columns the CSV files hold as text that the package works with as Symbols, and columns
## that stay text even when every value looks like a number (a hex id can be all digits).
const SYMBOL_COLUMNS = [:DOE, :kernel, :metric, :index, :y_kind, :status, :surrogate]
const STRING_COLUMNS = [:config_id, :design_tag, :factor, :factor2]

"""
    load_results(summary_dir) -> (; designs, jobs, fits, sobol, local_comparison, test_sets, binned_errors)

The tables `summarize_results` (pipeline.jl) writes to `summary_dir`, as DataFrames with
the same column types as before they were written. `sobol`, `local_comparison`, `test_sets`
and `binned_errors` are `nothing` when the example has none. `results_by_design` joins the first
five into one table per design.
"""
function load_results(summary_dir::AbstractString)
    names = keys(RESULT_TABLE_KEYS)
    tables = map(names) do name
        file = joinpath(summary_dir, "$name.csv")
        isfile(file) ? _read_table(file) : nothing
    end
    any(isnothing, tables[1:3]) &&
        error("$summary_dir lacks designs.csv, jobs.csv or fits.csv: has summarize_results run?")
    return NamedTuple{names}(tables)
end

function _read_table(file)
    df = CSV.read(file, DataFrame; types=Dict(c => String for c in STRING_COLUMNS),
        validate=false, stringtype=String, pool=false)
    for c in intersect(SYMBOL_COLUMNS, propertynames(df))
        df[!, c] = Symbol.(df[!, c])
    end
    return df
end

"""
    results_by_design(results) -> (; fit_results, sobol_results, local_results, binned_results)

The tables of `load_results` joined with their jobs' design coordinates (`DOE`, `n_per_dim`,
`run`, `y_kind`, the MCSE columns) and split by design, each a `Dict{String,DataFrame}` keyed by
`design_tag`: the metrics, the Sobol indices and the pointwise comparison, as the plots and
`summarize_local_runs` take them, without the fits that did not converge (and without the
`converged` rows). Job columns that are `missing` throughout a design are dropped.
`binned_results` are the `binned_errors`, which have no job.
"""
function results_by_design(results)
    nonconverged = Set((row.config_id, row.job_id, row.kernel) for row in eachrow(results.fits)
                       if row.metric === :converged && row.value == 0)
    converged(row, job_id=row.job_id) = (row.config_id, job_id, row.kernel) ∉ nonconverged
    fits = filter(row -> row.metric !== :converged && converged(row), results.fits)
    sobol = results.sobol === nothing ? nothing : filter(converged, results.sobol)
    # A win rate needs the grid's fit too.
    local_comparison = results.local_comparison === nothing ? nothing :
        filter(row -> converged(row) && converged(row, row.job_id_grid), results.local_comparison)

    jobs = innerjoin(results.jobs, select(results.designs, :config_id, :design_tag); on=:config_id)
    job_columns = setdiff(names(results.jobs), ["config_id", "job_id"])
    with_jobs(table) = table === nothing ? Dict{String,DataFrame}() :
        _split_by_design(innerjoin(table, jobs; on=[:config_id, :job_id]), job_columns)
    return (
        fit_results=with_jobs(fits),
        sobol_results=with_jobs(sobol),
        local_results=with_jobs(local_comparison),
        binned_results=results.binned_errors === nothing ? Dict{String,DataFrame}() :
            _split_by_design(innerjoin(results.binned_errors, select(results.designs, :config_id, :design_tag); on=:config_id), String[]),
    )
end

## One table per design_tag, without the design_tag column and without those of
## `optional_columns` that are all missing in the design.
function _split_by_design(df::DataFrame, optional_columns)
    return Dict(begin
        unused = [c for c in optional_columns if all(ismissing, g[!, c])]
        String(first(g.design_tag)) => select(g, Not(["design_tag"; unused]))
    end for g in groupby(df, :design_tag))
end

###################
## Saved configs ##
###################
"""
    load_config(root, design_tag) -> StudyConfig

The StudyConfig step 1 saved for design `design_tag` in the example folder `root`
(`configs/config_<tag>.jld2`, see `write_design`). Throws for a config saved with other
fields than `StudyConfig` has now, which JLD2 can only reconstruct as a stand-in type.
"""
function load_config(root::AbstractString, design_tag)
    file = joinpath(root, "configs", "config_$(design_tag).jld2")
    config = JLD2.load(file, "config")
    config isa StudyConfig ||
        error("$file holds a StudyConfig with other fields than the current one. Rerun step 1.")
    return config
end
