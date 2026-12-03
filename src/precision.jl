## Sequential replication: each design cell gets runs in batches until its result is precise
## enough. Every design preallocates R_max runs (`n_training_runs`). Step 1 submits the first
## `r_start`; after each batch, step 4 (`next_batch`, pipeline.jl) checks which cells need
## more (`precision_status`) and submits them.

#################
## 1. Settings ##
#################
"""
    PrecisionSettings(; r_start=50, batch=25, sesoi=log(1.10), level=0.95, budget_m0=nothing,
                      surrogate="Matern52Kernel_", max_nonconverged=0.10)

The stopping rule: every cell gets `r_start` runs, then `batch` more at a time, until the
`level` CI of its mean log RMSE ratio has a half-width of at most `sesoi / 2`, or until R_max,
the design's `n_training_runs`. The RMSE is that of the fit whose name starts with `surrogate`;
a run counts only if those fits converged. A cell that loses more than `max_nonconverged` of its
tried runs to non-convergence is not evaluable. `budget_m0` is the base size of the budget designs.
"""
Base.@kwdef struct PrecisionSettings
    r_start::Int = 50
    batch::Int = 25
    sesoi::Float64 = log(1.10)   # a 10% difference in RMSE
    level::Float64 = 0.95
    budget_m0::Union{Int,Nothing} = nothing
    surrogate::String = "Matern52Kernel_"   # _het, not the homoscedastic check (SobolExample names its sparse key)
    max_nonconverged::Float64 = 0.10
end

##############
## 2. Cells ##
##############
## A cell is one comparison whose precision is checked. Jobs are written as
## `(n_per_dim, DOE, run)`.

abstract type PrecisionCell end

## The marginally random grid is in no hypothesis, so it has no cell of its own: it gets the
## runs that the cells of its size add, and stops with their last batch.
const FOLLOWER_DOE = :grid_uneven

## A normal design: one DOE against the even grid, at one size.
struct GridCell <: PrecisionCell
    config::StudyConfig
    DOE::Symbol
    n_per_dim::Int
end

## A budget design: the largest size against the base size `m0`, for one DOE.
struct BudgetCell <: PrecisionCell
    config::StudyConfig
    DOE::Symbol
    m0::Int
end

## The two jobs whose RMSEs form the ratio of run `r`: (numerator, denominator).
compared_jobs(cell::GridCell, r::Integer) =
    ((cell.n_per_dim, cell.DOE, r), (cell.n_per_dim, GRID_REFERENCE_DOE, r))

compared_jobs(cell::BudgetCell, r::Integer) =
    ((maximum(cell.config.n_per_dim), cell.DOE, r), (cell.m0, cell.DOE, r))

## The jobs run `r` needs before it counts. A budget cell needs every size, so the sizes
## in between get the same runs.
needed_jobs(cell::GridCell, r::Integer) = collect(compared_jobs(cell, r))
needed_jobs(cell::BudgetCell, r::Integer) = [(m, cell.DOE, r) for m in cell.config.n_per_dim]

## All cells of one design. Throws if the design cannot be compared.
function design_cells(config::StudyConfig, settings::PrecisionSettings)
    if config.budget === nothing
        grid = GRID_REFERENCE_DOE
        grid in config.DOEs ||
            throw(ArgumentError("Design $(config.design_tag) has no $grid to compare its DOEs with."))
        return [GridCell(config, DOE, m) for m in config.n_per_dim for DOE in config.DOEs if DOE ∉ (grid, FOLLOWER_DOE)]
    end

    m0 = settings.budget_m0
    (m0 isa Integer && m0 in config.n_per_dim) || throw(ArgumentError(
        "Budget design $(config.design_tag): set `budget_m0` in the example's `precision` " *
        "to one of its sizes $(collect(config.n_per_dim))."))
    return [BudgetCell(config, DOE, m0) for DOE in config.DOEs]
end

####################
## 3. RMSE lookup ##
####################
## From the summary tables of step 3 (`load_results`), the jobs with a fit of the deciding
## surrogate (`settings.surrogate`), keyed by `(config_id, n_per_dim, DOE, run)`: all of them
## (`tried`), and the RMSE of those whose fit converged (`rmse`). A fit without a `converged`
## row, from before step 3 wrote one, counts as converged.
function deciding_fits(results, settings::PrecisionSettings)
    decides(row) = row.metric in (:RMSE, :converged) && startswith(String(row.kernel), settings.surrogate)
    table = innerjoin(
        select(filter(decides, results.fits), :config_id, :job_id, :kernel, :metric, :value),
        select(results.jobs, :config_id, :job_id, :DOE, :n_per_dim, :run);
        on=[:config_id, :job_id])

    rmse, tried = Dict{Tuple,Float64}(), Set{Tuple}()
    for job in groupby(table, [:config_id, :job_id])
        # `surrogate` is a prefix, so it can match several fits of a job (e.g. "Matern").
        allequal(job.kernel) || error("Job $(first(job.job_id)) of design $(first(job.config_id)) has several " *
            "surrogates starting with \"$(settings.surrogate)\": $(join(unique(job.kernel), ", ")).")
        key = (first(job.config_id), first(job.n_per_dim), first(job.DOE), first(job.run))
        push!(tried, key)
        converged = all(row -> row.metric !== :converged || row.value == 1, eachrow(job))
        converged && (rmse[key] = only(job.value[job.metric .=== :RMSE]))
    end
    return (; rmse, tried)
end

###############
## 4. Status ##
###############
"""
    precision_status(results, configs; precision=PrecisionSettings()) -> DataFrame

One row per design cell of the summary tables `results` (`configs`: `config_id => StudyConfig`):
each DOE but the marginally random grid against the even grid per `n_per_dim`, run `r` against
grid run `r`, or in a budget design each DOE's largest size against `budget_m0`, all sizes on
the same runs. Columns: the complete runs `R` (their fits converged), the cap `R_max`, the runs
lost to non-convergence (`nonconverged`) and whether that leaves the cell `evaluable`, the
`half_width` of the CI of the mean log RMSE ratio, the `status` (`:done`, `:at_max` or `:more`),
for `:more` the `next_runs`, and the `next_jobs` they need, with those of the marginally random grid.
"""
function precision_status(results, configs::AbstractDict; precision::PrecisionSettings=PrecisionSettings())
    fits = deciding_fits(results, precision)
    rows = NamedTuple[]
    for config in sort(collect(values(configs)); by=config -> String(config.design_tag))
        for cell in design_cells(config, precision)
            push!(rows, cell_status(cell, fits, precision))
        end
    end
    return DataFrame(rows)
end

## One row of `precision_status`. `fits` comes from `deciding_fits`.
function cell_status(cell::PrecisionCell, fits, settings::PrecisionSettings)
    config = cell.config
    r_max = config.n_training_runs
    key(job) = (config.id, job...)

    # 1. Complete runs: every job they need has a converged fit. Tried runs: every job they
    #    need has a fit, converged or not; the difference is lost to non-convergence.
    runs = [r for r in 1:r_max if all(job -> haskey(fits.rmse, key(job)), needed_jobs(cell, r))]
    tried = [r for r in 1:r_max if all(job -> key(job) in fits.tried, needed_jobs(cell, r))]
    R = length(runs)
    nonconverged = length(tried) - R

    # 2. Precision: the CI half-width of the mean log RMSE ratio.
    log_ratios = [log(fits.rmse[key(numerator)]) - log(fits.rmse[key(denominator)])
                  for (numerator, denominator) in (compared_jobs(cell, r) for r in runs)]
    # The ratio itself is left out on purpose: the stopping rule must not see the effect.
    half_width = ci_half_width(log_ratios, settings.level)

    # 3. Done, at the cap, or more runs needed?
    status = decide_status(R, half_width, length(tried), r_max, settings)

    # 4. For :more, the runs to add and the jobs they need. The marginally random grid gets
    #    them too, and every tried run, so a job of it that has no file yet runs again.
    add = status == :more ? runs_to_add(R, tried, r_max, settings) : Int[]
    jobs = Tuple{Int,Symbol,Int}[job for r in add for job in needed_jobs(cell, r)]
    if cell isa GridCell && FOLLOWER_DOE in config.DOEs
        append!(jobs, [(cell.n_per_dim, FOLLOWER_DOE, r) for r in [tried; add]])
    end
    jobs = unique([(config.id, job...) for job in jobs])

    return (; design_tag=String(config.design_tag), config_id=config.id,
        comparison=cell isa GridCell ? "DOE / grid" : "m_max / m_0", DOE=cell.DOE,
        n_per_dim=cell isa GridCell ? cell.n_per_dim : missing,   # a budget cell spans all sizes
        R=R, R_max=r_max, nonconverged=nonconverged,
        evaluable=nonconverged <= settings.max_nonconverged * length(tried),
        half_width=half_width, target=settings.sesoi / 2, status=status,
        next_runs=add, next_jobs=jobs)
end

## `:at_max` once every run up to `r_max` has been tried.
function decide_status(R::Integer, half_width::Real, n_tried::Integer, r_max::Integer, settings::PrecisionSettings)
    R >= settings.r_start && half_width <= settings.sesoi / 2 && return :done
    n_tried >= r_max && return :at_max
    return :more
end

## The runs to add, until `R` complete runs reach `r_start`, then `batch` more: the first runs
## not `tried` yet. A run whose job has not run (or crashed) is tried again; one lost to
## non-convergence is replaced by a new one. Never past `r_max`.
function runs_to_add(R::Integer, tried, r_max::Integer, settings::PrecisionSettings)
    target = R < settings.r_start ? settings.r_start : R + settings.batch
    return first(setdiff(1:r_max, tried), target - R)
end

###################
## 5. Next batch ##
###################

## How many step 2 jobs of one batch may run at once, unless `submit.sh --max-running` says otherwise.
const DEFAULT_MAX_RUNNING = 100
## The largest array index Slurm accepts on the cluster (MaxArraySize - 1, `scontrol show config`);
## `batch_commands` splits longer job lists into arrays shifted by `JOB_OFFSET`.
const MAX_ARRAY_INDEX = 2000
"""
    batch_indices(jobs, status, done) -> Vector{Int}

The step 2 array indices of the next batch: the positions in `jobs` (`all_jobs.jld2`) of
all `next_jobs` in `status`, except those already in `done` (a set of `(config_id, job_id)`).
"""
function batch_indices(jobs::AbstractVector{SimulationJob}, status::DataFrame, done)
    position = Dict((job.config_id, job.dim_size, job.DOE, job.run) => i for (i, job) in enumerate(jobs))
    indices = Set{Int}()   # a set: cells share their grid jobs
    for row in eachrow(status), key in row.next_jobs
        i = get(position, key, nothing)
        i === nothing && error("No job $key in the job list: rerun step 1 for $(row.design_tag).")
        already_done = (jobs[i].config_id, jobs[i].job_id) in done
        already_done || push!(indices, i)
    end
    return sort!(collect(indices))
end

"""
    batch_commands(indices, script; sbatch_flags=Returns(""), max_running=DEFAULT_MAX_RUNNING) -> Vector{String}

The `sbatch` commands that run the jobs at the sorted `indices`, written as array ranges
(`--array=1-50,101-150`): one array per distinct `sbatch_flags(index)` and per `MAX_ARRAY_INDEX`
indices, shifted with `JOB_OFFSET`. At most `max_running` jobs run at once, shared between the
arrays. Empty for no indices.
"""
function batch_commands(indices::AbstractVector{<:Integer}, script::AbstractString;
                        sbatch_flags::Function=Returns(""), max_running::Integer=DEFAULT_MAX_RUNNING)
    isempty(indices) && return String[]

    # One array per flags and chunk of indices; 2_run_jobs.sh adds JOB_OFFSET back to each index.
    chunk_offset(i) = (i - 1) ÷ MAX_ARRAY_INDEX * MAX_ARRAY_INDEX
    array_of(i) = (sbatch_flags(i), chunk_offset(i))
    arrays = unique(array_of.(indices))

    # Slurm throttles each array on its own (`%n`), so the arrays share the cap.
    per_array = max(1, max_running ÷ length(arrays))

    commands = String[]
    for (flags, offset) in arrays
        sbatch = isempty(flags) ? "sbatch" : "sbatch $flags"
        local_indices = [i - offset for i in indices if array_of(i) == (flags, offset)]
        push!(commands, "$sbatch --export=ALL,JOB_OFFSET=$offset --array=$(array_ranges(local_indices))%$per_array $script")
    end
    return commands
end

## Sorted indices as a Slurm array list, e.g. `[1, 2, 3, 7, 9, 10]` -> `1-3,7,9-10`.
function array_ranges(sorted::AbstractVector{<:Integer})
    groups = [[first(sorted)]]   # runs of consecutive indices
    for i in sorted[2:end]
        if i == last(last(groups)) + 1
            push!(last(groups), i)
        else
            push!(groups, [i])
        end
    end
    return join((length(g) == 1 ? "$(only(g))" : "$(first(g))-$(last(g))" for g in groups), ",")
end
