## The study: the input/output types an example plugs in, the StudyConfig that fixes a
## design, the job list it expands into, and the random-number streams every job and test
## set draws from.

#############################
## Simulation input/output ##
#############################
"""
    SimulationInput

Supertype of an example's input point (e.g. `PowerTInput`): one field per design factor,
in the order the DOEs and surrogates see them. Integer fields stay integers in every DOE.
"""
abstract type SimulationInput end

"""
    SimulationOutput

Supertype of what an example's y-function returns at one input point. Every subtype
implements `outcome` and, if it knows its own noise, `outcome_noise_var`.
"""
abstract type SimulationOutput end

"""
    outcome(y::SimulationOutput) -> Float64

The single value the surrogates are fitted to and evaluated against. Every
SimulationOutput subtype must implement it. There is no fallback, so a subtype that
forgets it gets a plain MethodError naming the missing type.
"""
function outcome end

"""
    outcome_noise_var(y::SimulationOutput) -> Union{Float64,Nothing}

The known noise variance of `outcome(y)`, which the GP's `:known_plus_nugget` noise model
uses. The fallback returns `nothing`: the output type does not know its noise.
"""
outcome_noise_var(::SimulationOutput) = nothing

"""
    outcome_mcse(y::SimulationOutput) -> Union{Float64,Nothing}

The Monte Carlo standard error of `outcome(y)` that the jobs table reports for the training
targets (`mean_mcse_training`, `max_mcse_training`): the square root of
`outcome_noise_var`, the noise the GP fit uses, or `nothing` for an output without known noise.
"""
function outcome_mcse(y::SimulationOutput)
    v = outcome_noise_var(y)
    return v === nothing ? nothing : sqrt(v)
end

"""
    outcome_reps(y::SimulationOutput) -> Union{Int,Nothing}

The Monte Carlo replications behind `outcome(y)`, if the output records them. The jobs
table sums them into the job's `actual_budget` when its points do not share one replication
count (`power_t(:adaptive)`). The fallback is `nothing`.
"""
outcome_reps(::SimulationOutput) = nothing

# The per-point known noise variances for a whole training set, or `nothing` if
# the output type does not report them. Returned in the units `outcome` is on:
# `standardize` only centres y, it never rescales it, so these need no conversion
# to reach the coordinate system the GP is fit in.
function known_noise_var(Y::AbstractVector{<:SimulationOutput})
    vs = outcome_noise_var.(Y)
    any(isnothing, vs) && return nothing
    return Float64.(vs)
end

#################
## StudyConfig ##
#################
"""
    StudyConfig(; lower_bounds, upper_bounds, n_per_dim, n_training_runs, n_test_points,
                master_seed, DOEs, design_tag, y_kind=:analytical,
                n_emp=nothing, budget=nothing, y_kwargs=(;))
    StudyConfig(base::StudyConfig; overrides...)

One design: the box, the sizes (`n_per_dim` levels per factor), the DOEs, the `y_kind` of the
training data, the test-set size (one test set per run, shared by its DOEs and sizes) and the
seed of every job's streams. The replications per point are `n_emp`, or a `budget` spread over
each training set (`replications`); leave both out when `y_kind` needs none. `y_kwargs` go to
the example's y-function factory. Build it only with these constructors, which set `id`; the
second changes only `overrides`. Throws for a design that cannot run (`check_design`).
"""
struct StudyConfig
    # parameter space
    lower_bounds::SimulationInput
    upper_bounds::SimulationInput
    n_per_dim::UnitRange{Int}

    # DOE replications
    n_training_runs::Int

    # Monte Carlo replications per training point: a fixed number, or a total budget per
    # training set; at most one of them, `nothing` for neither (see `replications`).
    n_emp::Union{Int,Nothing}
    budget::Union{Int,Nothing}

    # evaluation: the size of each run's test set
    n_test_points::Int

    # RNG seeds
    master_seed::Int

    # design options. DOEs are from DOE_TYPES (:grid_even, :grid_uneven, :random, :lhs).
    DOEs::Vector{Symbol}
    design_tag::Symbol

    # the y-function: the variant of the example's factory, and its other keywords
    y_kind::Symbol
    y_kwargs::NamedTuple

    # provenance: content hash of every field above, set by the keyword
    # constructor (see config_id). Never pass this positionally -- always build
    # a StudyConfig with the keyword constructor, so the id matches the fields.
    id::String
end

function StudyConfig(;
    lower_bounds::SimulationInput,
    upper_bounds::SimulationInput,
    n_per_dim::UnitRange{Int},
    n_training_runs::Int,
    n_emp::Union{Int,Nothing}=nothing,
    budget::Union{Int,Nothing}=nothing,
    n_test_points::Int,
    master_seed::Int,
    DOEs::Vector{Symbol},
    design_tag::Symbol,
    y_kind::Symbol=:analytical,
    y_kwargs::NamedTuple=(;),
)
    n_emp === nothing || budget === nothing || throw(ArgumentError(
        "Set the replications per point by n_emp or by budget, not both (design $design_tag)."))
    check_design(lower_bounds, upper_bounds, n_per_dim, DOEs, design_tag)
    fields = (; lower_bounds, upper_bounds, n_per_dim, n_training_runs, n_emp, budget,
        n_test_points, master_seed, DOEs, design_tag, y_kind, y_kwargs)
    return StudyConfig(fields..., config_id(config_fingerprint(fields)))
end

function StudyConfig(base::StudyConfig; kwargs...)
    fields = NamedTuple(f => getfield(base, f) for f in fieldnames(StudyConfig) if f !== :id)
    return StudyConfig(; merge(fields, NamedTuple(kwargs))...)
end

"""
    check_design(lower_bounds, upper_bounds, n_per_dim, DOEs, design_tag)

Throw an `ArgumentError` for a design that cannot run: reversed bounds, an unknown DOE, or a
grid with fewer than 2 levels or more levels than an integer factor holds. `StudyConfig`
calls it, so a wrong design fails at step 1, not on the cluster.
"""
function check_design(lower_bounds::T, upper_bounds::T, n_per_dim, DOEs, design_tag) where {T<:SimulationInput}
    unknown = setdiff(DOEs, DOE_TYPES)
    isempty(unknown) || throw(ArgumentError("DOEs must be from $DOE_TYPES, got $unknown (design $design_tag)."))

    lb, ub = box(lower_bounds, upper_bounds)
    for i in 1:fieldcount(T)
        lb[i] <= ub[i] || throw(ArgumentError(
            "lower_bounds.$(fieldname(T, i)) must be ≤ upper_bounds.$(fieldname(T, i)) (design $design_tag)."))
    end

    if :grid_even in DOEs || :grid_uneven in DOEs
        first(n_per_dim) >= 2 || throw(ArgumentError(
            "A grid needs n_per_dim ≥ 2, to include its endpoints (design $design_tag)."))
        for i in integer_fields(T)
            n_available = Int(ub[i] - lb[i]) + 1
            last(n_per_dim) <= n_available || throw(ArgumentError(
                "Grid factor :$(fieldname(T, i)) requests $(last(n_per_dim)) unique levels, but its integer " *
                "bounds contain only $n_available values (design $design_tag). Widen the bounds or use fewer levels."))
        end
    end
end

"""
    replications(config, n_per_dim) -> Union{Int,Nothing}

The Monte Carlo replications per training point of a training set with `n_per_dim` levels
per factor: `config.n_emp`, or with a `budget` the budget spread over the `n_per_dim^d`
points of the full grid (`d` factors), rounded down so that it is never exceeded.
`nothing` when the config sets neither.
"""
function replications(config::StudyConfig, n_per_dim::Integer)
    config.budget === nothing && return config.n_emp
    return config.budget ÷ n_per_dim^fieldcount(typeof(config.lower_bounds))
end

###########################
## Config identification ##
###########################

fingerprint_value(x::SimulationInput) =
    string(nameof(typeof(x)), "(", join(("$f=$(fingerprint_value(getfield(x, f)))" for f in fieldnames(typeof(x))), ", "), ")")
fingerprint_value(x::AbstractVector) = "[" * join(fingerprint_value.(x), ", ") * "]"
fingerprint_value(x::NamedTuple) = "(" * join(("$k=$(fingerprint_value(v))" for (k, v) in pairs(x)), ", ") * ")"
fingerprint_value(x) = string(x)

"""
    config_fingerprint(config::StudyConfig) -> String

Every field of `config` but `id`, as one `name=value` line each, in field order. Its hash
is the config's id (see `config_id`), so any change to this format changes every id and
orphans the existing job and result files.
"""
config_fingerprint(config::StudyConfig) =
    config_fingerprint(NamedTuple(f => getfield(config, f) for f in fieldnames(StudyConfig) if f !== :id))

config_fingerprint(fields::NamedTuple) = join(("$k=$(fingerprint_value(v))" for (k, v) in pairs(fields)), "\n")

"""
    config_id(fingerprint::AbstractString) -> String
    config_id(config::StudyConfig) -> String

The first 12 hex digits of the SHA-256 of a config's fingerprint (see
`config_fingerprint`). Job lists, result files and summaries are matched by it.
"""
config_id(fingerprint::AbstractString) = SHA.bytes2hex(SHA.sha256(fingerprint))[1:12]
config_id(config::StudyConfig) = config_id(config_fingerprint(config))

##########
## Jobs ##
##########
"""
    SimulationJob(job_id, dim_size, run, DOE, y_kind, config_id, n_emp=nothing)

One cell of a design: replication `run` of the training set that `DOE` draws with
`dim_size` levels per factor, with `y_kind` training values from `n_emp` Monte Carlo
replications per point (`nothing` unless the y_kind takes a count: only `:simulated` does). `job_id` numbers
the jobs of one design and seeds the job's random streams (see `job_rngs`); `config_id`
names the design's StudyConfig. Test sets carry a placeholder job with `DOE = :test`.
"""
struct SimulationJob
    job_id::Int
    dim_size::Int
    run::Int
    DOE::Symbol
    y_kind::Symbol
    config_id::Union{String,Nothing}
    n_emp::Union{Int,Nothing}
end

SimulationJob(job_id::Int, dim_size::Int, run::Int, DOE::Symbol, y_kind::Symbol, config_id::Union{String,Nothing}) =
    SimulationJob(job_id, dim_size, run, DOE, y_kind, config_id, nothing)
SimulationJob(job_id::Int, dim_size::Int, run::Int, DOE::Symbol, y_kind::Symbol) =
    SimulationJob(job_id, dim_size, run, DOE, y_kind, nothing, nothing)

"""
    build_job_list(config::StudyConfig) -> Vector{SimulationJob}

Every (`dim_size`, run, DOE) cell of the design, numbered from 1, each with its replications
per point for a `:simulated` design (`replications`).
"""
function build_job_list(config::StudyConfig)
    cells = [(dim_size, run, DOE)
             for dim_size in config.n_per_dim
             for run in 1:config.n_training_runs
             for DOE in config.DOEs]
    # Only a `:simulated` y-function takes a replication count; the others set their own or need none.
    return [SimulationJob(i, dim_size, run, DOE, config.y_kind, config.id,
                          config.y_kind == :simulated ? replications(config, dim_size) : nothing)
            for (i, (dim_size, run, DOE)) in enumerate(cells)]
end

#################
## RNG streams ##
#################

"""
    rng_purpose(master_seed, purpose) -> Xoshiro

The top-level stream for one purpose (0: training DOE, 1: training y-simulation, 2: test
DOE, 3: test y-simulation, 4: Sobol sample, 5: y-simulation of a Sobol reference,
`build_sobol_reference`). Purposes are 2^192 draws apart, far beyond
anything one could consume, so they never overlap.
"""
rng_purpose(master_seed::Int, purpose::Int) = Random.jump_192(Random.Xoshiro(master_seed), purpose)

"""
    job_rngs(job::SimulationJob, master_seed) -> (rng_X, rng_y)

Generates two independent rng streams for one job's training data: `rng_X` for the DOE, `rng_y`
for the y-simulation.
Jumps ahead a master stream by 2^128 draws per job, so every job's streams are independent of every other job's.
"""
function job_rngs(job::SimulationJob, master_seed::Int)
    rng_X = Random.jump_128(rng_purpose(master_seed, 0), job.job_id - 1)
    rng_y = Random.jump_128(rng_purpose(master_seed, 1), job.job_id - 1)
    return rng_X, rng_y
end

"""
    test_doe_rng(master_seed, run=1) -> Xoshiro

The stream run `run`'s test points are drawn from: purpose 2, jumped 2^128 draws per run.
"""
test_doe_rng(master_seed::Int, run::Int=1) = Random.jump_128(rng_purpose(master_seed, 2), run - 1)

"""
    test_point_rngs(master_seed, n_test_points; run=1) -> Vector{Xoshiro}

One y-simulation stream per test point of run `run`'s test set: purpose 3, 2^128 draws
apart, each run taking the `n_test_points` streams after the previous run's. A point's
stream depends only on (`master_seed`, `run`, point), so the points can be simulated on any
number of threads with the same result.
"""
function test_point_rngs(master_seed::Int, n_test_points::Int; run::Int=1)
    rngs = Vector{Random.Xoshiro}(undef, n_test_points)
    rng = Random.jump_128(rng_purpose(master_seed, 3), (run - 1) * n_test_points)
    # Cumulative jumps: jump_128(rng, i - 1) for every i would be quadratic in n.
    for i in 1:n_test_points
        rngs[i] = rng
        rng = Random.jump_128(rng)
    end
    return rngs
end
