##################
## Optimization ##
##################
"""
    find_hyperparameters(xs, y, hyperparameter_sets, K; label=nothing, maxiter=10_000,
                         show_trace=false, known_noise_var=nothing) -> (; θ, converged)

The exact GP's hyperparameters `θ` for kernel `K`: optimize the penalized negative log
marginal likelihood with its analytic gradient (`optimize_loss_analytic`) from every start in
`hyperparameter_sets` and return the lowest, and whether that run `converged` (Optim's
criterion). `known_noise_var` adds per-point noise variances to the fitted nugget
(`:known_plus_nugget`). Warns, naming `label`, if the run did not converge.
"""
function find_hyperparameters(xs::Vector{SVector{N,Float64}}, y::Vector{Float64}, hyperparameter_sets::Vector{KernelHyperparameters}, ::Type{K}; label=nothing, maxiter::Int=10_000, show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing) where {N,K<:KernelFunctions.Kernel}

    # `opt`, the Optim result, flags a non-converged best run below.
    i, results = best_start(hyperparameter_sets, K) do start
        θ_opt, opt_result, fmin = optimize_loss_analytic(xs, y, start, K; maxiter, show_trace, known_noise_var)
        (θ=θ_opt, fmin=fmin, opt=opt_result)
    end
    best = results[i]

    # Only the lowest-NLML run becomes the surrogate, so that is the run whose convergence matters.
    converged = Optim.converged(best.opt)
    converged || log_nonconvergence(label, K, i, hyperparameter_sets[i], best.θ, best.opt; gradient=:analytic)
    return (θ=best.θ, converged)
end

# The multi-start, shared by the exact and the sparse GP: fit from every start
# (`fit_from(start) -> (; fmin, ...)`), and return the index of the lowest finite `fmin` (the
# first on a tie) with every result.
function best_start(fit_from, starts::Vector{KernelHyperparameters}, ::Type{K}) where {K<:KernelFunctions.Kernel}
    results = map(fit_from, starts)
    finite = findall(r -> isfinite(r.fmin), results)
    isempty(finite) && throw(FitFailure("No finite GP hyperparameter optimization result found for kernel $(K)."))
    return finite[argmin([results[j].fmin for j in finite])], results
end

# A collapsed hyperparameter (e.g. noise_var far below the jitter) can underflow exp() to
# exactly 0.0, which KernelHyperparameters rejects. Floor it to the smallest positive Float64,
# so that the fit returns a valid, extreme θ instead of aborting.
function floor_positive(v::Float64)
    isfinite(v) || throw(ArgumentError("Kernel hyperparameters must be finite and positive; got $v."))
    return max(v, floatmin(Float64))
end
function floor_positive(θ_nt::NamedTuple)
    return (; σ2=floor_positive(θ_nt.σ2), ℓ=floor_positive.(θ_nt.ℓ), noise_var=floor_positive(θ_nt.noise_var))
end

function kernel_hyperparameters_from_flat(unflatten, x::AbstractVector)
    θ_nt = floor_positive(unflatten(Float64.(x)))
    return KernelHyperparameters(θ_nt)
end

# The first of the flat optimizer vectors `candidates` (the minimizer, then fallbacks) that
# `from_flat` turns into valid hyperparameters, and its position; `from_flat` throws an
# ArgumentError for an invalid one. Shared with the sparse GP (sparse_gp.jl).
function first_valid_candidate(from_flat, candidates::AbstractVector...)
    for (i, x) in enumerate(candidates)
        try
            return from_flat(x), i
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    throw(FitFailure("Optimizer did not produce finite positive hyperparameters."))
end

# Tracks the best finite proposal an optimizer actually evaluated, so a bad final minimizer can
# fall back to it rather than to the initial point (see optimize_loss_analytic).
mutable struct GPOptimBestCandidate
    x::Vector{Float64}
    value::Float64
end

GPOptimBestCandidate(xinit::AbstractVector{<:Real}) = GPOptimBestCandidate(Float64.(xinit), Inf)

function record_gp_candidate!(best::GPOptimBestCandidate, x::AbstractVector, value::Real)
    if isfinite(value) && all(isfinite, x) && value < best.value
        best.x = Float64.(x)
        best.value = Float64(value)
    end

    return value
end

## Shared by optimize_loss_analytic and optimize_sparse_loss_zygote (sparse_gp.jl) -----------

# L-BFGS with a backtracking line search, for every GP fit.
gp_optimizer() = LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; scaled=true), linesearch=Optim.LineSearches.BackTracking(),)

# The hyperparameters as the flat Float64 vector Optim works on, and the map back.
function flatten_hyperparameters(nt::NamedTuple)
    θ_flat, unflatten = ParameterHandling.value_flatten(nt)
    return Float64.(θ_flat), unflatten
end

# The penalized NLML for the line search's value-only probes. A rejected proposal returns Inf
# before the penalty, which is NaN there, and Optim's line search cannot order NaN.
function analytic_penalized_nll(cache::GPGradCache, Xmat, nt, yv::Vector{Float64}, ::Type{K}, jitter_term::Float64, known_noise_var=nothing, noise_offset::Float64=0.0) where {K<:KernelFunctions.Kernel}
    nll = gp_nll!(cache, Xmat, nt, yv, K, jitter_term, known_noise_var)
    return isfinite(nll) ? nll + snr_penalty(nt; jitter_term=jitter_term, noise_offset=noise_offset) : Inf
end

# One L-BFGS run from `θ_init`: the NLML and its analytic gradient (gp_nll_and_grad!) plus the
# SNR penalty, in log coordinates. Returns the hyperparameters, the Optim result and the
# objective at those hyperparameters, which scores the start in `find_hyperparameters`.
function optimize_loss_analytic(xs::Vector{SVector{N,Float64}}, y::AbstractVector{<:Real}, θ_init::KernelHyperparameters, ::Type{K}; maxiter=10_000, show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing) where {N,K<:KernelFunctions.Kernel}

    options = Optim.Options(; iterations=maxiter, show_trace)

    noise_offset = known_noise_var === nothing ? 0.0 : mean(known_noise_var)

    θ_flat_init, unflatten = flatten_hyperparameters(as_namedtuple(θ_init))

    # gp_gradients.jl takes an n×p matrix (RowVecs), not Vector{SVector}.
    Xmat = permutedims(reduce(hcat, xs))
    yv = Vector{Float64}(y)
    cache = GPGradCache(length(xs))
    best_candidate = GPOptimBestCandidate(θ_flat_init)

    # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/#avoid-repeating-computations
    fg! = function (F, G, u)
        nt = unflatten(u)
        if G !== nothing
            nll, g = gp_nll_and_grad!(cache, Xmat, nt, yv, K, GP_JITTER, known_noise_var)
            G .= vcat(g.σ2, g.ℓ..., g.noise_var)
            # Plus the SNR penalty's gradient, in log coordinates (it has none for ℓ).
            gp = snr_penalty_gradient(nt; noise_offset=noise_offset)
            G[1] += gp.σ2 * nt.σ2
            G[end] += gp.noise_var * nt.noise_var
            bad_gradient = sanitize_gradient!(G)
            # A non-finite gradient means a rejected proposal (gp_nll_and_grad! returned Inf).
            value = bad_gradient ? Inf : nll + snr_penalty(nt; noise_offset=noise_offset)
        else
            # Value only: a line-search probe.
            value = analytic_penalized_nll(cache, Xmat, nt, yv, K, GP_JITTER, known_noise_var, noise_offset)
        end
        record_gp_candidate!(best_candidate, u, value)
        return F === nothing ? nothing : value
    end

    result = optimize(NLSolversBase.only_fg!(fg!), θ_flat_init, gp_optimizer(), options)
    show_trace && println(result)

    # The minimizer, else the best finite proposal Optim evaluated, else the start, whose
    # objective was never finite (it would be the best candidate otherwise).
    θ_opt, chosen = first_valid_candidate(x -> kernel_hyperparameters_from_flat(unflatten, x),
        result.minimizer, best_candidate.x, θ_flat_init)
    fmin = (Optim.minimum(result), best_candidate.value, Inf)[chosen]
    return θ_opt, result, fmin
end
