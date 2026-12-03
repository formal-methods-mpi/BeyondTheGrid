## Sparse GP surrogate via Titsias's Variational Free Energy (VFE) approximation.
## AbstractGPs.jl implements VFE directly (https://juliagaussianprocesses.github.io/AbstractGPs.jl/dev/concrete_features/#Construct-the-approximate-posterior-process-implied-by-the-VFE-approximation.), so the exact-GP
## machinery in gp_loss.jl/gp.jl is reused wherever it applies and only the pieces specific
## to inducing points/the ELBO objective live here.
##
## The inducing inputs z are optimized jointly with the kernel hyperparameters. There is no
## analytic gradient for the ELBO (gp_gradients.jl only covers the exact NLML): Zygote
## differentiates the bound, in the whitened form of `negative_elbo`, which keeps the
## backward pass at O(NM) memory instead of the O(N²) of AbstractGPs' `elbo`.
##
## References
## - Titsias, M. K. (2009). Variational learning of inducing variables in sparse Gaussian
##   processes. AISTATS, PMLR 5:567-574. Eq. (9) is the collapsed bound optimized here.
## - GPflow, "Sparse Gaussian process regression (SGPR) notes",
##   https://gpflow.github.io/GPflow/develop/notebooks/theory/SGPR_notes.html -- derives the
##   whitened form (A, B = AAᵀ + I, c) that gpflow.models.SGPR computes and negative_elbo mirrors.

"""
    FitSparseGPConfig(; fields...)

Settings for the sparse (VFE) GP; the defaults are the study's. As FitGPConfig, with fewer
starts, plus `n_inducing` inducing points, initialized with `inducing_seed` and optimized jointly
with the hyperparameters. The default is the most the study uses; a smaller training set needs
fewer, at most one less than it has points (see SobolExample.jl).
"""
Base.@kwdef struct FitSparseGPConfig <: FitConfig
    n_hyperparameter_starts::Int = 3
    hyperparameter_seed::Xoshiro = Xoshiro(1234)
    kernel_functions::Vector{<:UnionAll} = [KernelFunctions.Matern12Kernel, KernelFunctions.Matern32Kernel, KernelFunctions.Matern52Kernel]
    return_surrogate::Bool = false
    maxiter::Int = 10_000
    n_inducing::Int = 256
    inducing_seed::Xoshiro = Xoshiro(4321)
    noise_model::Symbol = :known_plus_nugget
    show_trace::Bool = false # Print Optim iteration trace and final summary for each start.
end

# The sparse (VFE) GP must start at longer lengthscales than the exact GP (see
# hyperparameter_div_bounds(::FitGPConfig) in gp.jl), as found in preliminary tests.
hyperparameter_div_bounds(::FitSparseGPConfig) = (ℓ_div_bounds=(0.25, 1.0), noise_div_bounds=(2.0, 100.0))

gp_result_key(fit_config::FitSparseGPConfig, K::Type) =
    Symbol(surrogate_name(K), fit_config.noise_model === :known_plus_nugget ? :_sparse_het : :_sparse)

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitSparseGPConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    # Sparse starts come from a different divisor box than the exact GP's, see hyperparameter_div_bounds.
    prep = prep_fit(training_data, test_data, sample_hyperparameter_divs(fit_config))
    z_init = init_inducing_points(X_to_svectors(prep.train_s.X), fit_config.n_inducing, copy(fit_config.inducing_seed))
    evaluation(K) = evaluation_or_failure(gp_result_key(fit_config, K)) do
        fit_seconds = @elapsed fit = fit_sparse_gp_surrogate(prep, K, fit_config, z_init, training_data.job)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s; fit.converged,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(gp_result_key(fit_config, K) => evaluation(K) for K in fit_config.kernel_functions)
end

## The GP at the training points `xs`, with their noise, and at the inducing points `z`, which
## live in the same standardized input space.
function build_finite_gps(θ::NamedTuple, ::Type{K}, xs::Vector{SVector{N,Float64}}, z::AbstractMatrix{Float64};
    jitter_term=GP_JITTER, known_noise_var=nothing,
) where {N,K<:KernelFunctions.Kernel}
    f = build_gp_prior(θ, K)
    σn2 = ParameterHandling.value(θ.noise_var) + jitter_term
    Σ = known_noise_var === nothing ? σn2 : σn2 .+ known_noise_var
    fx = f(xs, Σ)
    fz = f(X_to_svectors(z), jitter_term)
    return fx, fz
end

# Subset-of-data initialization: a uniform-random sample of the training inputs, matching
# the standard default starting point for VFE inducing points.
function init_inducing_points(xs::Vector{SVector{N,Float64}}, n_inducing::Int, rng::Random.AbstractRNG) where {N}
    idx = Random.randperm(rng, length(xs))[1:n_inducing]
    return permutedims(reduce(hcat, xs[idx]))
end

# The negative of Titsias (2009, eq. 9) in the whitened form of the GPflow SGPR notes (both
# under References), with their σ²I generalized to Σ = diag(v), which carries the known
# per-point Monte Carlo variances. It equals AbstractGPs' `-elbo(VFE(fz), fx, y)` (the tests
# compare them), but only M×N and M×M arrays appear, so Zygote's backward pass stays O(NM);
# through AbstractGPs' `elbo` it materializes dense N×N matrices, about 4.7·N² Float64 per
# gradient (143 MiB at N=2000, ~9 GB at N=15,625).
function negative_elbo(fx, fz, xs, y, v)
    # The closed form drops mean(fx); build_gp_prior only makes zero-mean priors.
    # A K_uu that is not positive definite rejects the proposal, as in the exact GP (_factorize!):
    # Inf lets the line search step back, where an exception would end every start.
    Kuu = cholesky(Symmetric(cov(fz)); check=false)
    LinearAlgebra.issuccess(Kuu) || return Inf
    V = Kuu.L \ cov(fz, fx)                            # M×N: L⁻¹ K_uf
    A = V ./ permutedims(sqrt.(v))                     # M×N: L⁻¹ K_uf Σ^(-1/2)
    LB = cholesky(Symmetric(A * A' + I))               # M×M: B = AAᵀ + I
    r = y ./ sqrt.(v)                                  # Σ^(-1/2) y; zero prior mean, y centered by prep_fit
    c = LB.L \ (A * r)
    trace_correction = sum((var(fx.f, xs) .- vec(sum(abs2, V; dims=1))) ./ v)   # tr(Σ⁻¹(K_ff − Q_ff))
    return (length(y) * log(2π) + sum(log, v) + logdet(LB) + sum(abs2, r) - sum(abs2, c) + trace_correction) / 2
end

function make_sparse_gp_loss(xs::Vector{SVector{N,Float64}}, y::Vector{Float64}, ::Type{K};
    jitter_term=GP_JITTER,
    known_noise_var=nothing,
) where {N,K<:KernelFunctions.Kernel}

    noise_offset = known_noise_var === nothing ? 0.0 : mean(known_noise_var)

    return nt -> begin
        θ = (; σ2=nt.σ2, ℓ=nt.ℓ, noise_var=nt.noise_var)
        fx, fz = build_finite_gps(θ, K, xs, nt.z; jitter_term=jitter_term, known_noise_var=known_noise_var)

        # The diagonal of Σ, the same values build_finite_gps put on fx.
        noise = ParameterHandling.value(θ.noise_var) + jitter_term
        v = known_noise_var === nothing ? fill(noise, length(y)) : noise .+ known_noise_var
        nelbo = negative_elbo(fx, fz, xs, y, v)

        # Same SNR penalty as the exact GP (snr_penalty in gp_gradients.jl).
        return nelbo + snr_penalty(θ; jitter_term=jitter_term, noise_offset=noise_offset)
    end
end

# The hyperparameters and inducing points of a flat optimizer vector (floor_positive reads only
# σ2/ℓ/noise_var, so the extra `z` field passes through it).
function sparse_hyperparameters_from_flat(unflatten, x::AbstractVector)
    nt = unflatten(Float64.(x))
    z = Matrix{Float64}(nt.z)
    all(isfinite, z) || throw(ArgumentError("Inducing points must be finite; got $z."))
    return (θ=KernelHyperparameters(floor_positive(nt)), z=z)
end

# Value and gradient of `loss_packed` from one Zygote reverse pass, in the form
# NLSolversBase.only_fg! takes, so they don't each recompute the Cholesky/logpdf.
function zygote_fg!(loss_packed)
    # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/#avoid-repeating-computations
    return function (F, G, x)
        if F !== nothing && G !== nothing
            val, grad = Zygote.withgradient(loss_packed, x)
            G .= only(grad)
            return val
        elseif G !== nothing
            grad = Zygote.gradient(loss_packed, x)
            G .= only(grad)
            return nothing
        elseif F !== nothing
            return loss_packed(x)
        end
    end
end

# Zygote-differentiated joint optimization of (kernel hyperparameters, inducing points) over
# the negative VFE ELBO, with z in the same flattened parameter vector as the
# hyperparameters, so Optim/Zygote see one unconstrained optimization problem.
function optimize_sparse_loss_zygote(loss, θ_init::KernelHyperparameters, z_init::AbstractMatrix{Float64}; maxiter=10_000, show_trace::Bool=false)

    # With the inducing points among the parameters, |g| never reaches Optim's 1e-8 and x/f
    # never stall exactly, so without a tolerance on f every start ran to maxiter.
    options = Optim.Options(; iterations=maxiter, show_trace, f_reltol=1e-6)

    init = (; σ2=θ_init.σ2, ℓ=θ_init.ℓ, noise_var=θ_init.noise_var, z=Matrix{Float64}(z_init))
    θ_flat_init, unflatten = flatten_hyperparameters(init)

    result = optimize(NLSolversBase.only_fg!(zygote_fg!(loss ∘ unflatten)), θ_flat_init, gp_optimizer(), options; inplace=false)
    show_trace && println(result)

    # The minimizer, else the start, each scored by its objective: a start the optimizer could not
    # move to a valid point still competes, as the exact GP's does through its best candidate.
    opt, chosen = first_valid_candidate(x -> sparse_hyperparameters_from_flat(unflatten, x),
        result.minimizer, θ_flat_init)
    fmin = chosen == 1 ? Optim.minimum(result) : loss(unflatten(θ_flat_init))
    return opt.θ, opt.z, result, fmin
end

function find_sparse_hyperparameters(
    xs::Vector{SVector{N,Float64}}, y::Vector{Float64},
    hyperparameter_sets::Vector{KernelHyperparameters}, ::Type{K},
    z_init::AbstractMatrix{Float64};
    label=nothing, maxiter::Int=10_000,
    show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing,
) where {N,K<:KernelFunctions.Kernel}

    loss = make_sparse_gp_loss(xs, y, K; known_noise_var=known_noise_var)

    i, results = best_start(hyperparameter_sets, K) do start
        θ_opt, z_opt, opt_result, fmin = optimize_sparse_loss_zygote(loss, start, z_init; maxiter=maxiter, show_trace)
        (θ=θ_opt, z=z_opt, fmin=fmin, opt=opt_result)
    end
    best = results[i]

    if !Optim.converged(best.opt)
        log_nonconvergence(label, K, i, hyperparameter_sets[i], best.θ, best.opt; gradient=:zygote)
    end

    if sparse_fit_collapsed(best.θ)
        collapsed = findall(r -> isfinite(r.fmin) && sparse_fit_collapsed(r.θ), results)
        @warn "Sparse GP fit collapsed to the noise-only solution (σ² ≪ noise_var): the surrogate predicts the training mean everywhere. Start from longer lengthscales (see hyperparameter_div_bounds) or use more inducing points." label = (label === nothing ? "(unlabeled)" : label) kernel = K best_start = i collapsed_starts = collapsed n_starts = length(results) final_θ = format_hyperparameters(best.θ)
    end

    # A collapsed fit is Optim-converged, but it is no surrogate of the function.
    return (θ=best.θ, z=best.z, converged=Optim.converged(best.opt) && !sparse_fit_collapsed(best.θ))
end

# The VFE bound has a degenerate optimum at σ² → 0, σ_n² → var(y): the model explains
# everything as noise and the posterior mean is identically zero. It is reached whenever the
# initial lengthscales are short relative to the inducing-point spacing (see
# hyperparameter_div_bounds), and Optim reports it as converged, so it is only visible in θ.
# Genuine fits have σ² of the order of noise_var or above; collapsed ones sit around 1e-8·noise_var.
# A good sanity check in general: in practice there is not much use in modelling a function
# whose noise variance exceeds its signal variance (Deisenroth, Luo & van der Wilk, 2020,
# *A Practical Guide to Gaussian Processes*, §5.1).
sparse_fit_collapsed(θ::KernelHyperparameters) =
    ParameterHandling.value(θ.σ2) < 1e-4 * ParameterHandling.value(θ.noise_var)

"""
    fit_sparse_gp_surrogate(prep, K, fit_config, z_init, label=nothing) -> (; surrogate, θ, z, converged, scale)

Fit one sparse (VFE) GP with kernel `K` to the standardized training data in `prep`:
the hyperparameters and inducing points `z` from `find_sparse_hyperparameters`, starting
at `z_init`, and whether that fit `converged` without collapsing, then the VFE posterior at
them. `label` names the fit in warnings.
"""
function fit_sparse_gp_surrogate(
    prep::SurrogatePrepped,
    ::Type{K},
    fit_config::FitSparseGPConfig,
    z_init::AbstractMatrix{Float64},
    label=nothing,
) where {K<:KernelFunctions.Kernel}

    Xvec = X_to_svectors(prep.train_s.X)
    y_s = prep.train_s.y

    v = gp_noise_var(fit_config, prep)

    θ_optim, z_optim, converged = find_sparse_hyperparameters(
        Xvec, y_s, prep.hyper_sets, K, z_init;
        label=label,
        maxiter=fit_config.maxiter,
        show_trace=fit_config.show_trace,
        known_noise_var=v,
    )

    θ_nt = as_namedtuple(θ_optim)
    σn2 = ParameterHandling.value(θ_optim.noise_var) + GP_JITTER
    fx, fz = build_finite_gps(θ_nt, K, Xvec, z_optim; known_noise_var=v)
    gp_post = posterior(VFE(fz), fx, y_s)

    post = GPSurrogate(gp_post, v === nothing ? σn2 : σn2 .+ v)
    return (surrogate=post, θ=θ_optim, z=z_optim, converged, scale=prep.train_s.scale)
end
