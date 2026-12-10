## The exact GP's negative log marginal likelihood (NLML) and its closed-form gradient, plus
## the SNR penalty both GP losses add. GPML = Rasmussen & Williams (2006), *Gaussian Processes
## for Machine Learning*, https://gaussianprocess.org/gpml/. test/surrogates/gp_gradients_test.jl
## checks value and gradient against AbstractGPs' logpdf, Zygote and finite differences.

## Added to the covariance's diagonal for numerical stability. One value for the loss, its
## gradient and the fitted surrogate, so that all three factorize the same matrix.
const GP_JITTER = 1e-7

################################
## Derivatives of the kernels ##
################################

## dcoef(r²) = -2·dk/d(r²) = -(1/r)·dk/dr for the unit-variance kernels k(r): GPML eq. 4.9
## (SE) and eqs. 4.16–4.17 (Matérn; 7/2 is p = 3 in 4.16). E.g. Matérn-5/2, s = √5·r:
## dk/ds = -(s/3)(1+s)e^-s, so dcoef = (5/3)(1+s)e^-s. RBFKernel and Matern12Kernel are
## aliases of SqExponentialKernel and ExponentialKernel.
@inline function kernel_dcoef(::Type{SqExponentialKernel}, r2)
    isinf(r2) && return 0.0
    return exp(-0.5 * r2)
end

@inline function kernel_dcoef(::Type{ExponentialKernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    # e^-r/r multiplies Δ_d² = 0 at r = 0, so 0 there instead of NaN.
    return r > 0.0 ? exp(-r) / r : 0.0
end

@inline function kernel_dcoef(::Type{Matern32Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(3.0) * r
    return 3.0 * exp(-s)
end

@inline function kernel_dcoef(::Type{Matern52Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(5.0) * r
    return (5.0 / 3.0) * (1.0 + s) * exp(-s)
end

@inline function kernel_dcoef(::Type{Matern72Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(7.0) * r
    return (7.0 / 5.0) * (1.0 + s + s^2 / 3.0) * exp(-s)
end

#########################################
## The SNR penalty and a gradient guard ##
#########################################

## Penalizes extreme signal-to-noise ratios, P = (log(σf/σn) / log MAX_SNR)^power; form and
## power from Deisenroth, Luo & van der Wilk (2020), *A Practical Guide to Gaussian Processes*,
## §6.2.2. `noise_offset`, the mean known variance (0 without known noise), and the jitter
## make σn the total assumed noise rather than the nugget alone.
const MAX_SNR = 1e5
const SNR_PENALTY_POWER = 50

function snr_penalty(θ; jitter_term=GP_JITTER, noise_offset=0.0)
    σ2        = ParameterHandling.value(θ.σ2)
    noise_var = ParameterHandling.value(θ.noise_var)
    logsnr    = 0.5 * (log(σ2) - log(noise_var + noise_offset + jitter_term))
    return (logsnr / log(MAX_SNR))^SNR_PENALTY_POWER
end

## The penalty's gradient. The optimizer's gradient must include it, or it would follow a
## different objective than the one it evaluates.
function snr_penalty_gradient(θ; jitter_term=GP_JITTER, noise_offset=0.0)
    σ2        = ParameterHandling.value(θ.σ2)
    noise_var = ParameterHandling.value(θ.noise_var)
    σn2       = noise_var + noise_offset + jitter_term
    logsnr    = 0.5 * (log(σ2) - log(σn2))

    log_maxSNR = log(MAX_SNR)
    dP_dlogsnr = SNR_PENALTY_POWER * (logsnr / log_maxSNR)^(SNR_PENALTY_POWER - 1) / log_maxSNR  # ∂P/∂log(σf/σn)

    return (;
        σ2        =  dP_dlogsnr / (2 * σ2),    # ∂log(σf/σn)/∂σ2        =  1/(2·σ2)
        ℓ         = zeros(length(θ.ℓ)),        # penalty does not depend on lengthscales
        noise_var = -dP_dlogsnr / (2 * σn2),   # ∂log(σf/σn)/∂noise_var = −1/(2·σn2)
    )
end

## Replaces non-finite gradient entries (a bad proposal) with finite, nonzero ones and returns
## whether there were any, so that the caller reports an Inf objective for that proposal.
function sanitize_gradient!(G)
    had_nonfinite = false
    @inbounds for i in eachindex(G)
        gi = G[i]
        if !isfinite(gi)
            had_nonfinite = true
            G[i] = isinf(gi) ? copysign(1.0, gi) : 1.0
        end
    end
    return had_nonfinite
end

############################
## Fused value + gradient ##
############################
## The NLML and its gradient from one Cholesky factorization, in place. Gradient: GPML
## eq. 5.9, ∂log p(y)/∂θ_k = ½·tr(W·∂K/∂θ_k) with α = K⁻¹y and W = ααᵀ − K⁻¹; both matrices
## are symmetric, so the trace is the O(n²) elementwise sum ⟨W, ∂K/∂θ_k⟩ (GPML p. 114, fn. 5).

## The n×n work buffers of one fit, reused in every optimizer iteration: `Kbase` keeps K_base;
## `Kfac` holds K, then its Cholesky factor; `A` holds K⁻¹, then W = ααᵀ − K⁻¹.
struct GPGradCache
    Kbase::Matrix{Float64}
    Kfac::Matrix{Float64}
    A::Matrix{Float64}
    α::Vector{Float64}
end
GPGradCache(n::Int) = GPGradCache(Matrix{Float64}(undef, n, n), Matrix{Float64}(undef, n, n),
                                Matrix{Float64}(undef, n, n), Vector{Float64}(undef, n))

## A proposal with a hyperparameter at 0, Inf or NaN is rejected before K is built.
@inline function _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var)
    return isfinite(σ2) && isfinite(noise_var) && all(isfinite, ℓ) &&
           σ2 > 0.0 && noise_var > 0.0 && all(>(0.0), ℓ)
end

## The gradient of a rejected proposal; `sanitize_gradient!` makes it finite and flags it.
_nan_gradient(p::Int) = (; σ2 = NaN, ℓ = fill(NaN, p), noise_var = NaN)

## Known per-point noise variance on the diagonal.
@inline known_noise(::Nothing, ::Int) = 0.0
@inline known_noise(v::AbstractVector{Float64}, i::Int) = @inbounds v[i]

## K = σ2·K_base(ℓ) + diag(v) + σn2·I, built into the cache and factorized in place; `nothing`
## if it is not positive definite. σ2·K_base + diag(v) is the stochastic-kriging covariance
## τ²R_M(θ) + Σ̂_ε of Ankenman, Nelson & Staum (2010, Eq. 20), with Σ̂_ε = Diag(S²(xᵢ)/nᵢ)
## (their Eq. 16–17); σn2·I is our addition on top of it. `v` is the known Monte Carlo
## variance per training point (`nothing` = none).
function _factorize!(cache::GPGradCache, xs, σ2, σn2, ℓ, ::Type{Kern}, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n = size(xs, 1)
    KernelFunctions.kernelmatrix!(cache.Kbase, with_lengthscale(Kern(), ℓ), RowVecs(xs))
    @inbounds for idx in eachindex(cache.Kfac, cache.Kbase)
        cache.Kfac[idx] = σ2 * cache.Kbase[idx]
    end
    @inbounds for i in 1:n
        cache.Kfac[i, i] += σn2 + known_noise(v, i)
    end
    try
        return LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(cache.Kfac); check=true)
    catch err
        (err isa LinearAlgebra.PosDefException || err isa ArgumentError) && return nothing
        rethrow()
    end
end

## The NLML alone (step 1), for the line search's value-only probes.
function gp_nll!(cache::GPGradCache, xs, θ, y::Vector{Float64}, ::Type{Kern}, jitter::Float64 = GP_JITTER, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n = size(xs, 1)
    σ2 = ParameterHandling.value(θ.σ2); ℓ = ParameterHandling.value.(θ.ℓ)
    noise_var = ParameterHandling.value(θ.noise_var)

    _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var) || return Inf

    C = _factorize!(cache, xs, σ2, noise_var + jitter, ℓ, Kern, v)
    C === nothing && return Inf
    copyto!(cache.α, y); LinearAlgebra.ldiv!(C, cache.α)        # α = K⁻¹ y
    return 0.5 * LinearAlgebra.dot(y, cache.α) + 0.5 * LinearAlgebra.logdet(C) + n / 2 * log(2π)
end

## The NLML and its gradient in log coordinates (steps 1-5).
function gp_nll_and_grad!(cache::GPGradCache, xs, θ, y::Vector{Float64}, ::Type{Kern}, jitter::Float64 = GP_JITTER, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n, p = size(xs)
    σ2 = ParameterHandling.value(θ.σ2); ℓ = ParameterHandling.value.(θ.ℓ)
    noise_var = ParameterHandling.value(θ.noise_var)

    _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var) || return Inf, _nan_gradient(p)
    C = _factorize!(cache, xs, σ2, noise_var + jitter, ℓ, Kern, v)
    C === nothing && return Inf, _nan_gradient(p)

    # 1. α = K⁻¹y and the NLML = ½yᵀα + ½log|K| + (n/2)log 2π (GPML Algorithm 2.1, eq. 5.8).
    α = cache.α
    copyto!(α, y); LinearAlgebra.ldiv!(C, α)
    nlml = 0.5 * LinearAlgebra.dot(y, α) + 0.5 * LinearAlgebra.logdet(C) + n / 2 * log(2π)

    # 2. A := K⁻¹ from the Cholesky factor (potri: 2n³/3 flops, not 2n³ for C \ I; it fills
    #    one triangle, then mirrored), then A := ααᵀ − K⁻¹ = W.
    A = cache.A
    copyto!(A, C.factors)
    LinearAlgebra.LAPACK.potri!(C.uplo, A)
    LinearAlgebra.copytri!(A, C.uplo)
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = α[i] * α[j] - A[i, j]
    end

    # 3. σ2: ½·tr(W·K_base) = ½·⟨W, K_base⟩; noise_var: ½·tr(W·I) = ½·tr(W).
    g_σ2 = 0.5 * LinearAlgebra.dot(A, cache.Kbase)
    g_noise = 0.0
    @inbounds for i in 1:n; g_noise += A[i, i]; end
    g_noise *= 0.5

    # 4. ℓ_d: r² = Σ_d (Δ_d/ℓ_d)² with Δ_d = x_id − x_jd is the ARD distance (GPML eqs. 5.1–5.2,
    #    M₂ = diag(ℓ)⁻²), the same r² KernelFunctions' with_lengthscale uses for K_base.
    #    ∂r²/∂ℓ_d = -2Δ_d²/ℓ_d³ gives ∂k/∂ℓ_d = dcoef(r²)·Δ_d²/ℓ_d³, and in log coordinates
    #    ∂K_ij/∂logℓ_d = σ2·dcoef(r²_ij)·(Δ_d/ℓ_d)², summed over the pairs i < j (the diagonal
    #    is 0, W is symmetric). If (Δ_d/ℓ_d)² overflows (a tiny ℓ_d), the kernel and its
    #    derivative are 0 for that pair, so it is skipped instead of computing 0·Inf = NaN.
    g_logℓ = zeros(p)
    @inbounds for j in 2:n, i in 1:(j-1)   # down the columns of A, as Julia stores them
        r2 = 0.0
        for d in 1:p
            z = (xs[i, d] - xs[j, d]) / ℓ[d]
            r2 += z * z
        end
        coef = σ2 * kernel_dcoef(Kern, r2)
        wij = A[i, j]
        for d in 1:p
            z2 = ((xs[i, d] - xs[j, d]) / ℓ[d])^2
            isfinite(z2) && (g_logℓ[d] += wij * coef * z2)
        end
    end

    # 5. Log coordinates, ∂/∂logθ = θ·∂/∂θ (×σ2, ×noise_var; ℓ is already ∂/∂logℓ), and the
    #    sign: the sums above are the gradient of +log p(y), the NLML's is its negative.
    grad = (; σ2 = -g_σ2 * σ2, ℓ = -g_logℓ, noise_var = -g_noise * noise_var)
    return nlml, grad
end
