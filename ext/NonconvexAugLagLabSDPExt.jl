# Semidefinite relaxation for AugLagAlg.
#
# Projected augmented Lagrangian (Sun-Sun-Zhang, the default): the penalty
# term is
#     φ(x) = (1/2ρ) (‖Π_{S₊ⁿ}(Y - ρ P(x))‖²_F - ‖Y‖²_F)
# with multiplier update Y ← Π_{S₊ⁿ}(Y - ρ P(x)). Gradients flow through the
# analytic rrule of `project_psd`.
#
# Logdet interior barrier (`penalty = :logdet` / `:mixed_logdet`, clean-room
# Kočvara-Stingl-style log-det barrier with the outer penalty as the barrier
# parameter): the subproblem term is
#     φ(x) = (1/ρ) ψ(P(x)),   ψ(P) = -log det P  (P ≻ 0)
# with a spectral C² quadratic extension below δ for PSD-boundary/non-PD
# probes, so subproblems stay defined everywhere. The effective dual is the
# barrier derivative
#     Y = (1/ρ) V diag(g(λ)) Vᵀ,   g(λ) = -ψ'(λ) > 0
# and the multiplier update records that value; the linear term ⟨Y, P⟩ is
# deliberately NOT added to the subproblem objective (adding the updated
# dual there cancels the barrier gradient exactly and makes the kernel
# degenerate). This is an interior barrier method with domain-preserving
# globalization, not a nonlinear-rescaling AL multiplier method; the KKT
# diagnostic uses the same implied dual.
module NonconvexAugLagLabSDPExt

using NonconvexAugLagLab
using NonconvexCore: VecModel, value_gradient, AbstractConstraint
import NonconvexAugLagLab:
    _sd_violation, _sd_terms, _sd_multiplier_update!, _sd_init, _sd_kkt
using NonconvexSemidefinite: NonconvexSemidefinite
using NonconvexSemidefinite: project_psd, psd_infeasibility
using NonconvexSemidefinite: NonconvexSemidefinite, ChainRulesCore
# Block-aware helpers when a NonconvexSemidefinite with BlockSDConstraint is
# loaded; fall back to the single-matrix contract for the registered 0.3.x.
if isdefined(NonconvexSemidefinite, :_sd_blocks)
    using NonconvexSemidefinite: _sd_blocks, _sd_dims
    function NonconvexAugLagLab._sd_blocks_hook(c::NonconvexCore.AbstractConstraint, x)
        return _sd_blocks(c, x)
    end
else
    _sd_blocks(c::NonconvexCore.SDConstraint, x) = (c(x),)
    _sd_dims(c::NonconvexCore.SDConstraint) = [c.dim]
end
using LinearAlgebra

# PSD-projection hook for the SQSDP dual recovery
function NonconvexAugLagLab._sd_project_psd(M::AbstractMatrix)
    return project_psd((Matrix(M) .+ Matrix(M)') ./ 2)
end

# Zygote cannot trace through LAPACK (`logdet` -> foreigncall); the analytic
# rrule d/dP logdet(Symmetric(P)) = inv(P)' feeds the quasi-Newton gradient.
_sd_logdet(P::AbstractMatrix) = logdet(Symmetric(P))
function ChainRulesCore.rrule(::typeof(_sd_logdet), P::AbstractMatrix)
    y = logdet(Symmetric(P))
    return y, Δ -> (ChainRulesCore.NoTangent(), Δ .* inv(Matrix(Symmetric(P)))')
end

# ------------------------------------------------------------------
# Logdet nonlinear-rescaling kernel (smooth, domain-global)
# ------------------------------------------------------------------
# The barrier term (1/ρ) Σᵢ ψ(λᵢ(P)) with ψ(λ) = -log(λ) for λ ≥ δ and a
# C² quadratic extension below δ (matched in value, first and second
# derivative at λ = δ), so the kernel is defined and C² on all of Sym(n) —
# including the PSD cone boundary, where the old isposdef() switch jumped
# between a divergent barrier and a finite projected term. The extension's
# slope g(λ) = -ψ'(λ) is positive and bounded by 1/δ:
#     g(λ) = 1/λ                         (λ ≥ δ)
#          = 1/δ + (δ - λ)/δ²            (λ < δ)
# and determines the implied multiplier U = (1/ρ) V diag(g(λ)) Vᵀ, which
# enters both the multiplier update and the KKT residual hook.
const _LOGDET_DELTA = 1e-6

function _logdet_barrier_value(P::AbstractMatrix; δ::Real=_LOGDET_DELTA)
    ev = eigen(Symmetric(P))
    val = 0.0
    @inbounds for λ in ev.values
        if λ >= δ
            val += -log(λ)
        else
            t = δ - λ
            val += -log(δ) + t / δ + t^2 / (2δ^2)
        end
    end
    return val
end

function ChainRulesCore.rrule(
    ::typeof(_logdet_barrier_value), P::AbstractMatrix; δ::Real=_LOGDET_DELTA
)
    ev = eigen(Symmetric(P))
    val = 0.0
    slopes = similar(ev.values)
    @inbounds for i in eachindex(ev.values)
        λ = ev.values[i]
        if λ >= δ
            val += -log(λ)
            slopes[i] = 1 / λ
        else
            t = δ - λ
            val += -log(δ) + t / δ + t^2 / (2δ^2)
            slopes[i] = 1 / δ + t / δ^2
        end
    end
    # d/dP Σψ(λ) is the symmetric matrix function V diag(ψ'(λ)) Vᵀ
    G = -(ev.vectors * Diagonal(slopes) * ev.vectors')
    G = (G + G') / 2
    return val, Δ -> (ChainRulesCore.NoTangent(), Δ .* G)
end

# Effective logdet dual U = (1/ρ) V diag(g(λ)) Vᵀ ⪰ 0 (bounded by 1/(ρδ)).
function _logdet_dual(B::AbstractMatrix, ρ; δ::Real=_LOGDET_DELTA)
    ev = eigen(Symmetric(B))
    slopes = similar(ev.values)
    @inbounds for i in eachindex(ev.values)
        λ = ev.values[i]
        slopes[i] = λ >= δ ? 1 / λ : 1 / δ + (δ - λ) / δ^2
    end
    U = (ev.vectors * Diagonal(slopes) * ev.vectors') ./ ρ
    return project_psd((U + U') / 2)
end

function NonconvexAugLagLab._sd_violation(model::VecModel, i::Int, x::AbstractVector)
    return [psd_infeasibility(B) for B in _sd_blocks(model.sd_constraints.fs[i], x)]
end

function NonconvexAugLagLab._sd_init(model::VecModel, sd_rel, ρ)
    isempty(sd_rel) && return nothing
    return [zeros(d, d) for sd in model.sd_constraints.fs[sd_rel] for d in _sd_dims(sd)]
end

_projected_term(Y, ρ, B) = begin
    Z = project_psd(Y - ρ * B)
    (sum(abs2, Z) - sum(abs2, Y)) / (2ρ)
end

_logdet_term(Y, ρ, B) = (1 / ρ) * _logdet_barrier_value(B)

function NonconvexAugLagLab._sd_terms(model::VecModel, sd_rel, ρ, x, Y, penalty)
    fns = model.sd_constraints.fs
    use_logdet = penalty in (:logdet, :mixed_logdet)
    return x -> begin
        val = 0.0
        k = 1
        for i in sd_rel
            for B in _sd_blocks(fns[i], x)
                val += use_logdet ? _logdet_term(Y[k], ρ, B) : _projected_term(Y[k], ρ, B)
                k += 1
            end
        end
        return val
    end
end

function NonconvexAugLagLab._sd_multiplier_update!(
    model::VecModel, sd_rel, ρ, x, Y, penalty
)
    use_logdet = penalty in (:logdet, :mixed_logdet)
    k = 1
    for i in sd_rel
        for B in _sd_blocks(model.sd_constraints.fs[i], x)
            Y[k] = if use_logdet
                # Effective dual implied by the smooth logdet barrier's
                # derivative, U = (1/ρ) V diag(g(λ)) Vᵀ (matching the
                # kernel derivative and the KKT diagnostic; it is recorded
                # as the multiplier estimate, not added linearly to the
                # subproblem objective).
                _logdet_dual(B, ρ)
            else
                project_psd(Y[k] - ρ * B)
            end
            k += 1
        end
    end
    return Y
end

# Cone KKT residuals of the relaxed semidefinite constraints: primal
# infeasibility `psd_infeasibility(B)`, the relative projection residual
# ‖Y − Z‖/max(‖Y‖, 1) of the multiplier fixed point, the complementarity
# |⟨Z, P(x)⟩| and the stationarity gradient contribution −∇⟨Z, P(x)⟩ in
# original units (∇f − DP(x)·Z = 0 for P(x) ⪰ 0; Z held fixed — the
# effective-dual convention; one reverse pass per block). The effective
# dual Z is the one implied by the active penalty kernel: the projected
# quadratic Z = Π(Y − ρP) by default, or the smooth logdet kernel's
# implied dual in the logdet modes (matching the logdet multiplier update).
function NonconvexAugLagLab._sd_kkt(
    model::VecModel, sd_rel, x, Y, ρ; penalty::Symbol=:quadratic
)
    use_logdet = penalty in (:logdet, :mixed_logdet)
    fns = model.sd_constraints.fs
    feas = 0.0
    proj_resid = 0.0
    comp = 0.0
    gstat = zeros(length(x))
    k = 1
    for i in sd_rel
        blocks = _sd_blocks(fns[i], x)
        for (j, B) in enumerate(blocks)
            feas = max(feas, psd_infeasibility(B))
            Z = if use_logdet
                _logdet_dual(B, ρ)
            else
                project_psd(Y[k] - ρ * B)
            end
            proj_resid = max(proj_resid, norm(Y[k] .- Z) / max(norm(Y[k]), 1.0))
            comp = max(comp, abs(dot(Z, B)))
            gj = value_gradient(z -> begin
                bs = _sd_blocks(fns[i], z)
                dot(Z, bs[j])
            end, x)[2]
            # stationarity of the cone Lagrangian is ∇f − DP(x)·Z = 0
            # (P(x) ⪰ 0 with multiplier Z ⪰ 0), so the contribution enters
            # the residual sum with a minus sign
            gj === nothing || (gstat .-= gj)
            k += 1
        end
    end
    return feas, proj_resid, comp, gstat
end

end
