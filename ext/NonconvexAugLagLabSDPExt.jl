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
import NonconvexAugLagLab:
    _set_psd_violation, _set_psd_init, _set_psd_term, _set_psd_update!
import NonconvexAugLagLab: _set_is_psd, _component_dim
using NonconvexSemidefinite: NonconvexSemidefinite
using NonconvexSemidefinite:
    project_psd,
    project_psd_batch,
    psd_infeasibility,
    psd_neg_eig,
    psd_infeasibility_batch,
    partition_blocks,
    PSDCone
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

# The PSDCone components of function-in-set constraints are semidefinite.
NonconvexAugLagLab._set_is_psd(::PSDCone) = true
NonconvexAugLagLab._component_dim(s::PSDCone) = s.dim

# PSD-projection hook for the SQSDP dual recovery
function NonconvexAugLagLab._sd_project_psd(M::AbstractMatrix)
    return project_psd((Matrix(M) .+ Matrix(M)') ./ 2)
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

_logdet_term(ρ, B) = (1 / ρ) * _logdet_barrier_value(B)

function NonconvexAugLagLab._sd_terms(model::VecModel, sd_rel, ρ, x, Y, penalty)
    fns = model.sd_constraints.fs
    use_logdet = penalty in (:logdet, :mixed_logdet)
    return x -> begin
        val = 0.0
        k = 1
        for i in sd_rel
            for B in _sd_blocks(fns[i], x)
                val += use_logdet ? _logdet_term(ρ, B) : _projected_term(Y[k], ρ, B)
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

# ------------------------------------------------------------------
# PSD components of function-in-set constraints: the same projected ALM,
# applied to the single matrix each PSDCone component evaluates to (the
# chordal transform flattens products into one PSDCone per clique).
# ------------------------------------------------------------------

function NonconvexAugLagLab._set_psd_violation(vi::AbstractMatrix, sc)
    return [psd_infeasibility(vi) / sc]
end

function NonconvexAugLagLab._set_psd_init(c::FunctionInSet, ρ)
    comps = NonconvexCore.components(c.set)
    return [zeros(d, d) for s in comps if s isa PSDCone for d in (s.dim,)]
end

function NonconvexAugLagLab._set_psd_term(Y::AbstractMatrix, ρ, vi::AbstractMatrix, penalty)
    use_logdet = penalty in (:logdet, :mixed_logdet)
    return use_logdet ? _logdet_term(ρ, vi) : _projected_term(Y, ρ, vi)
end

# ------------------------------------------------------------------
# Batched PSD penalty: ONE call with an analytic rrule instead of a
# per-block loop, so reverse-mode AD sees a single primitive. The PSD
# components are selected from the raw bundle value/components inside the
# native function — no traced filtering or tuple construction.
# ------------------------------------------------------------------

"""
    _set_psd_terms(Y, ρ, v::Union{Tuple,AbstractVector}, comps::Union{Tuple,AbstractVector}, penalty::Symbol)

The combined penalty of all semidefinite components of one bundle
evaluation `v` (the `PSDCone` components of `comps`, with one multiplier
matrix per component in `Y`): the sum of the per-block projected or logdet
terms. Defined with an analytic [`rrule`](@ref): the selection and the
block loop are native in the forward pass, and the pullback scatters the
cotangent back to the PSD slots of `v` (all other slots get `NoTangent`).

The projected branch has ∂φ/∂P = -Π₊(Y - ρP) and ∂φ/∂Y = (Π₊(Y - ρP) - Y)/ρ;
the logdet branch (P ≻ 0) has ∂φ/∂P = Y - P⁻¹/ρ and ∂φ/∂Y = P.
"""
# The cotangent of the bundle value keeps the primal's shape: a tuple for
# tuple bundles, the vector itself for vector bundles.
_dv_output(v, Δv) = v isa Tuple ? Tuple(Δv) : Δv

# The batched path applies when every PSD component has the same
# dimension, the penalty has no logdet branch AND the batched primitive
# exists (NonconvexSemidefinite 0.5; the registered 0.4.x falls back to
# the per-block loop): the blocks are gathered
# into ONE 3D array (the partition of the bundle value), the penalty is
# ONE `project_psd_batch` primitive with an analytic rrule, and the
# pullback scatters the cotangents back to all partitions at once — no
# per-block differentiable loop.
# no giant tuples: `comps` may hold tens of thousands of PSDCone
# components and must never be collected into an NTuple (type blow-up).
_first_psd_dim(comps) = begin
    for s in comps
        s isa PSDCone && return s.dim
    end
    return -1
end

function _batched_psd_ok(comps, penalty::Symbol)
    isdefined(NonconvexSemidefinite, :project_psd_batch) || return false
    return !(penalty in (:logdet, :mixed_logdet)) && begin
        d0 = _first_psd_dim(comps)
        ok = true
        for s in comps
            s isa PSDCone && s.dim != d0 && (ok=false; break)
        end
        ok
    end
end

function NonconvexAugLagLab._set_psd_terms(
    Y::AbstractVector,
    ρ,
    v::Union{Tuple,AbstractVector},
    comps::Union{Tuple,AbstractVector},
    scales,
    penalty::Symbol,
)
    if !_batched_psd_ok(comps, penalty)
        use_logdet = penalty in (:logdet, :mixed_logdet)
        s = 0.0
        k = 1
        for (idx, (vi, set)) in enumerate(zip(v, comps))
            set isa PSDCone || continue
            P = vi ./ scales[idx]
            s += use_logdet ? _logdet_term(ρ, P) : _projected_term(Y[k], ρ, P)
            k += 1
        end
        return s
    end
    kpsd = [k for (k, set) in enumerate(comps) if set isa PSDCone]
    isempty(kpsd) && return 0.0
    d = _first_psd_dim(comps)
    nb = length(kpsd)
    A3 = zeros(d, d, nb)
    Y3 = zeros(d, d, nb)
    for (l, k) in enumerate(kpsd)
        A3[:, :, l] .= v[k] ./ scales[k]
        Y3[:, :, l] .= Y[l]
    end
    Z3 = project_psd_batch(Y3 .- ρ .* A3)
    s = 0.0
    for l in 1:nb
        s += (sum(abs2, @view Z3[:, :, l]) - sum(abs2, @view Y3[:, :, l])) / (2ρ)
    end
    return s
end

function ChainRulesCore.rrule(
    ::typeof(NonconvexAugLagLab._set_psd_terms),
    Y::AbstractVector,
    ρ,
    v::Union{Tuple,AbstractVector},
    comps::Union{Tuple,AbstractVector},
    scales,
    penalty::Symbol,
)
    if !_batched_psd_ok(comps, penalty)
        use_logdet = penalty in (:logdet, :mixed_logdet)
        s = 0.0
        Zs = Matrix{Float64}[]
        logdet_flags = Bool[]
        k = 1
        for (idx, (vi, set)) in enumerate(zip(v, comps))
            set isa PSDCone || continue
            P = vi ./ scales[idx]
            if use_logdet
                push!(logdet_flags, true)
                U = _logdet_dual(P, ρ)
                push!(Zs, U)
                s += _logdet_term(ρ, P)
            else
                Zk = project_psd(Y[k] - ρ * P)
                push!(logdet_flags, false)
                push!(Zs, Zk)
                s += (sum(abs2, Zk) - sum(abs2, Y[k])) / (2ρ)
            end
            k += 1
        end
        function _set_psd_terms_loop_pb(Δs)
            Δs = ChainRulesCore.unthunk(Δs)
            if Δs isa ChainRulesCore.AbstractZero
                return (
                    ChainRulesCore.NoTangent(),
                    ChainRulesCore.NoTangent(),
                    ChainRulesCore.NoTangent(),
                    _dv_output(v, fill(ChainRulesCore.NoTangent(), length(v))),
                    ChainRulesCore.NoTangent(),
                    ChainRulesCore.NoTangent(),
                    ChainRulesCore.NoTangent(),
                )
            end
            Δv = Vector{Any}(undef, length(v))
            ΔYs = Vector{Matrix{Float64}}(undef, length(Zs))
            Δρ = 0.0
            k = 1
            for (idx, (vi, set)) in enumerate(zip(v, comps))
                if set isa PSDCone
                    sc = scales[idx]
                    P = vi ./ sc
                    Yk = Y[k]
                    if logdet_flags[k]
                        U = Zs[k]
                        Δv[idx] = Δs .* (-U ./ sc)
                        ΔYs[k] = zero(Yk)
                        Δρ += Δs * (-_logdet_barrier_value(P) / ρ^2)
                    else
                        Zk = Zs[k]
                        Δv[idx] = Δs .* (-Zk ./ sc)
                        ΔYs[k] = Δs .* ((Zk .- Yk) ./ ρ)
                        Δρ +=
                            Δs *
                            (-(sum(abs2, Zk) - sum(abs2, Yk)) / (2ρ^2) - dot(Zk, P) / ρ)
                    end
                    k += 1
                else
                    Δv[idx] = ChainRulesCore.NoTangent()
                end
            end
            return (
                ChainRulesCore.NoTangent(),
                ΔYs,
                Δρ,
                _dv_output(v, Δv),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
            )
        end
        return s, _set_psd_terms_loop_pb
    end
    # batched path
    kpsd = [k for (k, set) in enumerate(comps) if set isa PSDCone]
    if isempty(kpsd)
        return 0.0,
        _ -> (
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
            _dv_output(v, fill(ChainRulesCore.NoTangent(), length(v))),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
        )
    end
    d = _first_psd_dim(comps)
    nb = length(kpsd)
    A3 = zeros(d, d, nb)
    Y3 = zeros(d, d, nb)
    for (l, k) in enumerate(kpsd)
        A3[:, :, l] .= v[k] ./ scales[k]
        Y3[:, :, l] .= Y[l]
    end
    Z3 = project_psd_batch(Y3 .- ρ .* A3)
    s = 0.0
    for l in 1:nb
        s += (sum(abs2, @view Z3[:, :, l]) - sum(abs2, @view Y3[:, :, l])) / (2ρ)
    end
    function _set_psd_terms_batch_pb(Δs)
        Δs = ChainRulesCore.unthunk(Δs)
        if Δs isa ChainRulesCore.AbstractZero
            return (
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
                _dv_output(v, fill(ChainRulesCore.NoTangent(), length(v))),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
            )
        end
        # The cotangent of the quadratic penalty is PROPORTIONAL to the
        # projection: ΔZ = (Δs/ρ)·Z, and the spectral differential of
        # ΔZ ∝ Z is exactly ΔZ itself (the G-matrix Hadamard acts on the
        # diagonal and picks the positive part of θ — which IS θ). So the
        # derivative propagation to ALL partitions is one scaling:
        # ΔW = (Δs/ρ)·Z3, ΔA = -ρ·ΔW, ΔY = ΔW - (Δs/ρ)·Y3. No spectral
        # differentials, no per-block reverse machinery.
        ΔW = (Δs / ρ) .* Z3
        ΔA = -ρ .* ΔW
        ΔY = ΔW .- (Δs / ρ) .* Y3
        Δρ = Δs * (-(sum(abs2, Z3) - sum(abs2, Y3)) / (2ρ^2)) - sum(ΔW .* A3)
        Δv = Vector{Any}(undef, length(v))
        for l in 1:nb
            Δv[kpsd[l]] = ΔA[:, :, l] ./ scales[kpsd[l]]
        end
        for (idx, set) in enumerate(comps)
            set isa PSDCone || (Δv[idx] = ChainRulesCore.NoTangent())
        end
        ΔYs = [ΔY[:, :, l] for l in 1:nb]
        return (
            ChainRulesCore.NoTangent(),
            ΔYs,
            Δρ,
            _dv_output(v, Δv),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
        )
    end
    return s, _set_psd_terms_batch_pb
end

function NonconvexAugLagLab._set_psd_update!(
    Y::AbstractMatrix, ρ, vi::AbstractMatrix, penalty
)
    if penalty in (:logdet, :mixed_logdet)
        Y .= _logdet_dual(vi, ρ)
    else
        Y .= project_psd(Y - ρ * vi)
    end
    return nothing
end

# ------------------------------------------------------------------
# The multiplier terms Σₖ⟨Yₖ, Pₖ⟩ of the PSD components of one bundle —
# linear in both arguments, batched into ONE call with an rrule for the
# KKT-complete stopping test.
# ------------------------------------------------------------------

function NonconvexAugLagLab._set_psd_multiplier_terms(
    Y::AbstractVector,
    v::Union{Tuple,AbstractVector},
    comps::Union{Tuple,AbstractVector},
    scales,
)
    s = 0.0
    k = 1
    for (idx, (vi, set)) in enumerate(zip(v, comps))
        set isa PSDCone || continue
        s += dot(Y[k], vi ./ scales[idx])
        k += 1
    end
    return s
end

function ChainRulesCore.rrule(
    ::typeof(NonconvexAugLagLab._set_psd_multiplier_terms),
    Y::AbstractVector,
    v::Union{Tuple,AbstractVector},
    comps::Union{Tuple,AbstractVector},
    scales,
)
    s = 0.0
    k = 1
    for (idx, (vi, set)) in enumerate(zip(v, comps))
        set isa PSDCone || continue
        s += dot(Y[k], vi ./ scales[idx])
        k += 1
    end
    function _set_psd_multiplier_terms_pullback(Δs)
        Δs = ChainRulesCore.unthunk(Δs)
        if Δs isa ChainRulesCore.AbstractZero
            return (
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
                _dv_output(v, fill(ChainRulesCore.NoTangent(), length(v))),
                ChainRulesCore.NoTangent(),
                ChainRulesCore.NoTangent(),
            )
        end
        Δv = Vector{Any}(undef, length(v))
        ΔYs = Vector{Matrix{Float64}}(undef, length(Y))
        k = 1
        for (idx, (vi, set)) in enumerate(zip(v, comps))
            if set isa PSDCone
                Δv[idx] = Δs .* (Y[k] ./ scales[idx])
                ΔYs[k] = Δs .* (vi ./ scales[idx])
                k += 1
            else
                Δv[idx] = ChainRulesCore.NoTangent()
            end
        end
        return (
            ChainRulesCore.NoTangent(),
            ΔYs,
            _dv_output(v, Δv),
            ChainRulesCore.NoTangent(),
            ChainRulesCore.NoTangent(),
        )
    end
    return s, _set_psd_multiplier_terms_pullback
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
