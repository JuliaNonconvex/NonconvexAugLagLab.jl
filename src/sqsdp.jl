# Sequential quadratic SDP (SQSDP, Freund–Jarre–Vogelbusch style).
#
# At every iterate the constraints are linearized — including the
# semidefinite ones, which become linear matrix inequalities (LMIs) through
# a linear directional-derivative operator frozen at the base point — and
# a quadratic program with LMI constraints is solved for the step:
#
#     min_d  ∇M(x)'d + ½ d'Bd
#     s.t.   c(x) + Jc d = 0,  g(x) + Jg d ≤ 0,
#            P_k(x) + Σ_j d_j ∂P_k/∂x_j ⪰ 0,  ‖d‖ ≤ Δ,
#            l − x ≤ d ≤ u − x
#
# where M is the augmented Lagrangian merit with the multiplier buffers
# y, λ, Y and penalty ρ (so the multipliers enter both the merit and the
# subproblem model), and B is an L-BFGS curvature model of merit-gradient
# differences. The PSD directional derivative is frozen per outer iteration
# as linear maps (finite-difference coefficients, exactly linear in d). The
# subproblem is solved by the barrier meta-algorithm (BarrierAlg + Ipopt);
# like BarrierAlg it requires the sd iterate strictly interior (a trial
# step that leaves the cone is backtracked; the LMI at d = 0 is
# P(x) ≻ 0). Semidefinite support needs NonconvexSemidefinite loaded.
#
# Dual updates: the hard linearized constraints pin an active-constraint
# iterate exactly to the boundary, where the projected-AL multiplier map
# is the identity (y ← y + ρc with c = 0). The multipliers are therefore
# recovered from the stationarity least-squares at the accepted iterate
# (`_sqsdp_dual_recovery!`: μ free, λ ≥ 0 on active rows, Z ⪰ 0, projected
# gradient with backtracking), and the complete KKT residuals are checked
# with the shared evaluator (`stop_kkt = true` by default).

# --- options and result ------------------------------------------------------

mutable struct SQSDPOptions
    max_iter::Int
    ρ::Real                # AL merit penalty
    Δ0::Real               # initial trust region
    Δmax::Real
    η::Real                # ared/pred acceptance ratio
    ctol::Real
    memory::Int            # L-BFGS memory for the curvature
    sub_solver::Any        # solver of the QP-with-LMI subproblem (required)
    sub_options::Any       # its options
    keep_all::Bool
    stop_kkt::Bool
    kkt_tol::Real
end
function SQSDPOptions(;
    max_iter::Int=50,
    ρ::Real=10.0,
    Δ0::Real=1.0,
    Δmax::Real=10.0,
    η::Real=0.1,
    ctol::Real=1e-6,
    memory::Int=10,
    sub_solver=nothing,
    sub_options=nothing,
    keep_all::Bool=false,
    stop_kkt::Bool=true,
    kkt_tol::Real=1e-6,
)
    max_iter >= 0 || throw(ArgumentError("max_iter must be >= 0"))
    (isfinite(ρ) && ρ > 0) || throw(ArgumentError("ρ must be positive"))
    (isfinite(Δ0) && Δ0 > 0) || throw(ArgumentError("Δ0 must be positive"))
    (isfinite(Δmax) && Δmax >= Δ0) ||
        throw(ArgumentError("Δmax must be positive and at least Δ0"))
    (0 < η < 1) || throw(ArgumentError("η must be in (0, 1)"))
    (isfinite(ctol) && ctol > 0) || throw(ArgumentError("ctol must be positive"))
    memory >= 1 || throw(ArgumentError("memory must be >= 1"))
    kkt_tol > 0 || throw(ArgumentError("kkt_tol must be positive"))
    return SQSDPOptions(
        max_iter,
        ρ,
        Δ0,
        Δmax,
        η,
        ctol,
        memory,
        sub_solver,
        sub_options,
        keep_all,
        stop_kkt,
        kkt_tol,
    )
end

"""
    SQSDPResult

The result of an [`SQSDPAlg`](@ref) optimization: `minimizer`, `minimum`, the
(`nothing`) sub-solver `results`, `trajectory` (when `keep_all = true`) and
`status` — the termination reason (`:kkt_converged` by default,
`:feasibility_completed` with `stop_kkt = false`, `:iteration_limit`,
`:numerical_error`) and `convstate` (a `ConvergenceState` snapshot).
"""
struct SQSDPResult{TM1,TM2,R,TR,C} <: AbstractResult
    minimizer::TM1
    minimum::TM2
    results::R
    trajectory::TR
    status::Symbol
    convstate::C
end
function SQSDPResult(minimizer, minimum, results, trajectory)
    return SQSDPResult(minimizer, minimum, results, trajectory, :unknown, nothing)
end
function SQSDPResult(minimizer, minimum, results, trajectory, status)
    return SQSDPResult(minimizer, minimum, results, trajectory, status, nothing)
end

struct SQSDPAlg <: AbstractOptimizer end

function NonconvexCore.solver_capabilities(::SQSDPAlg)
    return ConstraintCapabilities(;
        linear_eq=true,
        nonlinear_eq=true,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=true,
        nonlinear_sd=true,
        box=true,
        continuous=true,
        binary=false,
        infinite_bounds=true,
    )
end

mutable struct SQSDPWorkspace{M<:VecModel,X<:AbstractVector,O<:SQSDPOptions} <: Workspace
    model::M
    x0::X
    options::O
    state::Any
end

function Workspace(
    model::VecModel,
    optimizer::SQSDPAlg,
    x0::AbstractVector,
    args...;
    options::SQSDPOptions=SQSDPOptions(),
    kwargs...,
)
    return SQSDPWorkspace(model, copy(x0), options, nothing)
end

# --- merit and helpers --------------------------------------------------------

# box violation helper used by the violation norm and the merit
function _sqsdp_box_penalty(x, l, u, ρ)
    v = 0.0
    for i in eachindex(x)
        if x[i] > u[i]
            v += (ρ / 2) * abs2(x[i] - u[i])
        elseif x[i] < l[i]
            v += (ρ / 2) * abs2(l[i] - x[i])
        end
    end
    return v
end

# Strict interiority of every nonlinear semidefinite block (required by the
# barrier sub-solvers at the base point of the next linearization).
function _sqsdp_strictly_feasible(model, x)
    for i in eachindex(model.sd_constraints.fs)
        for B in _sd_blocks_hook(model.sd_constraints.fs[i], x)
            isposdef(Symmetric(B)) || return false
        end
    end
    return true
end

function _sqsdp_violation(model, x)
    v = 0.0
    for c in model.eq_constraints.fs
        v = max(v, norm(_vecval(c(x)), Inf))
    end
    for c in model.ineq_constraints.fs
        v = max(v, maximum(max.(_vecval(c(x)), 0.0)))
    end
    for i in eachindex(model.sd_constraints.fs)
        v = max(v, maximum(_sd_violation(model, i, x)))
    end
    for i in eachindex(x)
        v = max(v, max(model.box_min[i] - x[i], 0.0), max(x[i] - model.box_max[i], 0.0))
    end
    return v
end

# ------------------------------------------------------------------
# Dual recovery for the SQP multipliers
# ------------------------------------------------------------------
# The hard linearized constraints of the subproblem pin an active-constraint
# iterate exactly to the boundary, where the projected-AL multiplier map
# (y ← y + ρc, λ ← max(0, λ + ρg), Y ← Π(Y − ρP)) is the identity and the
# duals cannot move away from their initial value. The SQP multiplier
# estimate instead comes from stationarity: minimize the
# Lagrangian-gradient residual
#   ‖∇f(x) + Σ J_eqᵀ μ + Σ J_ineq,activeᵀ λ − Σ_b ∇⟨Z_b, B_b(x)⟩‖²
# over μ free, λ ≥ 0 (active rows only), Z_b ⪰ 0 by projected gradient with
# backtracking, and replace the stored multipliers in place (the AL merit
# and the KKT residual hook then use them consistently).
function _sqsdp_dual_recovery!(
    model, eq_fs, ineq_fs, sd_fs, sd_rel, x, y, λ, Y; iters::Int=80, act_tol::Float64=1e-5
)
    n = length(x)
    _, gf = NonconvexCore.value_gradient(model.objective, x)
    gf === nothing && return false
    gf = copy(gf)
    # equality rows (always active)
    J_e = zeros(0, n)
    μ = Float64[]
    for (k, c) in enumerate(eq_fs)
        _, J = NonconvexCore.value_jacobian(c, x)
        J_e = vcat(J_e, Matrix(J))
        append!(μ, y[k])
    end
    # active inequality rows (at the boundary within act_tol)
    J_i = zeros(0, n)
    λact = Float64[]
    act_map = Tuple{Int,Int}[]
    for (k, c) in enumerate(ineq_fs)
        gv = _vecval(c(x))
        _, J = NonconvexCore.value_jacobian(c, x)
        Jm = Matrix(J)
        for r in eachindex(gv)
            if gv[r] >= -act_tol
                J_i = vcat(J_i, Jm[r:r, :])
                push!(λact, max(λ[k][r], 0.0))
                push!(act_map, (k, r))
            end
        end
    end
    # semidefinite blocks and their owners (constraint index, block index)
    owners = Tuple{Int,Int}[]
    Z = Matrix{Float64}[]
    kb = 1
    for i in sd_rel
        bs = _sd_blocks_hook(sd_fs[i], x)
        for (bi, B) in enumerate(bs)
            push!(owners, (i, bi))
            push!(Z, Y === nothing ? zeros(size(B)...) : Matrix(Y[kb]))
            kb += 1
        end
    end
    nb = length(Z)
    (size(J_e, 1) == 0 && size(J_i, 1) == 0 && nb == 0) && return false
    # Evaluate one semidefinite block at a perturbed point inside a domain
    # guard: a trial direction can leave a block's domain (e.g. a sqrt or
    # inverse inside a nonlinear LMI). Returns nothing on failure/non-finite.
    function _block_at(i, bi, z)
        v = try
            _sd_blocks_hook(sd_fs[i], z)[bi]
        catch
            return nothing
        end
        v === nothing && return nothing
        M = try
            Matrix(v)
        catch
            return nothing
        end
        all(isfinite, M) || return nothing
        return M
    end
    # For small blocks precompute the gradients of the symmetric matrix-entry
    # basis functions once at x: grad_Z is then a linear combination of these
    # vectors, so backtracking line-search trials do not re-run reverse AD.
    function _block_basis_grads(i, bi)
        B0 = _block_at(i, bi, x)
        B0 === nothing && return nothing
        d = size(B0, 1)
        d == size(B0, 2) || return nothing
        nbasis = d * (d + 1) ÷ 2
        nbasis <= 36 || return nothing
        grads = Vector{Vector{Float64}}(undef, nbasis)
        k = 0
        for ii in 1:d
            k += 1
            gd = try
                NonconvexCore.value_gradient(
                    z -> begin
                        M = Matrix(_sd_blocks_hook(sd_fs[i], z)[bi])
                        M[ii, ii]
                    end, x
                )[2]
            catch
                nothing
            end
            (gd !== nothing && all(isfinite, gd)) || return nothing
            grads[k] = gd
            for jj in (ii + 1):d
                k += 1
                go = try
                    NonconvexCore.value_gradient(
                        z -> begin
                            M = Matrix(_sd_blocks_hook(sd_fs[i], z)[bi])
                            M[ii, jj] + M[jj, ii]
                        end, x
                    )[2]
                catch
                    nothing
                end
                (go !== nothing && all(isfinite, go)) || return nothing
                grads[k] = go
            end
        end
        return grads
    end
    basis_grads = Vector{Any}(undef, nb)
    fill!(basis_grads, nothing)
    basis_tried = falses(nb)
    function _block_dot_val(Zb, i, bi, z)
        M = _block_at(i, bi, z)
        M === nothing && return nothing
        return dot(Zb, M)
    end
    function _block_grad_fallback(Zb, i, bi)
        ad = try
            NonconvexCore.value_gradient(z -> begin
                M = _block_at(i, bi, z)
                M === nothing ? NaN : dot(Zb, M)
            end, x)[2]
        catch
            nothing
        end
        if ad !== nothing && all(isfinite, ad)
            return ad
        end
        f0 = _block_dot_val(Zb, i, bi, x)
        (f0 === nothing || !isfinite(f0)) && return zeros(n)
        h = 1e-6 * (1 + norm(x, Inf))
        g = zeros(n)
        zp = copy(x)
        zm = copy(x)
        for j in 1:n
            zp .= x
            zm .= x
            zp[j] += h
            zm[j] -= h
            fp = _block_dot_val(Zb, i, bi, zp)
            fm = _block_dot_val(Zb, i, bi, zm)
            if fp !== nothing && fm !== nothing && isfinite(fp) && isfinite(fm)
                g[j] = (fp - fm) / (2h)
            end
        end
        return g
    end
    function _sd_grad(Zlist)
        g = zeros(n)
        for b in 1:nb
            Zb = Zlist[b]
            any(!iszero, Zb) || continue
            if basis_grads[b] === nothing && !basis_tried[b]
                i, bi = owners[b]
                basis_tried[b] = true
                basis_grads[b] = _block_basis_grads(i, bi)
            end
            bg = basis_grads[b]
            if bg !== nothing
                d = size(Zb, 1)
                k = 1
                @inbounds for ii in 1:d
                    c = Zb[ii, ii]
                    if c != 0.0
                        gk = bg[k]
                        for p in 1:n
                            g[p] += c * gk[p]
                        end
                    end
                    k += 1
                    for jj in (ii + 1):d
                        c = 0.5 * (Zb[ii, jj] + Zb[jj, ii])
                        if c != 0.0
                            gk = bg[k]
                            for p in 1:n
                                g[p] += c * gk[p]
                            end
                        end
                        k += 1
                    end
                end
            else
                i, bi = owners[b]
                g .+= _block_grad_fallback(Zb, i, bi)
            end
        end
        return g
    end
    function _residual(μv, λv, Zlist)
        r = copy(gf)
        size(J_e, 1) > 0 && (r .+= transpose(J_e) * μv)
        size(J_i, 1) > 0 && (r .+= transpose(J_i) * λv)
        nb > 0 && (r .-= _sd_grad(Zlist))
        return r
    end
    # box-projected residual: gradient components pointing out of an active
    # box bound are in the box multiplier's normal cone (not a dual error)
    function _box_proj(r)
        rp = copy(r)
        for i in eachindex(rp)
            tol_i = 1e-10 * max(1.0, abs(x[i]))
            if x[i] <= model.box_min[i] + tol_i && rp[i] > 0
                rp[i] = 0.0
            elseif x[i] >= model.box_max[i] - tol_i && rp[i] < 0
                rp[i] = 0.0
            end
        end
        return rp
    end
    function _dp_along(r)
        h = 1e-6 * (1 + norm(x, Inf)) / max(norm(r), 1e-12)
        xp = x .+ h .* r
        xm = x .- h .* r
        out = Vector{Matrix{Float64}}(undef, nb)
        for b in 1:nb
            i, bi = owners[b]
            bp = _block_at(i, bi, xp)
            bm = _block_at(i, bi, xm)
            S = if bp !== nothing && bm !== nothing
                (bp .- bm) ./ (2h)
            else
                # one-sided fallback with a reduced step, then zero
                M0 = _block_at(i, bi, x)
                h1 = h / 10
                M1 = _block_at(i, bi, x .+ h1 .* r)
                if M0 !== nothing && M1 !== nothing
                    (M1 .- M0) ./ h1
                else
                    M2 = _block_at(i, bi, x .- h1 .* r)
                    if M0 !== nothing && M2 !== nothing
                        (M0 .- M2) ./ h1
                    else
                        zeros(size(Z[b]))
                    end
                end
            end
            out[b] = (S .+ S') ./ 2
        end
        return out
    end
    # dot products over the full parameter state (μ, λ, Z) without
    # concatenating the state vectors
    function _state_dot(aμ, aλ, aZ, bμ, bλ, bZ)
        acc = 0.0
        acc += dot(aμ, bμ)
        acc += dot(aλ, bλ)
        for b in eachindex(aZ)
            acc += dot(aZ[b], bZ[b])
        end
        return acc
    end
    r = _residual(μ, λact, Z)
    rp = _box_proj(r)
    F = 0.5 * dot(rp, rp)
    prev_μ = Float64[]
    prev_λ = Float64[]
    prev_Z = Matrix{Float64}[]
    prev_gμ = Float64[]
    prev_gλ = Float64[]
    prev_gZ = Matrix{Float64}[]
    have_prev = false
    # Barzilai-Borwein step from the previous projected-gradient iterate
    # (with a safeguarded initial scale); the backtracking line search below
    # guarantees descent regardless of the BB estimate.
    step_bb = 1.0 / max(1.0, sqrt(dot(rp, rp)))
    for _ in 1:iters
        F <= 1e-26 && break
        # gradients use the box-projected residual
        gμ = size(J_e, 1) > 0 ? J_e * rp : Float64[]
        gλ = size(J_i, 1) > 0 ? J_i * rp : Float64[]
        # dF/dZ_b is the negative symmetric directional derivative of the
        # block along the projected residual (computed once per iteration)
        dpr = nb > 0 ? _dp_along(rp) : Matrix{Float64}[]
        gZ = Matrix{Float64}[]
        for b in 1:nb
            push!(gZ, -dpr[b])
        end
        step = step_bb
        if have_prev
            sμ = μ .- prev_μ
            sλ = λact .- prev_λ
            sZ = [Z[b] .- prev_Z[b] for b in 1:nb]
            yμ = gμ .- prev_gμ
            yλ = gλ .- prev_gλ
            yZ = [gZ[b] .- prev_gZ[b] for b in 1:nb]
            ss = _state_dot(sμ, sλ, sZ, sμ, sλ, sZ)
            sy = _state_dot(sμ, sλ, sZ, yμ, yλ, yZ)
            yy = _state_dot(yμ, yλ, yZ, yμ, yλ, yZ)
            if isfinite(sy) && sy > 1e-30 * max(ss, yy, 1e-30)
                step = clamp(ss / sy, 1e-12, 1e12)
            elseif isfinite(yy) && yy > 0
                step = clamp(sy / max(yy, 1e-30), 1e-12, 1e12)
            end
        end
        improved = false
        for _ in 1:50
            μn = μ .- step .* gμ
            λn = max.(λact .- step .* gλ, 0.0)
            Zn = Matrix{Float64}[]
            for b in 1:nb
                S = Z[b] .- step .* gZ[b]
                push!(Zn, Matrix(_sd_project_psd((S .+ S') ./ 2)))
            end
            rn = _residual(μn, λn, Zn)
            rpn = _box_proj(rn)
            Fn = 0.5 * dot(rpn, rpn)
            if isfinite(Fn) && Fn < F
                # stash the accepted BB step for the next iteration
                step_bb = clamp(step, 1e-12, 1e12)
                prev_μ, prev_λ, prev_Z = μ, λact, Z
                prev_gμ, prev_gλ, prev_gZ = gμ, gλ, gZ
                have_prev = true
                μ, λact, Z, r, rp, F = μn, λn, Zn, rn, rpn, Fn
                improved = true
                break
            end
            step *= 0.5
        end
        improved || break
    end
    # write back in place (keeps the merit closure's references valid)
    off = 0
    for k in eachindex(y)
        mk = length(y[k])
        y[k] .= μ[(off + 1):(off + mk)]
        off += mk
    end
    for k in eachindex(λ)
        λ[k] .= 0.0
    end
    for (j, (k, rr)) in enumerate(act_map)
        λ[k][rr] = λact[j]
    end
    if Y !== nothing
        for b in 1:nb
            Y[b] = Z[b]
        end
    end
    return true
end

# --- driver ------------------------------------------------------------------

function optimize!(workspace::SQSDPWorkspace)
    @unpack model, options = workspace
    x = copy(workspace.x0)
    @unpack max_iter, ρ, Δ0, Δmax, η, ctol, memory, keep_all = options
    stop_kkt = options.stop_kkt
    kkt_tol = options.kkt_tol
    sub_solver = options.sub_solver
    sub_solver === nothing && throw(
        ArgumentError(
            "SQSDP requires a sub-solver for the QP-with-LMI subproblem, e.g. " *
            "SQSDPOptions(sub_solver = BarrierAlg(IpoptAlg()), sub_options = " *
            "BarrierOptions(sub_options = IpoptOptions())) (load " *
            "NonconvexSemidefinite and NonconvexIpopt).",
        ),
    )
    obj = model.objective
    obj === nothing && throw(ArgumentError("The model has no objective."))
    n = length(x)
    # keep the start inside the original box
    for i in eachindex(x)
        x[i] = clamp(x[i], model.box_min[i], model.box_max[i])
    end
    eq_fs = model.eq_constraints.fs
    ineq_fs = model.ineq_constraints.fs
    sd_fs = model.sd_constraints.fs
    neq = length(eq_fs)
    nineq = length(ineq_fs)
    nsd = length(sd_fs)
    sd_rel = collect(1:nsd)
    y = [zeros(length(_vecval(c(x)))) for c in eq_fs]
    λ = [zeros(length(_vecval(c(x)))) for c in ineq_fs]
    Y = _sd_init(model, sd_rel, ρ)
    approx = LBFGSApprox(memory; H0=IdentityPreconditioner())
    init!(approx, n, x)
    Δ = Float64(Δ0)
    trajectory = Tuple{typeof(x),Real,Real}[]
    status = :iteration_limit
    # shared residual-evaluator arguments (everything relaxed, unit scales)
    no_eq = VectorOfFunctions(NonconvexCore.EqConstraint[])
    no_ineq = VectorOfFunctions(NonconvexCore.IneqConstraint[])
    scales1 = ones(neq + nineq)
    w1_eq = ones(neq)
    w1_ineq = ones(nineq)
    eq_rel = collect(1:neq)
    ineq_rel = collect(1:nineq)
    # the projected semidefinite AL terms with the current multipliers Y
    sd_terms = nsd > 0 ? _sd_terms(model, sd_rel, ρ, x, Y, :quadratic) : (z -> 0.0)
    # Augmented Lagrangian merit: f + Σ_eq (yᵀc + ρ/2‖c‖²)
    # + Σ_ineq ψ_PHR(g; λ, ρ) + Σ_sd φ_sd(P; Y, ρ) + box penalty
    function _merit(z)
        v = obj(z)
        for k in 1:neq
            cv = _vecval(eq_fs[k](z))
            v += dot(y[k], cv) + (ρ / 2) * dot(cv, cv)
        end
        for k in 1:nineq
            gv = _vecval(ineq_fs[k](z))
            v += _phr_value(gv, λ[k], ρ)
        end
        v += sd_terms(z)
        v += _sqsdp_box_penalty(z, model.box_min, model.box_max, ρ)
        return v
    end
    # KKT residuals at x with the stored (recovered) multipliers lifted to
    # the effective-multiplier convention of the shared evaluator: the base
    # multipliers satisfy base + ρc̃ = y, max(0, base + ρg̃) = λ and
    # Π(base − ρP) = Y, so the effective estimates equal the recovered ones.
    function _sqsdp_kkt_at(xp, yv, λv, Yv, ρv)
        y_base = [yv[k] .- ρv .* _vecval(eq_fs[k](xp)) for k in eachindex(eq_fs)]
        λ_base = Vector{Vector{Float64}}(undef, length(ineq_fs))
        for k in eachindex(ineq_fs)
            gv = _vecval(ineq_fs[k](xp))
            lb = similar(λv[k])
            for r in eachindex(gv)
                if λv[k][r] > 0
                    lb[r] = λv[k][r] - ρv * gv[r]
                else
                    lb[r] = min(0.0, -ρv * gv[r])
                end
            end
            λ_base[k] = lb
        end
        Y_base = if Yv === nothing
            nothing
        else
            kb = 1
            out = Matrix{Float64}[]
            for i in sd_rel
                for B in _sd_blocks_hook(sd_fs[i], xp)
                    push!(out, Matrix(Yv[kb]) .+ ρv .* Matrix(B))
                    kb += 1
                end
            end
            out
        end
        res = _kkt_residuals(
            model,
            eq_rel,
            ineq_rel,
            sd_rel,
            no_eq,
            no_ineq,
            Int[],
            eq_fs,
            ineq_fs,
            xp,
            y_base,
            λ_base,
            Y_base,
            scales1,
            1.0,
            w1_eq,
            w1_ineq,
            ρv,
            1.0;
            kept_penalty=false,
        )
        # the shared evaluator's projection residual compares its base
        # multipliers with Π(base − ρP); with the lifted base that is not the
        # recovered dual's fixed-point residual, so recompute it from the
        # recovered multipliers
        proj_res = if Yv === nothing
            0.0
        else
            kk = 1
            pr = 0.0
            for i in sd_rel
                for B in _sd_blocks_hook(sd_fs[i], xp)
                    Yr = Matrix(Yv[kk])
                    Zt = Matrix(_sd_project_psd(Yr .- ρv .* Matrix(B)))
                    pr = max(pr, norm(Yr .- Zt) / max(norm(Yr), 1.0))
                    kk += 1
                end
            end
            pr
        end
        return merge(res, (; sd_proj_resid=proj_res))
    end
    for iter in 1:max_iter
        # merit gradient at x (AD through the PHR/sd kernels)
        gL = NonconvexCore.value_gradient(_merit, x)[2]
        gL === nothing && (status=:numerical_error; break)
        gL = copy(gL)
        # Matrix-free curvature action for the QP objective: the sub-solver
        # gets the value and gradient through CustomGradFunction, so no dense
        # n×n Hessian matrix is materialized per outer iteration. Cache the
        # last action because the value and gradient hooks receive the same
        # iterate consecutively.
        _bcache_d = fill(NaN, n)
        _bcache_out = zeros(n)
        _bapply = d -> begin
            if !(d == _bcache_d)
                copyto!(_bcache_d, d)
                _hessmatvec!(_bcache_out, approx, d)
            end
            return _bcache_out
        end
        # freeze the linearizations at x
        eq_lin = Tuple{Vector{Float64},Any}[]
        for c in eq_fs
            _, J = NonconvexCore.value_jacobian(c, x)
            push!(eq_lin, (_vecval(c(x)), J))
        end
        ineq_lin = Tuple{Vector{Float64},Any}[]
        for c in ineq_fs
            _, J = NonconvexCore.value_jacobian(c, x)
            push!(ineq_lin, (_vecval(c(x)), J))
        end
        # linearized LMIs: per constraint block an affine map
        # d -> vec(B0) + Dmat * d, where Dmat holds the frozen directional
        # derivative columns (central finite differences at x; exactly
        # linear in d)
        sd_lin = Tuple{Vector{Float64},Matrix{Float64},Tuple{Int,Int}}[]
        h = 1e-6 * (1 + norm(x, Inf))
        for c in sd_fs
            bs0 = _sd_blocks_hook(c, x)
            nb = length(bs0)
            dBs = [[zeros(size(bs0[b])) for _ in 1:n] for b in 1:nb]
            for j in 1:n
                xp = copy(x)
                xp[j] += h
                xm = copy(x)
                xm[j] -= h
                bsp = _sd_blocks_hook(c, xp)
                bsm = _sd_blocks_hook(c, xm)
                for b in 1:nb
                    dBs[b][j] .= (bsp[b] .- bsm[b]) ./ (2h)
                end
            end
            for b in 1:nb
                B0 = Matrix{Float64}(bs0[b])
                sz = size(B0)
                Dmat = Matrix{Float64}(undef, length(B0), n)
                for j in 1:n
                    Dmat[:, j] .= vec(dBs[b][j])
                end
                push!(sd_lin, (vec(B0), Dmat, sz))
            end
        end
        # QP-with-LMI subproblem: merit model, linearized constraints and
        # the trust region intersected with the original box
        sub_obj = NonconvexCore.CustomGradFunction(
            d -> dot(gL, d) + dot(d, _bapply(d)) / 2, d -> gL .+ _bapply(d)
        )
        sub = Model(sub_obj)
        dlb = max.(model.box_min .- x, fill(-Δ, n))
        dub = min.(model.box_max .- x, fill(Δ, n))
        addvar!(sub, dlb, dub; init=zeros(n))
        for (c0, J) in eq_lin
            add_eq_constraint!(sub, d -> c0 + J * d)
        end
        for (c0, J) in ineq_lin
            add_ineq_constraint!(sub, d -> c0 + J * d)
        end
        for (v0, Dmat, sz) in sd_lin
            add_sd_constraint!(sub, d -> reshape(v0 + Dmat * d, sz))
        end
        subvm, subx0, _ = NonconvexCore.tovecmodel(sub, zeros(n))
        checksubproblem!(
            subvm,
            sub_solver;
            context="the SQSDP subproblem",
            hint="choose a sub-solver that supports the linearized constraints (e.g. BarrierAlg).",
        )
        rsub = if options.sub_options === nothing
            optimize(subvm, sub_solver, subx0)
        else
            optimize(subvm, sub_solver, subx0; options=options.sub_options)
        end
        d0 = copy(rsub.minimizer)
        all(isfinite, d0) || (status=:numerical_error; break)
        # Keep the trial strictly interior to the nonlinear semidefinite
        # blocks: the linearized LMI guarantees feasibility of the LINEARIZED
        # matrix only, so a full step can cross the cone boundary and make
        # the next base point unusable for the barrier sub-solver.
        αstep = 1.0
        accepted = false
        xnew = x .+ d0
        d = d0
        m0 = Inf
        m0_ready = false
        # Backtrack along the trial direction for both strict PSD interiority
        # and the AL merit ratio (a projected/Armijo line search instead of
        # rejecting every step whose full-step ratio is too small).
        for tries in 1:31
            xnew = x .+ αstep .* d0
            interior = nsd == 0 || _sqsdp_strictly_feasible(model, xnew)
            if interior
                if !m0_ready
                    m0 = _merit(x)
                    m0_ready = true
                end
                dt = αstep .* d0
                mnew = _merit(xnew)
                ared = m0 - mnew
                pred = -(dot(gL, dt) + 0.5 * dot(dt, _bapply(dt)))
                if isfinite(ared) && isfinite(pred) && pred > 0 && ared / pred > η
                    d = dt
                    accepted = true
                    break
                end
            end
            tries == 31 && break
            αstep *= 0.5
        end
        if accepted
            # secant pair from merit-gradient differences at the FIXED
            # multiplier state (the merit the step model was built from)
            gnew = NonconvexCore.value_gradient(_merit, xnew)[2]
            if gnew !== nothing
                s = xnew .- x
                gg = copy(gnew) .- gL
                if dot(s, gg) > 0
                    update!(approx, s, gg)
                end
            end
            # SQP multiplier recovery from the stationarity least-squares at
            # the accepted point (the projected-AL map cannot move at
            # exactly satisfied linearized constraints)
            _sqsdp_dual_recovery!(model, eq_fs, ineq_fs, sd_fs, sd_rel, xnew, y, λ, Y)
            x = xnew
            Δ = min(Δmax, 2Δ)
        else
            Δ = max(Δ / 2, 1e-8)
        end
        v = _sqsdp_violation(model, x)
        keep_all && push!(trajectory, (copy(x), obj(x), v))
        if accepted
            # complete KKT check at the accepted iterate with the recovered
            # multipliers
            kkt = _sqsdp_kkt_at(x, y, λ, Y, ρ)
            if kkt.feas_scaled <= ctol && kkt.box_viol <= ctol
                if !stop_kkt
                    status = :feasibility_completed
                    break
                elseif kkt.stat_scaled <= kkt_tol &&
                    kkt.comp_scaled <= kkt_tol &&
                    kkt.sd_comp <= kkt_tol &&
                    kkt.sd_proj_resid <= kkt_tol
                    status = :kkt_converged
                    break
                end
            end
        end
    end
    # final residual snapshot at the reported point
    final_kkt = _sqsdp_kkt_at(x, y, λ, Y, ρ)
    fmin = obj(x)
    if !isfinite(fmin) ||
        !isfinite(final_kkt.feas_scaled) ||
        !isfinite(final_kkt.stat_scaled)
        status = :numerical_error
    end
    result_conv = _result_convstate(status, final_kkt, ctol)
    workspace.state = (
        x=copy(x), y, λ, Y, status=status, residuals=final_kkt, convstate=result_conv, Δ=Δ
    )
    return SQSDPResult(
        copy(x), fmin, nothing, keep_all ? trajectory : nothing, status, result_conv
    )
end
