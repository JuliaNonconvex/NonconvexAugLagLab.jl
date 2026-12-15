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
# Known limitation (dual updates): the projected-AL multiplier map
# y ← y + ρc, λ ← max(0, λ + ρg), Y ← Π(Y − ρP) gains dual information
# from constraint violation at the subproblem solution. Because the
# subproblem here enforces the linearized constraints as hard constraints,
# iterates at an active constraint sit exactly on the boundary (c = 0,
# P = 0) where the map is the identity and the multipliers cannot move away
# from their initial value. The primal iterate still solves the merit
# problem, but KKT certification of such degenerate active-constraint cases
# needs subproblem multipliers (standard SQP dual recovery), which is
# deferred to the SQSDP rebuild. Accordingly `stop_kkt` is opt-in and the
# default termination is feasibility completion (`:feasibility_completed`),
# with the full KKT residual snapshot always stored in `workspace.state`.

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
    stop_kkt::Bool=false,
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
`status` — the termination reason (`:kkt_converged`,
`:feasibility_completed`, `:iteration_limit`, `:numerical_error`).
"""
struct SQSDPResult{TM1,TM2,R,TR} <: AbstractResult
    minimizer::TM1
    minimum::TM2
    results::R
    trajectory::TR
    status::Symbol
end
function SQSDPResult(minimizer, minimum, results, trajectory)
    return SQSDPResult(minimizer, minimum, results, trajectory, :unknown)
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
    y_pre = [copy(v) for v in y]
    λ_pre = [copy(v) for v in λ]
    Y_pre = Y === nothing ? nothing : [copy(m) for m in Y]
    last_kkt = nothing
    last_kkt_x = nothing
    for iter in 1:max_iter
        # snapshot the multiplier state that defines this iteration's merit
        # and subproblem model (KKT residuals are evaluated against this
        # pre-update state so the projected multiplier increment is not
        # double counted)
        y_pre = [copy(v) for v in y]
        λ_pre = [copy(v) for v in λ]
        Y_pre = Y === nothing ? nothing : [copy(m) for m in Y]
        # merit gradient at x (AD through the PHR/sd kernels)
        gL = NonconvexCore.value_gradient(_merit, x)[2]
        gL === nothing && (status=:numerical_error; break)
        gL = copy(gL)
        # materialize the L-BFGS curvature model once per outer iteration
        # (the sub-solver evaluates the QP objective through AD)
        Bmat = zeros(n, n)
        for j in 1:n
            ej = zeros(n)
            ej[j] = 1.0
            Bmat[:, j] .= _hessmatvec(approx, ej)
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
        sub = Model(d -> dot(gL, d) + dot(d, Bmat * d) / 2)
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
        xnew = x .+ d0
        interior = nsd == 0 || _sqsdp_strictly_feasible(model, xnew)
        tries = 0
        while !interior && tries < 30
            αstep *= 0.5
            xnew = x .+ αstep .* d0
            interior = nsd == 0 || _sqsdp_strictly_feasible(model, xnew)
            tries += 1
        end
        d = αstep .* d0
        accepted = false
        if interior
            # trust-region ratio on the AL merit
            m0 = _merit(x)
            mnew = _merit(xnew)
            ared = m0 - mnew
            pred = -(dot(gL, d) + 0.5 * dot(d, Bmat * d))
            accepted = isfinite(ared) && pred > 0 && ared / pred > η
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
            # AL-style multiplier updates at the accepted point
            for k in 1:neq
                y[k] .= y[k] .+ ρ .* _vecval(eq_fs[k](xnew))
            end
            for k in 1:nineq
                λ[k] .= max.(λ[k] .+ ρ .* _vecval(ineq_fs[k](xnew)), 0.0)
            end
            _sd_multiplier_update!(model, sd_rel, ρ, xnew, Y, :quadratic)
            x = xnew
            Δ = min(Δmax, 2Δ)
        else
            Δ = max(Δ / 2, 1e-8)
        end
        v = _sqsdp_violation(model, x)
        push!(trajectory, (copy(x), obj(x), v))
        if accepted
            # complete KKT check at the accepted iterate: the effective
            # multipliers y_pre + ρc̃(x), max(0, λ_pre + ρg̃(x)),
            # Π(Y_pre − ρP(x)) are the freshly updated multiplier estimates
            kkt = _kkt_residuals(
                model,
                eq_rel,
                ineq_rel,
                sd_rel,
                no_eq,
                no_ineq,
                Int[],
                eq_fs,
                ineq_fs,
                x,
                y_pre,
                λ_pre,
                Y_pre,
                scales1,
                1.0,
                w1_eq,
                w1_ineq,
                ρ,
                1.0;
                kept_penalty=false,
            )
            last_kkt = kkt
            last_kkt_x = copy(x)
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
    final_kkt = if last_kkt !== nothing && last_kkt_x == x
        last_kkt
    else
        _kkt_residuals(
            model,
            eq_rel,
            ineq_rel,
            sd_rel,
            no_eq,
            no_ineq,
            Int[],
            eq_fs,
            ineq_fs,
            x,
            y_pre,
            λ_pre,
            Y_pre,
            scales1,
            1.0,
            w1_eq,
            w1_ineq,
            ρ,
            1.0;
            kept_penalty=false,
        )
    end
    fmin = obj(x)
    if !isfinite(fmin) ||
        !isfinite(final_kkt.feas_scaled) ||
        !isfinite(final_kkt.stat_scaled)
        status = :numerical_error
    end
    workspace.state = (x=copy(x), y, λ, Y, status=status, residuals=final_kkt, Δ=Δ)
    return SQSDPResult(copy(x), fmin, nothing, keep_all ? trajectory : nothing, status)
end
