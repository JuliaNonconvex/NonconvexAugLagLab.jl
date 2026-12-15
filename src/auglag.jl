# State-of-the-art augmented Lagrangian meta-algorithm.
#
# `AugLagAlg` handles equality, inequality, box and (via the NonconvexSemidefinite
# extension) semidefinite constraints. Constraints selected for relaxation
# (`RelaxConstraintSelection`) are encoded in the augmented Lagrangian
# objective; the rest stay hard for the sub-solver. The outer loop implements
# the practical augmented Lagrangian of Birgin & Martínez: feasibility-driven
# adaptive penalty, tolerance sequences η/ω, multiplier safeguards, two-way
# penalty updates (Curtis et al.) and infeasibility detection. A clean-room
# penalty-barrier-multiplier (PBM) mode follows Ben-Tal & Zibulevsky.
#
# The hardening stack (defaults on, benchmark-gated):
# - Jacobian-free constraint scaling (Curtis-Jiang-Robinson): each relaxed
#   constraint is normalized by its gradient magnitude at x0 and the
#   objective by its initial magnitude, so one penalty balances all groups.
# - Matrix-free CGLS least-squares multiplier initialization (Jv/Jᵀv only).
# - Safeguarded multipliers (clamped) and selective penalty weights that
#   escalate only the most-violated constraint groups.
# - Objective/violation filter globalization of the outer loop with
#   transactional acceptance (rejected trials are discarded).
# - Anderson acceleration (depth 2) on the multiplier fixed-point map.
# - One warm-started L-BFGS history (memory 50) across the outer loop with
#   a penalty-scaled base operator H0 = 1/(1+ρ).
# - Levenberg damping and a stall retry for the subproblems.
# Opt-in: TRON projected-CG subproblem solves (`globalization = :tron`), the
# elastic ALM (`elastic = true`), and warm continuation across solves on
# one workspace (`warm_continue = true`). See docs/theory for the details.

"""
    RelaxConstraintSelection(; eq = true, ineq = true, sd = true, sets = true,
                              labels = nothing)

Selects which constraints are relaxed into the augmented Lagrangian. Each
kind entry is `true` (relax all of that kind), `false` (keep all hard) or a
vector of constraint indices (relax those only). In addition, `labels`
(a `Symbol` or a collection of `Symbol`s) relaxes every constraint whose
`flags` (set with `add_ineq_constraint!(m, f, s; flags = [:relax])` and
friends) contain one of the given labels — independently of the kind
selection. Box constraints are always handled by the sub-solver.

`sets` selects the function-in-set constraints (`NonconvexCore.FunctionInSet`).
Relaxing one splits its components into the equivalent classical
constraints (equality components as equalities, order/simplex/chance
components as inequalities, `PSDCone` components as semidefinite
constraints handled by the projected augmented Lagrangian — which requires
NonconvexSemidefinite to be loaded); the split components are then always
relaxed.

```julia
# relax every constraint carrying the :relax flag, keep the rest hard
RelaxConstraintSelection(eq = false, ineq = false, sd = false, sets = false, labels = [:relax])

# all equalities, plus anything flagged :relax
RelaxConstraintSelection(labels = :relax)
```
"""
struct RelaxConstraintSelection
    eq::Union{Bool,AbstractVector{Int}}
    ineq::Union{Bool,AbstractVector{Int}}
    sd::Union{Bool,AbstractVector{Int}}
    sets::Union{Bool,AbstractVector{Int}}
    labels::Union{Nothing,Set{Symbol}}
end
function RelaxConstraintSelection(; eq=true, ineq=true, sd=true, sets=true, labels=nothing)
    lbls = if labels === nothing
        nothing
    elseif labels isa Union{AbstractVector,Tuple,Base.AbstractSet}
        Set(Symbol.(labels))
    else
        # a single label (Symbol or String): Symbol.(x) would broadcast
        # (and a bare Set(x) cannot iterate a scalar), so wrap it first
        Set([Symbol(labels)])
    end
    return RelaxConstraintSelection(eq, ineq, sd, sets, lbls)
end

function _relaxed_indices(sel::Bool, n::Int)
    return sel ? collect(1:n) : Int[]
end
function _relaxed_indices(sel::AbstractVector{Int}, n::Int)
    all(i -> 1 <= i <= n, sel) || throw(
        ArgumentError(
            "Relaxation selection indices must lie in 1:$n; got $(collect(sel))."
        ),
    )
    allunique(sel) || throw(ArgumentError("Relaxation selection indices must be unique."))
    return sel
end
function _relaxed_indices(sel, n::Int)
    return throw(
        ArgumentError(
            "Relaxation selection entries must be `true`, `false` or a vector of " *
            "constraint indices; got $(typeof(sel)).",
        ),
    )
end

# The flags (labels) of a constraint, or the empty set for constraint types
# that do not carry flags (e.g. JuMP-converted DictModel constraints).
function _flags(c)
    return hasfield(typeof(c), :flags) ? c.flags : Set{Symbol}()
end

"""
    SecondOrderSelection(; eq = true, ineq = true, labels = nothing)

Selects which relaxed constraint groups contribute their exact
multiplier-weighted curvature `μᵀ∇²c` to the hybrid Hessian model
(`curvature = :hybrid`). Each kind entry is `true` (all groups of that
kind), `false` (none) or a vector of group indices (those only);
`labels` selects every constraint whose `flags` contain one of the given
labels. Untagged groups keep only the Gauss-Newton penalty term and
their multiplier curvature is absorbed by the quasi-Newton remainder.
Only JuMP-converted blocks support the exact term (MathOptInterface
Lagrangian-Hessian triplets).
"""
struct SecondOrderSelection
    eq::Union{Bool,AbstractVector{Int}}
    ineq::Union{Bool,AbstractVector{Int}}
    labels::Union{Nothing,Set{Symbol}}
end
function SecondOrderSelection(; eq=true, ineq=true, labels=nothing)
    lbls = if labels === nothing
        nothing
    elseif labels isa Union{AbstractVector,Tuple,Base.AbstractSet}
        Set(Symbol.(labels))
    else
        Set([Symbol(labels)])
    end
    return SecondOrderSelection(eq, ineq, lbls)
end

function _so_selected(sel::Bool, k, n)
    return sel
end
function _so_selected(sel::AbstractVector{Int}, k, n)
    return k in sel
end
_so_selected(sel, k, n) = false
function _so_labeled(c, labels)
    return labels !== nothing && !isempty(intersect(_flags(c), labels))
end

# Per-group second-order flags of the relaxed constraint groups.
function _second_order_flags(sel, model, eq_rel, ineq_rel)
    so_eq = falses(length(eq_rel))
    so_ineq = falses(length(ineq_rel))
    sel === nothing && return so_eq, so_ineq
    for (k, i) in enumerate(eq_rel)
        so_eq[k] =
            _so_selected(sel.eq, k, length(eq_rel)) ||
            _so_labeled(model.eq_constraints.fs[i], sel.labels)
    end
    for (k, i) in enumerate(ineq_rel)
        so_ineq[k] =
            _so_selected(sel.ineq, k, length(ineq_rel)) ||
            _so_labeled(model.ineq_constraints.fs[i], sel.labels)
    end
    return so_eq, so_ineq
end

# Relaxation indices of a constraint list: the kind-based selection plus
# every constraint carrying one of the selected labels. NB: the count is
# `length(fs.fs)` — `length(::VectorOfFunctions)` is its dimension
# (`Base.length(::AbstractFunction) = getdim`), not the number of constraints.
function _relaxed_indices(sel, fs::VectorOfFunctions, labels::Union{Nothing,Set{Symbol}})
    idx = _relaxed_indices(sel, length(fs.fs))
    labels === nothing && return idx
    # copy before push!/sort!: `sel` may be the user's array (must not be
    # mutated) or an AbstractRange (cannot be pushed to)
    idx = collect(idx)
    for (i, c) in enumerate(fs.fs)
        if !(i in idx) && !isempty(intersect(_flags(c), labels))
            push!(idx, i)
        end
    end
    return sort!(idx)
end

"""
    AugLagAlg(sub_alg = nothing)

Augmented Lagrangian meta-algorithm. `sub_alg` solves the subproblems after the
relaxed constraints are folded into the objective; `nothing` selects the
built-in [`QuasiNewtonAlg`](@ref), which requires every constraint to be
relaxed. Relaxing semidefinite constraints additionally requires
NonconvexSemidefinite to be loaded (its extension provides the cone
projections).
"""
struct AugLagAlg{S<:Union{Nothing,AbstractOptimizer}} <: AbstractOptimizer
    sub_alg::S
end
AugLagAlg() = AugLagAlg(nothing)
AugLagAlg(sub_alg::AbstractOptimizer) = AugLagAlg{typeof(sub_alg)}(sub_alg)

function _optimize_precheck(model::AbstractModel, optimizer::AugLagAlg, args...; kwargs...)
    return nothing
end

function NonconvexCore.solver_capabilities(alg::AugLagAlg)
    if alg.sub_alg === nothing
        # the built-in QuasiNewtonAlg handles box-constrained subproblems
        return ConstraintCapabilities(;
            linear_eq=true,
            nonlinear_eq=true,
            linear_ineq=true,
            nonlinear_ineq=true,
            linear_sd=true,
            nonlinear_sd=true,
            sets_eq=true,
            sets_ineq=true,
            sets_sd=true,
            sets_simplex=true,
            sets_product=true,
            sets_chance=true,
            variable_sets_sd=true,
            variable_sets_simplex=true,
            box=true,
            continuous=true,
            binary=false,
            integer=false,
            infinite_bounds=true,
        )
    end
    sub = solver_capabilities(alg.sub_alg)
    return merge_capabilities(
        sub;
        linear_eq=true,
        nonlinear_eq=true,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=true,
        nonlinear_sd=true,
        sets_eq=true,
        sets_ineq=true,
        sets_sd=true,
        sets_simplex=true,
        sets_product=true,
        sets_chance=true,
        variable_sets_sd=true,
        variable_sets_simplex=true,
    )
end

"""
    AugLagOptions(; kwargs...)

- `sub_options`: options for the sub-solver. For the built-in
  `QuasiNewtonAlg` this is a named tuple of its keyword arguments (default:
  `(; max_iter = 800, tol = 1e-8, globalization = :trustregion)` — trust-region
  Steihaug–Toint steps are substantially more robust than backtracking on
  the nonconvex augmented Lagrangian subproblems); for a custom `sub_alg`
  it is forwarded as its `options`.
- `relaxed`: a [`RelaxConstraintSelection`](@ref) (default: relax everything).
- `penalty`: `:quadratic` (classical ALM), `:pbm` (penalty-barrier-multiplier
  for inequalities, quadratic for equalities), `:mixed` (PBM for
  inequalities, projected quadratic for semidefinite), `:logdet` (logdet
  nonlinear rescaling for semidefinite, quadratic elsewhere) or
  `:mixed_logdet` (PBM for inequalities, logdet for semidefinite). The
  logdet kernels are experimental: measured on the covariance MLE they
  converge but land short of the projected quadratic.
- `auto_rho_init`: (opt-in) calibrate the initial penalty from the problem at
  x0: `ρ = clamp(‖∇f(x0)‖ / max(‖c̃(x0)‖, ε), 1, 1e6)` on the scaled
  constraints — the penalty gradient then balances the objective gradient,
  avoiding the measured escalation waste (the default `rho_init = 10` needs
  ~130 outer iterations of escalation on AC-OPF). Measured: wins Rosetta
  AC-OPF case5 (viol 0.34 vs 0.60 at 200 outer iterations) but loses the
  TopOpt local-stress problem badly (near-feasible starts give a tiny
  scaled violation and an over-large penalty: viol 0.009 vs 5.7e-6, 7×
  slower) — opt-in for infeasible-start problems, off by default.
- `rho_init`, `rho_max`, `rho_incr`, `rho_decr`: initial/maximum penalty and the
  increase/decrease factors (two-way adaptation).
- `max_iter`: maximum outer iterations.
- `ctol`: feasibility tolerance.
- `eta0`, `omega0`: initial feasibility/optimality targets of the subproblems.
- `weights`: per-relaxed-group penalty weights, one entry per relaxed
  constraint group ordered equality groups first, then inequality groups
  (default: all ones). Positive finite numbers; copied internally, so the
  options are never mutated.
- `lsq_multipliers`: initialize equality multipliers from the least-squares
  stationarity residual (default `true`).
- `prox`: (opt-in) proximal regularization of the AL subproblems
  (Rockafellar): adds `τ/2‖x − x̄‖²` to the subproblem objective, anchored
  at the outer iterate — conditions the ill-conditioned subproblems of the
  escalated penalty. `0` (default) disables it. Composes with every penalty
  mode (`:bm`, `:pbm`, `:mixed`, `:logdet`, `:mixed_logdet`) and with
  `curvature = :sr1`; with `curvature = :newton`, the exact-Hessian subproblems add the
  τI term (the prox term's true curvature). Only the `two_level` inner loop
  rebuilds from the un-proxed objective, so its inner anchor replaces the
  outer prox. Measured: 10% faster with slightly better feasibility on
  Rosetta AC-OPF case5 (151.7 vs 169.2 s, viol 0.584 vs 0.599), and on
  TopOpt local-stress 32% faster and more feasible on the single-level
  solve but converging to a heavier design (obj 0.181 vs 0.094 — the
  anchor bias), while the 3-stage SIMP continuation flips that trade:
  2.7× faster (204 vs 560 s) *and* a lighter final design (obj 0.186 vs
  0.187) at viol 5.3e-9 — opt-in. Combinations measured on Rosetta case5:
  with `penalty = :pbm`, prox is 13% faster and lands on a lower f but
  less feasible (159.5 s, viol 0.524 vs 183.4 s, 0.399 — no dominant win);
  with `curvature = :sr1`, prox is 27% faster but far from the optimum
  (57.6 s, f = 14187, viol 0.158 vs 78.9 s, f = 17576, viol 0.016) — the
  anchor counteracts SR1's curvature exploration, so the combination is
  not recommended.
- `memory`: L-BFGS memory of the built-in subproblem solver (default `50`;
  the curvature history is reused across outer iterations).
- `qn_outer_reset`: when the built-in quasi-Newton secant history is
  dropped across outer iterations (`:never` default — reusing the history
  is measured faster on the AC-OPF/TopOpt benchmarks; `:penalty` — reset
  whenever the penalty `ρ` or a selective group weight changes, since the
  secant model of the old AL objective is then stale; `:always` — reset
  every outer iteration). The split-secant penalty base always follows
  `ρ`; the L-BFGS / SR1 penalty-scaled base diagonal is refreshed with `ρ`
  when a reset occurs (and on warm continuation), while with `:never` the
  carried base stays matched to the retained secant history.
- `curvature`: the curvature approximation of the built-in subproblem
  solver, `:lbfgs` (default), `:sr1` (limited-memory symmetric rank-one —
  captures indefiniteness, intended for the trust-region subproblems),
  `:newton` (experimental, opt-in: exact-Hessian Newton trust-region
  solves — MathOptInterface evaluator Hessians for JuMP-converted models,
  AD otherwise, with the stale-Cholesky preconditioned Steihaug CG; the
  box-barrier mode auto-pairs with it) or `:hybrid` (experimental,
  opt-in: the trust-region Hessian model sums the exact Gauss-Newton
  penalty terms `ρw·JᵀJ` of the relaxed constraint groups — matrix-free
  through one forward finite difference and one reverse pass each, with
  the inequality rows restricted to the active set frozen at the
  subproblem iterate — plus an L-BFGS model of the remainder
  (`λ`-weighted terms; the composite's quasi-Newton part covers the
  remainder with the structured-secant update (Dennis–Gay–Welsch: the
  exact terms' curvature is subtracted from the secant pairs, so the
  QN models only the remainder), and the identity base operator is used
  since the penalty scale is already exact in the terms). Experimental;
  measured on the TopOpt local-stress single-level solve: the matvec
  cost dominates (a forward finite difference + a reverse pass per CG
  iteration against full-FEA stress constraints) — no completion within
  20 min vs the 4.5 min L-BFGS baseline; on Rosetta case5 the
  JuMP-converted blocks use the exact sparse evaluator Jacobian (two
  sparse matvecs per CG iteration) and, with the `second_order` labels,
  converge to machine-precision feasibility in 29 outer iterations /
  34.3 s (see `second_order` below) — faster than SR1 (80 s) and Newton
  (43.8 s), at a 1.4% higher objective (a different feasible local
  solution). The remainder-only L-BFGS inverse was also measured as a
  Steihaug CG preconditioner and is deliberately not wired (it stalled
  the solve on case5). Opt-in.
- `curvature = :split` (experimental, opt-in): the split-secant model
  for problems without exact Hessians — the penalty part
  `φ = ρ/2‖c‖² + ρ/2‖g⁺‖²` and the remainder `ψ = f + yᵀc + λᵀg⁺` get
  separate L-BFGS histories: the penalty pair `(s, ∇φ(x⁺) − ∇φ(x))` is
  the exact directional second derivative of the dominant penalty
  curvature from gradient differences alone (two reverse passes of the
  scalar penalty function per accepted step, no Hessian-vector
  products), the remainder receives the structured-secant corrected
  pair `(s, y − Δ∇φ)` (Dennis–Gay–Welsch in gradient-difference form),
  the CG model is the sum of the two two-loop recursions and the
  penalty model's inverse is the Steihaug preconditioner. Quadratic
  penalty mode, no elastic mode, any model (no JuMP requirement).
  Measured on the TopOpt local-stress single-level solve: no completion
  within 40 min vs the 4.5 min L-BFGS baseline — the two penalty-part
  reverse passes per accepted step (full FEA adjoints) dominate; the
  design targets problems with cheap constraint evaluations.
- `curvature = :fdgrad` (experimental, opt-in): inexact-Newton curvature
  from one-sided finite differences of the Zygote-computed AL gradient
  (`Hv = (g(x+εv) − g(x))/ε`, reusing the driver's current gradient so
  each Hessian-vector product costs one extra gradient evaluation;
  Zygote cannot be nested and ForwardDiff cannot cross its tape); pair
  with `cg_maxiter` (via `sub_options`) for a small product budget.
  Measured on the TopOpt local-stress single-level solve: no completion
  within 15 min at `cg_maxiter = 5` vs the 4.5 min L-BFGS baseline —
  the per-CG-iteration gradient evaluations dominate on FEA-heavy
  constraints; a single CG iteration with the L-BFGS preconditioner
  (`cg_maxiter = 1`, `precond = true`, plain `:lbfgs`) also loses (no
  completion within 28 min: steepest-descent-quality steps).
  Measured: `:sr1` is a massive- `second_order`: (opt-in, with `curvature = :hybrid`) a
  [`SecondOrderSelection`](@ref) selecting which relaxed constraint
  groups contribute their exact multiplier-weighted curvature `μᵀ∇²c`
  (MathOptInterface Lagrangian-Hessian triplets, one sparse assembly
  per subproblem iterate) on top of the Gauss-Newton term; untagged
  groups keep the Gauss-Newton term only, with their multiplier
  curvature absorbed by the L-BFGS remainder. JuMP-converted blocks
  only. `nothing` (default) disables the exact terms. Measured on
  Rosetta case5: labeling all groups (with the structured-secant
  composite update) converges to machine-precision feasibility in
  29 outer iterations / 34.3 s (viol 9.3e-14, f = 17808 — 1.4% above
  the 17553 optimum Newton finds, a different feasible local solution)
  vs 80 s for SR1 and 43.8 s for Newton.
- `inexact_cg`: (opt-in) pass the subproblem tolerance to the built-in
  trust-region solver as a relative Steihaug CG residual tolerance
  (Dembo–Eisenstat–Steihaug inexact Newton: the CG stops once
  `‖r‖ ≤ sub_tol·‖r₀‖`, so loose subproblems run few Hessian-vector
  products and the budget tightens to zero as the outer loop
  converges). `false` (default) keeps the exact CG. Measured on Rosetta
  case5 (hybrid + all labels): bit-for-bit the same trajectory at 3.6%
  less wall-clock (251.9 vs 261.4 s) — a small win, off by default
  pending the TopOpt characterization.
- `sub_options.cg_maxiter`, `sub_options.precond` (for the built-in
  quasi-Newton solver): cap the Steihaug CG iterations and enable the
  L-BFGS two-loop as the CG preconditioner (off by default — the
  preconditioner changes the steps). Measured on the TopOpt stress
  solve: `cg_maxiter = 1` + `precond = true` takes
  steepest-descent-quality steps (no completion within 28 min vs the
  4.5 min baseline); the split model's penalty-inverse preconditioner
  also activates through `precond = true`.
  Rosetta AC-OPF case5 win (80 vs 219 s, viol 0.016 vs 0.60, f near the
  true optimum) but slower on the TopOpt local-stress problem (no
  completion within 31 min vs ~6 min for L-BFGS) — opt-in; `:newton` with
  `box_barrier` solves case5 to the true optimum (43.8 s, f = 17553,
  viol 3.5e-8) — second-order only, opt-in.
- `elastic`: relax the equalities through slack variables,
  `yᵀ(c−s) + ρ/2‖c−s‖² + μΣ√(sᵢ²+ε²)`, the elastic mode of the augmented
  Lagrangian (more robust to infeasible subproblems; default `false`).
- `elastic_mu`: the slack penalty coefficient of the elastic mode.
- `elastic_bound`: the box bound on the elastic slack variables `s`
  (default `1e3`, so a single equality can absorb violations up to that
  magnitude; previously hard-coded).
- `warm_continue`: reuse the previous run's final iterate, multipliers,
  per-group weights and quasi-Newton curvature when `optimize!` is called
  again on the same workspace (e.g. across the stages of a SIMP
  continuation, where the model or the hyper-parameters change between
  solves); the multipliers are rescaled to the new constraint scales, while
  `ρ`, `η`, `ω`, the filter and the Anderson history are re-initialized from
  the new options. Measured on the released 0.2.5 code (TopOpt local-stress
  SIMP continuation): warm continuation is consistently *faster* than cold
  restarts (26% on a coarse 3-step schedule, 10% on a fine 6-step one) and
  keeps the design at the stress threshold (violation 0.0 vs 0.005 on 3
  steps, 0.003 vs 0.032 on 6 steps), while cold restarts end with a lighter
  objective but slightly violate the stress limit. Use it when feasibility
  or runtime dominate the continuation, not for a lower final objective.
- `h0`: base operator of the built-in L-BFGS recursion, `:penalty` (the
  default: the *direct* Hessian base is `(1+ρ)I`, i.e. the inverse base
  applied at the bottom of the two-loop recursion is `1/(1+ρ)`, matching
  the penalty curvature scale) or `:identity`. Re-measured on
  0.2.5/0.2.6: `:identity` is 12% slower on single-shot TopOpt solves for
  a 1% better objective and better PGLib case5 feasibility (gap 0.10 vs
  0.12, violation 1.02 vs 1.14), while on a warm 6-step SIMP continuation
  (`warm_continue = true`) it is 9% faster but loses 21% of the final
  objective (0.198 vs 0.163) with a 3× larger stress violation — the
  faster variant is not close enough in accuracy there, so `:penalty`
  stays the default.
- `hard_rho`: the penalty weight (default `1e3`, must be positive) for
  constraints *kept hard* with the built-in sub-solver
  (`AugLagAlg()` with a partially-relaxing `RelaxConstraintSelection`):
  the kept equality/inequality constraints are folded into the
  subproblem objective as the smooth quadratic penalty
  `hard_rho/2·(‖c‖² + ‖g⁺‖²)` (the ALM-for-relaxed / penalty-for-kept
  split) and removed from the submodel so the box-only quasi-Newton
  solver accepts it; the kept constraints' feasibility is traded against
  `hard_rho` (large values drive their violation to zero). External
  sub-solvers receive the kept constraints natively instead. Measured on
  the TopOpt local-stress single-level solve with the stress constraints
  kept hard: converges in one outer iteration (132.7 s) but leaves the
  expected `hard_rho` residual — max solid stress 5.7e-4 over the
  threshold at a 2.2× heavier design; the relaxed ALM is strictly better
  there, this path is for problems with a cheap-hard/expensive-soft
  split.
- `watchdog`, `watchdog_tau`, `watchdog_tol`: Birgin–Martínez-style
  nonmonotone outer acceptance (default `false`). When enabled, a step is
  accepted only if its scaled objective does not exceed the recursive-mean
  reference `f̄ ← (1-τ)·f̄ + τ·f/fscale` (τ = `watchdog_tau`; the reference
  starts at the first accepted value and is left unchanged on rejected
  steps, so repeated failures eventually escalate the penalty), with an
  additive scale-aware slack `f/fscale ≤ f̄ + watchdog_tol·max(|f̄|, 1)`
  (default `0.0`). Combined with `filter`, both acceptance tests must
  pass. Opt-in, measured mixed: on the TopOpt local-stress problem the
  trajectories are bit-for-bit identical to the default (the subsolver
  always returns merit-decreasing steps), on Rosetta AC-OPF case5 it is a
  wash (milestones within 1–3 outer iterations), but on cases 14/118 it
  *hurts* — with merit-increasing subproblem steps the watchdog rejects
  them outright and the iterate can freeze (case118 ends at the start
  point, f = 0, viol 23 vs 0.62 for the default). A positive
  `watchdog_tol` relaxes the rejection and is the intended setting for
  such problems. Kept as an opt-in safety net for subsolvers that
  reliably return bad steps.
- `anderson_ineq`: (opt-in) extend the Anderson acceleration (currently
  equality-only) to the inequality multiplier map of the classical
  quadratic penalty: the unprojected update `λ + ρw·g` is mixed with the
  last two iterates (same depth-2 least-squares mixing as the equality
  block) and the mix is re-projected onto the nonnegative orthant
  (ADMM-style Anderson with re-projection). Inactive for the PBM penalty
  modes. Measured on the TopOpt local-stress single-level solve (current
  default config): a wall-clock wash (262.6 vs 264.6 s) with a 4.6%
  lighter feasible design (obj 0.0895 vs 0.0938, reproduced exactly
  across configurations) and a marginally larger final violation
  (6.2e-6 vs 5.7e-6) — no time win, so it stays off by default; the
  opt-in "light-design recipe". With `anderson_depth = 5` the design is
  a further 0.2% lighter and the violation beats the default (obj
  0.0893, viol 5.4e-6) at the same wall-clock.
- `anderson_depth`: the history depth of the Anderson mixing (default
  `2`, must be ≥ 1; `1` disables the mixing). Applies to both the
  equality map and, when `anderson_ineq` is enabled, the inequality map.
- `multiplier_relax`: (opt-in) Eckstein-style adaptive relaxation of the
  multiplier step: when the subproblem stationarity residual at the
  accepted iterate (the projected gradient of the subproblem objective,
  the built-in solver's own stopping metric) exceeds the requested
  subproblem tolerance, the dual increment is scaled down by the
  achieved-accuracy ratio `θ = clamp(sub_tol/‖res‖, 0.1, 1)` — a loose
  inner solve cannot poison the multiplier estimates with a full step.
  Applies to the equality updates and the classical quadratic inequality
  updates (the Anderson residuals are scaled to match); the PBM/SD
  multiplier updates are left unscaled. One extra subproblem-gradient
  evaluation per outer iteration when enabled. Measured on the TopOpt
  local-stress single-level solve: 2.1% slower (309.5 vs 303.1 s) but a
  2.1% lighter feasible design (obj 0.0918 vs 0.0938) with marginally
  better feasibility — a small quality-for-time trade, off by default.
- `spectral_rho`: (opt-in) replace the two-way penalty decrease on good
  steps with a spectral (Barzilai–Borwein) update of the dual step:
  `ρ ← ‖Δc‖²/⟨Δc, Δy⟩` from the last two iterates of the dual map
  (Xu–Figueiredo–Goldstein style), applied only on a credible positive
  correlation, limited to `[ρ/rho_decr, ρ·rho_incr]` and
  `[rho_init/10, rho_max]`. Equality and inequality multipliers
  participate (semidefinite matrices do not); the elastic mode is not
  supported (falls back to the two-way rule there). Escalation on bad
  steps is unchanged. Measured on the TopOpt local-stress single-level
  solve (current default config): 3.0% slower (272.6 vs 264.6 s) and a
  1.3% heavier design (obj 0.0950 vs 0.0938) — a straight loss, off by
  default. (An earlier 6.2%-faster measurement was against a
  fixed-tolerance configuration and does not carry over.)
- `dual_secant`: (opt-in) Broyden secant correction on the equality
  multiplier map (the Birgin–Martínez "improving ultimate convergence"
  device): the inverse secant model of the residual map of `y += ρw·c` is
  refined with the good-Broyden inverse update from the map's secant
  pairs, and the multiplier step becomes the quasi-Newton step
  `y − C·(ρw·c)` (the first step reproduces the plain ascent), safeguarded
  back to the plain ascent when the model step exceeds twice its norm.
  Replaces the plain update and the equality Anderson mixing when
  enabled; inactive for the elastic mode and without relaxed equalities.
  Awaiting the AC-OPF measurement (the TopOpt stress problem has no
  relaxed equalities, so the path is inert there).
- `filter`, `stall_retry`, `selective`, `safeguard`, `two_way`, `levenberg`:
  toggles for the corresponding defaults (all `true`). `filter` enables the
  objective/violation filter of the outer globalization: a step is accepted
  unless a previous iterate dominates it in both the scaled objective and
  the scaled violation (additive objective margins, so negative objectives
  and large offsets cannot reverse the logic), and acceptance is
  transactional — a rejected trial is discarded, the current point is
  blocked in the filter and the penalty escalates from there.
  Re-measured on 0.2.5: removing the selective weights costs ~79% TopOpt
  wall-clock, removing the multiplier safeguard degrades PGLib case14 (gap
  0.19 → 0.28), removing the Levenberg damping trades ~30% TopOpt speed for
  a worse objective and feasibility; the filter, stall retry and the
  two-way ρ decrease are inert on the measured benchmarks (kept as safety
  nets).
- `sub_tol_schedule`: `:eta` (the default), `:eta2`, `:fixed` (`1e-8`) or
  `:relative`. The default `:eta` schedule loosens the subproblem tolerance as the outer
  feasibility target tightens (clamped to `[1e-6, 1e-2]`): cheap sub-solves
  while the outer loop only needs rough steps, floored at `1e-6` for the
  final accuracy (measured 28% faster than `:eta2` on TopOpt stress with
  4.8x tighter final feasibility). `:eta2` (clamped to `[1e-10, 1e-8]`)
  remains for maximal final accuracy. `:relative` sets the inner tolerance
  proportional to the current constraint violation,
  `clamp(sub_tol_rel * v_prev, 1e-10, 1e-2)` with `sub_tol_rel` (default
  `0.1`, must be in `(0, 1)`): the Eckstein–Silva practical relative
  criterion — the subproblem is solved only to an accuracy comparable to
  the current infeasibility, so effort concentrates where it pays. Measured
  on the TopOpt local-stress single-level solve: bit-for-bit the same
  trajectory as the `:eta` schedule at 3% more wall-clock (290.9 vs
  282.2 s) — no TopOpt win, so `:eta` stays the default.
  The first subproblem is tightened separately by `first_sub_tol` (see
  below). An explicit `sub_options.tol` (for the built-in solver a `tol`
  key in the `sub_options` named tuple) is a user override that wins over
  the schedule; with the default `sub_options = nothing` the schedule
  governs the tolerance.
  The schedule governs every sub-solver:
  external solvers (Ipopt, MMA, NLopt) receive the current tolerance through
  their options via the package extensions (`_set_sub_tol`), including when
  no `sub_options` are supplied (default options carrying the scheduled
  tolerance are constructed).
- `first_sub_tol`: the first subproblem is solved to
  `min(sub_tol, first_sub_tol)` (default `1e-6`); the first inner solve
  selects the local basin the whole solve follows (measured on the TopOpt
  local-stress problem: the schedule's loose first solve lands in a 4%
  heavier design's basin), so it is tightened while later subproblems keep
  the cheap schedule tolerance. Measured: the default `:eta` schedule plus
  `first_sub_tol = 1e-6` reproduces the light-design trajectory of a
  fixed-`1e-6` override bit-for-bit at 12.7% less wall-clock (264.6 vs
  303.1 s). Set `first_sub_tol = nothing` for the pre-0.4.1 behavior.
- `first_sub_iters`: how many of the leading subproblems get the
  `first_sub_tol` tightening (default `1`, must be ≥ 1). Measured on the
  TopOpt single-level solve: `2` is bit-for-bit inert (262.0 vs 264.6 s,
  identical trajectory) — the basin is selected by the first solve alone.
- `max_time`: a wall-clock budget in seconds (default `Inf`): no new
  subproblem is started once the budget is exhausted, and the solve
  returns the last completed outer iterate.
- `on_iteration`: (opt-in) a per-iteration callback
  `on_iteration(iter, x, f(x), vnorm)` called after every recorded outer
  iteration (with a copy of the iterate; rejected/reverted steps record
  the unchanged iterate); returning `true` stops the loop
  and reports the just-recorded iterate.
- `analytical_gradient`: (opt-in) assemble the built-in subproblem's
  gradient analytically as `∇f + Σ Jᵀv` — one vector-Jacobian product per
  constraint group through the existing reverse-mode machinery, exposed
  via a ChainRules rrule (the SDP-extension pattern) — instead of
  differentiating the composed AL closure. Quadratic penalty mode only
  (no PBM, elastic or `curvature = :newton`). Measured on the TopOpt
  local-stress single-level solve: bit-for-bit the same trajectory as
  the composed-AD path at 17.8% more wall-clock (311.6 vs 264.6 s) — the
  per-group reverse passes cost more than the single composed pass on
  this one-group problem; off by default, an architecture/robustness
  option for multi-group problems.
- `stop_kkt`, `kkt_tol`: the convergence test is KKT-complete by default
  (`stop_kkt = true`): once `vnorm ≤ ctol` the solve also requires the full
  primal-dual residuals of the original model — the box-projected gradient
  of the Lagrangian with the *effective* multiplier estimates
  (`y + ρw c̃`, `max(0, λ + ρw g̃)`, the projected PSD duals), the scalar
  complementarity `max |λ⁺ⱼg̃ⱼ|`, the cone projection residual and the
  kept-hard feasibility — to satisfy `≤ kkt_tol` (default `1e-6`). The
  residuals are reported in both scaled and original units in the result's
  `state` (see `AugLagResult`). `:kkt_converged` is claimable for the
  classical quadratic and PBM/mixed kernels with every constraint relaxed
  (the PBM effective dual is its derivative on the barrier branch, which
  decays quadratically on strictly feasible rows); the logdet modes, kept-hard
  constraints and the elastic mode stop at feasibility and report
  `:feasibility_completed` with the residual snapshot instead (`stop_kkt =
  false` keeps the feasibility-only completion for feasibility tasks). The tolerance comparisons are in the scaled units of
  the solve (scaled objective, scaled constraint functions and weights);
  the residual snapshot on the workspace reports both `*_scaled` and the
  corresponding original-unit `*_raw` residuals. The checker costs one
  Lagrangian-gradient assembly per outer iteration once feasible.
- `outer_schedule`: `:bm` (the default) — the Birgin–Martínez complexity
  scaling where both the feasibility target `η` and the subproblem accuracy
  target `ω` tighten with the full `1/ρ` factor on good steps (and reset
  with `1/ρ` on escalation) — or `:default` (the gentler `ρ^-0.9` /
  `ρ^-0.1` exponents, the pre-0.2.10 behavior). Measured consistently
  faster: on the TopOpt local-stress single-level `p = 3` solve it
  converges in 11 vs 13 outer iterations (312 vs 360 s) at a slightly
  worse final accuracy (viol 5.7e-6 vs 1.2e-6), and on Rosetta AC-OPF
  case5 it is 16% faster (217 vs 258 s) with marginally better feasibility
  (viol 0.366 vs 0.369).
- `scaling`: normalize the relaxed constraints and the objective by their
  reference magnitudes, so the penalty applies to balanced, unit-scaled
  constraint violations (default `true`).
- `scale_mode`: the constraint scale scheme — `:gradient` (default, the
  historical scheme) uses the Curtis–Jiang–Robinson-style
  finite-difference gradient-magnitude probe per group; `:value` scales
  each group/component by its reference magnitude `max |c(x₀)|`.
- `auto_weights`: (opt-in) initialize each relaxed group's penalty weight
  from the objective/violation gradient balance at `x0` (clamped to
  `[1, 1e6]`), so each group's penalty force balances the objective
  gradient at unit violation (default `false`).
- `two_level`, `two_level_iters`, `two_level_tau`: (experimental, opt-in)
  two-level semi-proximal inner loop for the semidefinite block
  (SDPNAL+-style sPADMM adapted to nonlinear `P(x)`, plan S2 option B):
  after each subproblem solve, alternate the multiplier projection with
  `two_level_iters` prox-augmented subproblem solves
  (`AL(x) + τ/2‖x − x̂‖²`). Requires the built-in sub-solver and relaxed
  semidefinite constraints. Measured: 12× faster on the N=8 covariance MLE
  (1.9 vs 23.2 s, same 1.3e-8 accuracy) and 2.7× faster on the BMI (5.7 vs
  15.6 s, with a more stable closed loop, λ = −1.07 vs −0.82).
- `box_barrier`, `box_barrier_scale`: (experimental, opt-in) Ipopt-style
  barrierification of the subproblem's box bounds: the box enters the
  subproblem objective as a log barrier `−μ Σ(log(x−l) + log(u−x))` with a
  C² extension outside, `μ` adapts by the implied-dual complementarity on
  the near-bound coordinates (Ipopt-style κ rule), the start is pushed off
  the bounds by the barrier thickness (bound-push), and the hard box stays
  projected in the subproblem (fraction-to-boundary at τ = 1) so the
  iterate never leaves the bounds.
  `box_barrier = missing` (the default) is automatic: **on** with
  `curvature = :newton` (measured on Rosetta case5: 43.8 s to f = 17553, viol 3.5e-8)
  and **off** with the first-order subproblems (measured harmful there:
  viol 0.66 vs 0.40).
- `pbm_adaptive`: (opt-in) Ipopt-style adaptation for the PBM penalty
  modes: each inequality group's effective penalty tracks the
  complementarity of its implied duals (grow it when the complementarity
  exceeds `min(1e-2, kkt_tol)`, shrink it when well-complemented) instead
  of following the global penalty. Measured on Rosetta AC-OPF case5: ~10%
  faster (256 vs 284 s) at the same feasibility.
- `restore`: (opt-in) Ipopt-style restoration phase: when the subproblem
  iterate blows up (non-finite or exploding violation) instead of just
  reverting to the previous point, solve a feasibility-only problem
  (`min Σ‖c‖² + Σ‖g⁺‖² + Σ‖viol_sd‖²` over the box, on the same scaled
  constraints as the main phase) with the built-in quasi-Newton driver to
  recover a usable iterate, then continue.
- `restore_stall`: (opt-in, with `restore`) also trigger the restoration
  when feasibility stalls: no improvement of more than `restore_tol` over
  the last `restore_stall` outer iterations. The restored point replaces
  the iterate and the equality multipliers are re-estimated (least
  squares) there; at most 2 restorations per solve across all triggers
  (stall and blow-up). `0` (default) keeps the blow-up-only trigger.
- `restore_tol`: the feasibility-improvement threshold for the
  `restore_stall` trigger, in the units of `restore_tol_mode`: `:relative`
  (default `1e-2`: the violation must have dropped by more than 1% over
  the window) or `:absolute` (a drop in the raw scaled violation). The
  main phase is not feasibility-preserving, so when a restoration point is
  strictly more feasible than the final main-phase iterate it is reported
  as the result. Measured on Rosetta AC-OPF case5: `restore = true,
  restore_stall = 5` drives the violation from 0.60 to 1.6e-6 and the
  objective to f = 17858 (the true optimum) in ~300 s (vs the 169.7 s /
  viol 0.60 / f 8921 default) — a decisive opt-in win. On the TopOpt SAND
  tutorial it fires but cannot close the equilibrium gap: the raw merit
  Σ‖Ku−f‖² is a KᵀK least-squares whose SIMP stiffness conditioning
  κ(K)² stalls any first-order restore at resid ~0.08 (only the nested
  solve u = K⁻¹f — the NAND formulation from the SAND literature — or
  second-order steps reach equilibrium there).
- `restore_prox`: (opt-in) Rockafellar anchor weight `τ` on the
  restoration objective: `min Σ‖c‖² + Σ‖g⁺‖² + τ/2‖z − x̄‖²` with `x̄` the
  pre-restoration iterate — the violation merit alone can wander along its
  zero manifold; `τ > 0` keeps the restored point close to the previous
  solution. The anchor is a per-variable scaled pseudo-Huber (log-cosh)
  penalty: each variable is scaled by its box width, and the anchor
  gradient is `τ·tanh(Δᵢ/wᵢ)` — magnitude below `τ` for every variable,
  saturating instead of growing linearly. `0` (default) disables the
  anchor.
- `keep_all`: keep the trajectory of outer iterates in the result.
"""
mutable struct AugLagOptions{S,R,W}
    sub_options::S
    relaxed::R
    penalty::Symbol
    rho_init::Real
    rho_max::Real
    rho_incr::Real
    rho_decr::Real
    auto_rho_init::Bool
    auto_weights::Bool
    curvature::Symbol
    prox::Real
    max_iter::Int
    ctol::Real
    eta0::Real
    omega0::Real
    weights::W
    lsq_multipliers::Bool
    scaling::Bool
    scale_mode::Symbol
    memory::Int
    qn_outer_reset::Symbol
    elastic::Bool
    elastic_mu::Real
    elastic_bound::Real
    warm_continue::Bool
    filter::Bool
    watchdog::Bool
    watchdog_tau::Real
    watchdog_tol::Real
    anderson_ineq::Bool
    anderson_depth::Int
    multiplier_relax::Bool
    spectral_rho::Bool
    dual_secant::Bool
    stall_retry::Bool
    selective::Bool
    safeguard::Bool
    two_way::Bool
    levenberg::Bool
    h0::Symbol
    hard_rho::Real
    sub_tol_schedule::Symbol
    sub_tol_rel::Real
    first_sub_tol::Union{Nothing,Real}
    first_sub_iters::Int
    max_time::Real
    on_iteration::Union{Nothing,Function}
    analytical_gradient::Bool
    stop_kkt::Bool
    kkt_tol::Real
    second_order::Union{Nothing,SecondOrderSelection}
    inexact_cg::Bool
    outer_schedule::Symbol

    two_level::Bool
    two_level_iters::Int
    two_level_tau::Real
    box_barrier::Union{Bool,Missing}
    box_barrier_scale::Real
    restore::Bool
    restore_stall::Int
    restore_tol::Real
    restore_tol_mode::Symbol
    restore_prox::Real
    pbm_adaptive::Bool
    keep_all::Bool
end
function AugLagOptions(;
    sub_options=nothing,
    relaxed=RelaxConstraintSelection(),
    penalty::Symbol=:quadratic,
    rho_init::Real=10.0,
    rho_max::Real=1e10,
    rho_incr::Real=10.0,
    rho_decr::Real=10.0,
    auto_rho_init::Bool=false,
    auto_weights::Bool=false,
    curvature::Symbol=:lbfgs,
    prox::Real=0.0,
    max_iter::Int=1000,
    ctol::Real=1e-6,
    eta0::Real=0.5,
    omega0::Real=1.0,
    weights=nothing,
    lsq_multipliers::Bool=true,
    scaling::Bool=true,
    scale_mode::Symbol=:gradient,
    memory::Int=50,
    qn_outer_reset::Symbol=:never,
    elastic::Bool=false,
    elastic_mu::Real=1e3,
    elastic_bound::Real=1e3,
    warm_continue::Bool=false,
    filter::Bool=true,
    watchdog::Bool=false,
    watchdog_tau::Real=0.5,
    watchdog_tol::Real=0.0,
    anderson_ineq::Bool=false,
    anderson_depth::Int=2,
    multiplier_relax::Bool=false,
    spectral_rho::Bool=false,
    dual_secant::Bool=false,
    stall_retry::Bool=true,
    selective::Bool=true,
    safeguard::Bool=true,
    two_way::Bool=true,
    levenberg::Bool=true,
    h0::Symbol=:penalty,
    hard_rho::Real=1e3,
    sub_tol_schedule::Symbol=:eta,
    sub_tol_rel::Real=0.1,
    first_sub_tol=1e-6,
    first_sub_iters::Int=1,
    max_time::Real=Inf,
    on_iteration=nothing,
    analytical_gradient::Bool=false,
    stop_kkt::Bool=true,
    kkt_tol::Real=1e-6,
    second_order=nothing,
    inexact_cg::Bool=false,
    outer_schedule::Symbol=:bm,

    two_level::Bool=false,
    two_level_iters::Int=5,
    two_level_tau::Real=1.0,
    box_barrier=missing,
    box_barrier_scale::Real=1.0,
    restore::Bool=false,
    restore_stall::Int=0,
    restore_tol::Real=1e-2,
    restore_tol_mode::Symbol=:relative,
    restore_prox::Real=0.0,
    pbm_adaptive::Bool=false,
    keep_all::Bool=false,
)
    penalty in (:quadratic, :pbm, :mixed, :logdet, :mixed_logdet) || throw(
        ArgumentError("penalty must be :quadratic, :pbm, :mixed, :logdet or :mixed_logdet"),
    )
    outer_schedule in (:default, :bm) ||
        throw(ArgumentError("outer_schedule must be :default or :bm"))
    sub_tol_schedule in (:fixed, :eta2, :eta, :relative) ||
        throw(ArgumentError("sub_tol_schedule must be :fixed, :eta2, :eta or :relative"))
    0 < sub_tol_rel < 1 || throw(ArgumentError("sub_tol_rel must be in (0, 1)"))
    (first_sub_tol === nothing || first_sub_tol > 0) ||
        throw(ArgumentError("first_sub_tol must be positive or nothing"))
    first_sub_iters >= 1 || throw(ArgumentError("first_sub_iters must be >= 1"))
    max_time > 0 || throw(ArgumentError("max_time must be positive"))
    kkt_tol > 0 || throw(ArgumentError("kkt_tol must be positive"))
    scale_mode in (:value, :gradient) ||
        throw(ArgumentError("scale_mode must be :value or :gradient"))
    (second_order === nothing || second_order isa SecondOrderSelection) ||
        throw(ArgumentError("second_order must be a SecondOrderSelection or nothing"))
    two_level_iters >= 1 || throw(ArgumentError("two_level_iters must be >= 1"))
    two_level_tau > 0 || throw(ArgumentError("two_level_tau must be positive"))
    box_barrier_scale > 0 || throw(ArgumentError("box_barrier_scale must be positive"))
    (box_barrier === true || box_barrier === false || box_barrier === missing) ||
        throw(ArgumentError("box_barrier must be true, false or missing (automatic)"))
    curvature in (:lbfgs, :sr1, :newton, :hybrid, :split, :fdgrad) || throw(
        ArgumentError(
            "curvature must be :lbfgs, :sr1, :newton, :hybrid, :split or :fdgrad"
        ),
    )
    prox >= 0 || throw(ArgumentError("prox must be non-negative"))
    rho_init > 0 || throw(ArgumentError("rho_init must be positive"))
    rho_max >= rho_init || throw(
        ArgumentError(
            "rho_max must be at least rho_init (got rho_max=$rho_max < rho_init=$rho_init)",
        ),
    )
    rho_incr > 1 || throw(ArgumentError("rho_incr must be > 1"))
    rho_decr > 1 || throw(ArgumentError("rho_decr must be > 1"))
    ctol > 0 || throw(ArgumentError("ctol must be positive"))
    eta0 > 0 || throw(ArgumentError("eta0 must be positive"))
    omega0 > 0 || throw(ArgumentError("omega0 must be positive"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be >= 0"))
    memory >= 0 || throw(ArgumentError("memory must be >= 0"))
    qn_outer_reset in (:never, :penalty, :always) ||
        throw(ArgumentError("qn_outer_reset must be :never, :penalty or :always"))
    elastic_mu > 0 || throw(ArgumentError("elastic_mu must be positive"))
    elastic_bound > 0 || throw(ArgumentError("elastic_bound must be positive"))
    hard_rho > 0 || throw(ArgumentError("hard_rho must be positive"))
    0 < watchdog_tau < 1 || throw(ArgumentError("watchdog_tau must be in (0, 1)"))
    watchdog_tol >= 0 || throw(ArgumentError("watchdog_tol must be non-negative"))
    anderson_depth >= 1 || throw(ArgumentError("anderson_depth must be >= 1"))
    restore_stall >= 0 || throw(ArgumentError("restore_stall must be >= 0"))
    restore_tol_mode in (:relative, :absolute) ||
        throw(ArgumentError("restore_tol_mode must be :relative or :absolute"))
    restore_tol > 0 || throw(ArgumentError("restore_tol must be positive"))
    if restore_tol_mode === :relative
        restore_tol < 1 || throw(ArgumentError("relative restore_tol must be < 1"))
    end
    restore_prox >= 0 || throw(ArgumentError("restore_prox must be non-negative"))
    return AugLagOptions(
        sub_options,
        relaxed,
        penalty,
        rho_init,
        rho_max,
        rho_incr,
        rho_decr,
        auto_rho_init,
        auto_weights,
        curvature,
        prox,
        max_iter,
        ctol,
        eta0,
        omega0,
        weights,
        lsq_multipliers,
        scaling,
        scale_mode,
        memory,
        qn_outer_reset,
        elastic,
        elastic_mu,
        elastic_bound,
        warm_continue,
        filter,
        watchdog,
        watchdog_tau,
        watchdog_tol,
        anderson_ineq,
        anderson_depth,
        multiplier_relax,
        spectral_rho,
        dual_secant,
        stall_retry,
        selective,
        safeguard,
        two_way,
        levenberg,
        h0,
        hard_rho,
        sub_tol_schedule,
        sub_tol_rel,
        first_sub_tol,
        first_sub_iters,
        max_time,
        on_iteration,
        analytical_gradient,
        stop_kkt,
        kkt_tol,
        second_order,
        inexact_cg,
        outer_schedule,
        two_level,
        two_level_iters,
        two_level_tau,
        box_barrier,
        box_barrier_scale,
        restore,
        restore_stall,
        restore_tol,
        restore_tol_mode,
        restore_prox,
        pbm_adaptive,
        keep_all,
    )
end

"""
    AugLagResult

The result of an [`AugLagAlg`](@ref) optimization: the `GenericResult`-style
fields `minimizer` and `minimum`, the (currently `nothing`) sub-solver
`results`, `trajectory` — the vector of outer-loop iterates
`(x, f(x), ‖v(x)‖∞)` when `AugLagOptions(keep_all = true)`, `nothing`
otherwise — and `status`, the explicit termination reason as a `Symbol`:

- `:kkt_converged`: the full KKT residuals of the original model (feasibility,
  stationarity, complementarity, cone residuals) passed the tolerance gate.
- `:feasibility_completed`: the violation passed `ctol` in feasibility-only
  mode (`stop_kkt = false`), or the KKT stationarity is incomplete because
  kept-hard constraints have no available multipliers.
- `:infeasible_stationary`: the iterate is a bound-projected stationary point
  of the violation measure at the capped penalty — NOT a feasibility
  certificate for nonconvex constraints.
- `:iteration_limit`: `max_iter` outer iterations were exhausted.
- `:max_time`: the wall-clock budget `max_time` was exhausted.
- `:inner_failure`: the final outer iteration's subproblem failed or was
  rejected (a blow-up revert with no restoration).
- `:user_stopped`: the `on_iteration` callback requested termination.
- `:numerical_error`: the reported point or its residuals are non-finite.
- `:unknown`: the constructor default before a solve (backwards compatible).

The full residual snapshot in scaled and original units, the multipliers
(including the PSD `Y`), the penalty history and the acceptance bookkeeping
are stored on the workspace: `ws.state` after an in-place `optimize!(ws)`.
"""
struct AugLagResult{TM1,TM2,R,TR,C} <: AbstractResult
    minimizer::TM1
    minimum::TM2
    results::R
    trajectory::TR
    status::Symbol
    convstate::C
end
function AugLagResult(minimizer, minimum, results, trajectory)
    return AugLagResult(minimizer, minimum, results, trajectory, :unknown, nothing)
end
function AugLagResult(minimizer, minimum, results, trajectory, status)
    return AugLagResult(minimizer, minimum, results, trajectory, status, nothing)
end

# Shared convergence snapshot for the ALM/SQSDP result types (the
# QuasiNewton driver builds its own step-based ConvergenceState).
function _result_convstate(status::Symbol, kkt, ctol::Real)
    cs = ConvergenceState{Float64}()
    res = abs(kkt.stat_scaled)
    for key in (:comp_scaled, :sd_comp, :sd_proj_resid)
        if hasproperty(kkt, key)
            v = getproperty(kkt, key)
            isfinite(v) && (res = max(res, abs(v)))
        end
    end
    cs.kkt_residual = res
    cs.ipopt_residual = res
    infeas = max(kkt.feas_scaled, kkt.box_viol)
    if hasproperty(kkt, :hard_feas_raw) && isfinite(kkt.hard_feas_raw)
        infeas = max(infeas, kkt.hard_feas_raw)
    end
    cs.infeas = infeas
    cs.x_converged = false
    cs.fabs_converged = false
    cs.frel_converged = false
    cs.kkt_converged = status === :kkt_converged
    cs.ipopt_converged = cs.kkt_converged
    cs.infeas_converged = isfinite(infeas) && infeas <= ctol
    cs.f_increased = false
    cs.converged = status === :kkt_converged || status === :feasibility_completed
    return cs
end

mutable struct AugLagWorkspace{
    M<:VecModel,X<:AbstractVector,O<:AugLagOptions,S<:Union{Nothing,AbstractOptimizer}
} <: Workspace
    model::M
    x0::X
    options::O
    sub_alg::S
    state::Any
end

function Workspace(
    model::VecModel,
    optimizer::AugLagAlg,
    x0::AbstractVector,
    args...;
    options::AugLagOptions=AugLagOptions(),
    kwargs...,
)
    if optimizer.sub_alg === nothing
        sel = options.relaxed
        nsd = length(_relaxed_indices(sel.sd, model.sd_constraints, sel.labels))
        ntotal_sd = length(model.sd_constraints.fs)
        nsd == ntotal_sd || throw(
            ArgumentError(
                "AugLagAlg() cannot keep semidefinite constraints hard for the " *
                "built-in QuasiNewtonAlg; relax them (`RelaxConstraintSelection(sd = true)`) " *
                "or pass a sub_alg.",
            ),
        )
        nsets = length(_relaxed_indices(sel.sets, model.set_constraints, sel.labels))
        ntotal_sets = length(model.set_constraints.fs)
        nsets == ntotal_sets || throw(
            ArgumentError(
                "AugLagAlg() cannot keep function-in-set constraints hard for the " *
                "built-in QuasiNewtonAlg; relax them (`RelaxConstraintSelection(sets = true)`) " *
                "or pass a sub_alg.",
            ),
        )
        # kept (non-relaxed) equality/inequality constraints are allowed:
        # they are folded into the built-in subproblem as a smooth quadratic
        # penalty with weight hard_rho (see the hard_rho option).
    end
    return AugLagWorkspace(model, copy(x0), options, optimizer.sub_alg, nothing)
end

# Convenience: default to the model's initial point when no x0 is given.
function Workspace(
    model::VecModel,
    optimizer::AugLagAlg,
    args...;
    options::AugLagOptions=AugLagOptions(),
    kwargs...,
)
    isempty(args) &&
        return Workspace(model, optimizer, getinit(model); options=options, kwargs...)
    return Workspace(
        model, optimizer, args[1], Base.tail(args)...; options=options, kwargs...
    )
end

# ------------------------------------------------------------------
# Subproblem construction
# ------------------------------------------------------------------
# The sub-solver options with the outer loop's current subproblem tolerance
# applied (the adaptive sub_tol_schedule governs every sub-solver). The
# fallback keeps the options unchanged; solver-specific methods live in the
# package extensions (NonconvexAugLagLabIpoptExt / -MMAExt / -NLoptExt).
_set_sub_tol(alg, options, tol) = options

# The inner (subproblem) tolerance of one outer iteration: an explicit
# sub_options.tol override wins; otherwise the schedule - :fixed (1e-8),
# :eta2 (clamp(eta^2, 1e-10, 1e-8)), :eta (clamp(eta^2, 1e-6, 1e-2)) or
# :relative (clamp(sub_tol_rel * vprev, 1e-10, 1e-2), the Eckstein-Silva
# practical relative criterion: the subproblem only needs to be solved to
# an accuracy proportional to the current constraint violation):
# loose inner solves while the outer loop only needs rough steps, with a
# 1e-6 floor for the final accuracy.
function _sub_tol_value(schedule, tol_override, eta, vprev, sub_tol_rel)
    tol_override !== nothing && return Float64(tol_override)
    schedule === :fixed && return 1e-8
    schedule === :eta2 && return clamp(eta^2, 1e-10, 1e-8)
    schedule === :eta && return clamp(eta^2, 1e-6, 1e-2)
    schedule === :relative && return clamp(sub_tol_rel * max(vprev, 1e-12), 1e-10, 1e-2)
    return throw(ArgumentError("sub_tol_schedule must be :fixed, :eta2, :eta or :relative"))
end

function _subproblem(
    model::VecModel, sel::RelaxConstraintSelection, weights::Union{Nothing,AbstractVector}
)
    eq_rel = _relaxed_indices(sel.eq, model.eq_constraints, sel.labels)
    ineq_rel = _relaxed_indices(sel.ineq, model.ineq_constraints, sel.labels)
    sd_rel = _relaxed_indices(sel.sd, model.sd_constraints, sel.labels)
    sets_rel = _relaxed_indices(sel.sets, model.set_constraints, sel.labels)
    kept_eq = VectorOfFunctions(
        EqConstraint[c for (i, c) in enumerate(model.eq_constraints.fs) if !(i in eq_rel)]
    )
    kept_ineq = VectorOfFunctions(
        IneqConstraint[
            c for (i, c) in enumerate(model.ineq_constraints.fs) if !(i in ineq_rel)
        ],
    )
    kept_sd = VectorOfFunctions(
        SDConstraint[c for (i, c) in enumerate(model.sd_constraints.fs) if !(i in sd_rel)]
    )
    kept_sets = VectorOfFunctions(
        FunctionInSet[
            c for (i, c) in enumerate(model.set_constraints.fs) if !(i in sets_rel)
        ],
    )
    return eq_rel,
    ineq_rel, sd_rel, sets_rel,
    VecModel(
        model.objective,
        kept_eq,
        kept_ineq,
        kept_sd,
        kept_sets,
        VariableInSet[],
        model.box_min,
        model.box_max,
        model.init,
        model.integer,
    )
end

# ------------------------------------------------------------------
# Violation measure of the relaxed constraints
# ------------------------------------------------------------------
_vecval(v::Number) = [v]
_vecval(v::AbstractVector) = vec(v)

# Extension hook (overridden by NonconvexAugLagLabSDPExt)
function _sd_violation(model, i, x)
    return throw(
        ArgumentError(
            "Semidefinite constraints are selected for relaxation but " *
            "NonconvexSemidefinite is not loaded; load it to enable the " *
            "projected augmented Lagrangian for semidefinite constraints.",
        ),
    )
end

# ------------------------------------------------------------------
# Augmented Lagrangian objective (quadratic / PBM)
# ------------------------------------------------------------------
# Quadratic-log penalty/barrier kernel (Ben-Tal–Zibulevsky PBM scaling,
# C² across the feasible/infeasible switch) for c ≤ 0 in the package
# convention g ≤ 0:
#     φ_F(g; u, r) = −(u²/r) log(1 − r g / u)   (g ≤ 0, u > 0; 0 if u = 0)
#     φ_I(g; u, r) = PHR quadratic              (g > 0)
# The feasible branch has derivative u/(1 − r g/u) and second derivative
# r/(1 − r g/u)²: at g = 0 value 0, first derivative u and second derivative
# r match the PHR branch exactly (for active u > 0), giving a C² join. The
# effective multiplier u/(1 − r g/u) decreases quadratically on strictly
# feasible rows without a pruning heuristic, and no clamping is needed
# (the log argument is ≥ 1 for g ≤ 0).
function _pbm_barrier(g, u, r)
    s = 0.0
    for i in eachindex(g)
        ui = u[i]
        ui > 0 || continue
        t = -r * g[i] / ui
        if isnan(t)
            return NaN
        elseif !isfinite(t)
            # t overflowed to +Inf: the true contribution is below Float64
            # resolution (u² log(t)/r -> 0 as u -> 0); avoid 0 * Inf
            continue
        end
        s += -(ui * ui / r) * log1p(t)
    end
    return s
end

# PBM feasible-side effective multiplier (kernel derivative):
# u/(1 - r g / u), with the same overflow guard as _pbm_barrier.
function _pbm_multiplier(u::Real, g::Real, r::Real)
    u > 0 || return 0.0
    t = -r * g / u
    if isnan(t)
        return NaN
    elseif !isfinite(t)
        return 0.0
    end
    return u / (1 + t)
end

function _unit_weights(weights, indices)
    n = length(indices)
    weights === nothing && return ones(n)
    length(weights) == n || throw(
        ArgumentError(
            "weights must have one entry per relaxed constraint group ($n), got $(length(weights)).",
        ),
    )
    w = Float64.(collect(weights))
    all(x -> isfinite(x) && x > 0, w) ||
        throw(ArgumentError("weights entries must be positive and finite."))
    return w
end

# The per-group penalty-gradient weight of one group: w = |grad f| / |grad
# 1/2||viol||^2| at x0, clamped so each group's penalty force at unit
# violation balances the objective gradient (auto_weights).
function _auto_weight(g, x, gscale)
    _, dg = NonconvexCore.value_gradient(z -> sum(abs2, _vecval(g(z))) / 2, x)
    dg === nothing && return 1.0
    return clamp(gscale / max(norm(dg), 1e-8), 1.0, 1e6)
end
function _auto_weight_set(model, i, x, sc, gscale)
    g = z -> _set_violation(model, i, z, sc)
    _, dg = NonconvexCore.value_gradient(z -> sum(abs2, g(z)) / 2, x)
    dg === nothing && return 1.0
    return clamp(gscale / max(norm(dg), 1e-8), 1.0, 1e6)
end

# The per-group weights in the order [eq; ineq; sets]; copied and validated
# so options are never mutated or aliased across kinds.
function _group_weights(weights, neq, nineq, nsets)
    n = neq + nineq + nsets
    weights === nothing && return (ones(neq), ones(nineq), ones(nsets))
    length(weights) == n || throw(
        ArgumentError(
            "weights must have one entry per relaxed constraint group in the order [eq; ineq; sets] ($n groups), got $(length(weights)).",
        ),
    )
    w = Float64.(collect(weights))
    all(x -> isfinite(x) && x > 0, w) ||
        throw(ArgumentError("weights entries must be positive and finite."))
    return (w[1:neq], w[(neq + 1):(neq + nineq)], w[(neq + nineq + 1):end])
end

# ------------------------------------------------------------------
# Powell-Hestenes-Rockafellar (PHR) kernel for scalar inequalities
# ------------------------------------------------------------------
# The safeguarded ALM inequality term with the package convention g ≤ 0:
#     ψ(g; λ, r) = (‖max(0, λ + r g)‖² − ‖λ‖²) / (2r)
# Its derivative with respect to g is the projected multiplier estimate
#     μ = max(0, λ + r g),
# which is exactly the multiplier-update map of the outer loop, so the
# subproblem the inner solver minimizes and the update that follows it are
# mutually consistent. The kernel is C¹ (its derivative vanishes continuously
# at the switching surface λ + r g = 0), and its activity set is
# {λ + r g > 0}: an inequality can be kernel-active while strictly feasible
# (g ≤ 0), unlike the classical λᵀg⁺ + r/2‖g⁺‖² form whose derivative is zero
# for every strictly feasible inequality and kinks at g = 0 when λ > 0.
# Every inequality path — objective, gradient, Hessian/Gauss-Newton
# contribution, elastic variant and objective recovery — must go through
# these kernels so value, derivative and multiplier update never disagree.
function _phr_multiplier(g, λ, r)
    return max.(λ .+ r .* g, 0.0)
end

function _phr_active(g, λ, r)
    return (λ .+ r .* g) .> 0.0
end

function _phr_value(g, λ, r)
    μ = _phr_multiplier(g, λ, r)
    return (sum(abs2, μ) - sum(abs2, λ)) / (2r)
end

# Multiplier buffers per constraint group (one vector of multipliers per
# relaxed constraint).
function _init_multipliers(model, sel, x0=model.init)
    eq_rel, ineq_rel, _, _, _ = _subproblem(model, sel, nothing)
    y = [zeros(length(_vecval(model.eq_constraints.fs[i](x0)))) for i in eq_rel]
    λ = [zeros(length(_vecval(model.ineq_constraints.fs[i](x0)))) for i in ineq_rel]
    return y, λ
end

# ------------------------------------------------------------------
# Problem scaling (Curtis, Jiang & Robinson style)
# ------------------------------------------------------------------
# The augmented Lagrangian penalty multiplies squared constraint values, so
# constraint groups with very different gradient magnitudes get very different
# curvatures and the subproblems become ill-conditioned (this is what breaks
# the classical scheme on problems like AC-OPF). Scale each relaxed group by
# the largest gradient magnitude at the initial point (capped below at 1) and
# the objective by its initial magnitude, then run the classical algorithm on
# the balanced problem; the returned objective is unscaled.
function _group_scales(model::VecModel, sel, x0, scale_mode::Symbol=:gradient)
    eq_rel, ineq_rel, _, _, _ = _subproblem(model, sel, nothing)
    scales = Float64[]
    if scale_mode === :value
        # Value-based scaling: each group by its reference magnitude.
        for (kind, rel) in (("eq", eq_rel), ("ineq", ineq_rel))
            fs = kind == "eq" ? model.eq_constraints.fs : model.ineq_constraints.fs
            for i in rel
                v0 = _vecval(fs[i](x0))
                sc = maximum(abs, v0)
                push!(scales, (isfinite(sc) && sc >= 1.0) ? sc : 1.0)
            end
        end
    else
        # Gradient-magnitude scale from one finite-difference probe per
        # group (clipped to the box, with a backward fallback and a
        # scale-1 fallback for domain failures; see the guarded probes).
        δ = 1e-6 .* (1 .+ abs.(x0))
        sp = min.(δ, max.(model.box_max .- x0, 0.0))
        sm = min.(δ, max.(x0 .- model.box_min, 0.0))
        xp = x0 .+ sp
        xm = x0 .- sm
        np = norm(sp)
        nm = norm(sm)
        for (kind, rel) in (("eq", eq_rel), ("ineq", ineq_rel))
            fs = kind == "eq" ? model.eq_constraints.fs : model.ineq_constraints.fs
            for i in rel
                c = fs[i]
                c0 = _vecval(c(x0))
                finite0 = all(isfinite, c0)
                d = 0.0
                if finite0 && np > 0
                    c1 = try
                        _vecval(c(xp))
                    catch
                        nothing
                    end
                    if c1 !== nothing && all(isfinite, c1)
                        d = norm(c1 .- c0) / np
                    end
                end
                if d == 0.0 && finite0 && nm > 0
                    c1 = try
                        _vecval(c(xm))
                    catch
                        nothing
                    end
                    if c1 !== nothing && all(isfinite, c1)
                        d = norm(c1 .- c0) / nm
                    end
                end
                push!(scales, max(1.0, isfinite(d) ? d : 0.0))
            end
        end
    end
    return eq_rel, ineq_rel, scales
end

function _scaled_problem(model::VecModel, sel, x0, scale_mode::Symbol=:gradient)
    eq_rel, ineq_rel, scales = _group_scales(model, sel, x0, scale_mode)
    # Scaled constraint functions: c̃(x) = c(x) / d.
    eq_fs = [
        (x -> _vecval(model.eq_constraints.fs[eq_rel[i]](x)) ./ scales[i]) for
        i in eachindex(eq_rel)
    ]
    ineq_fs = [
        (
            x ->
                _vecval(model.ineq_constraints.fs[ineq_rel[i]](x)) ./
                scales[length(eq_rel) + i]
        ) for i in eachindex(ineq_rel)
    ]
    return eq_fs, ineq_fs, scales
end

function _auglag_objective_scaled(
    model::VecModel,
    sel,
    weights::Tuple,
    ρ::Real,
    y,
    λ,
    sd_terms::Function,
    penalty::Symbol,
    objective0,
    eq_fs,
    ineq_fs,
    b_ineq=nothing,
)
    w_eq, w_ineq = weights
    function _objective(x)
        target = objective0(x)
        for (kk, c) in enumerate(eq_fs)
            cv = _vecval(c(x))
            r = ρ * w_eq[kk]
            target += dot(y[kk], cv) + r / 2 * dot(cv, cv)
        end
        for (kk, c) in enumerate(ineq_fs)
            g = _vecval(c(x))
            r = ρ * w_ineq[kk]
            cbar = b_ineq === nothing ? r : b_ineq[kk]
            if penalty in (:pbm, :mixed, :mixed_logdet)
                # C² quadratic-log barrier on the feasible side, PHR on the
                # infeasible side; at g = 0 value, first and second
                # derivatives match for active rows.
                r_eff = b_ineq === nothing ? r : b_ineq[kk]
                feas = g .<= 0
                target += _pbm_barrier(g[feas], λ[kk][feas], r_eff)
                if any(.!feas)
                    target += _phr_value(g[.!feas], λ[kk][.!feas], r_eff)
                end
            else
                target += _phr_value(g, λ[kk], r)
            end
        end
        target += sd_terms(x)
        return target
    end
    return _objective
end

# Exact Gauss-Newton penalty terms of the relaxed constraint groups at x
# (for curvature = :hybrid): rho*w*J'J per group, matrix-free, with the
# inequality rows restricted to the PHR-active set {λ + ρ w g > 0} frozen
# at x. JuMP-converted
# blocks use the exact sparse evaluator Jacobian (two sparse matvecs per
# CG iteration, one Jacobian evaluation per rebound); the rest use the
# finite-difference matvec. The evaluator's row order is inequalities
# first, then equalities; the scaling folds into the jump weights
# (c = s*c~ so rho*w*J~'J~ = (rho*w/s^2) J'J).
# Row ranges of every model constraint block belonging to a JuMP evaluator
# in the evaluator's converted order (all of its inequality rows first, then
# all of its equality rows). Unlike a running offset over the relaxed groups
# only, the walk covers EVERY model constraint of the evaluator, so a
# kept-hard block interleaved in the model — or a non-JuMP block mixed into
# the same model — does not shift the rows of the relaxed JuMP groups. A
# non-JuMP block gets the empty range 1:0.
function _jump_rows(je, model, x)
    irows = Vector{UnitRange{Int}}(undef, length(model.ineq_constraints.fs))
    off = 0
    for (i, c) in enumerate(model.ineq_constraints.fs)
        if _is_jump_block(c, je)
            nrows = length(_vecval(model.ineq_constraints.fs[i](x)))
            irows[i] = (off + 1):(off + nrows)
            off += nrows
        else
            irows[i] = 1:0
        end
    end
    erows = Vector{UnitRange{Int}}(undef, length(model.eq_constraints.fs))
    for (i, c) in enumerate(model.eq_constraints.fs)
        if _is_jump_block(c, je)
            nrows = length(_vecval(model.eq_constraints.fs[i](x)))
            erows[i] = (off + 1):(off + nrows)
            off += nrows
        else
            erows[i] = 1:0
        end
    end
    return irows, erows
end

# Kept-hard JuMP blocks folded into the built-in subproblem objective as a
# smooth hard_rho/2‖c‖² penalty: their Hessian contributions for
# `_jump_al_hessian` are (rows, multiplier-curvature values hard_rho·c,
# Jacobian-square weights sqrt(hard_rho)) per block; inequality blocks are
# masked to the violated rows.
function _jump_kept_terms(model, je, x, irows, erows, hard_rho, kept_eq_idx, kept_ineq_idx)
    terms = Tuple{UnitRange{Int},Vector{Float64},Vector{Float64}}[]
    for i in kept_eq_idx
        _is_jump_block(model.eq_constraints.fs[i], je) || continue
        rows = erows[i]
        c0 = _vecval(model.eq_constraints.fs[i](x))
        push!(terms, (rows, hard_rho .* c0, fill(sqrt(hard_rho), length(rows))))
    end
    for i in kept_ineq_idx
        _is_jump_block(model.ineq_constraints.fs[i], je) || continue
        rows = irows[i]
        g = _vecval(model.ineq_constraints.fs[i](x))
        gp = max.(g, 0.0)
        push!(terms, (rows, hard_rho .* gp, sqrt(hard_rho) .* Float64.(g .> 0)))
    end
    return terms
end

function _hybrid_terms(
    x,
    model,
    eq_rel,
    ineq_rel,
    eq_fs,
    ineq_fs,
    w_eq,
    w_ineq,
    ρ,
    je,
    scales,
    so_eq,
    so_ineq,
    y,
    λ,
)
    neq = length(eq_rel)
    terms = ()
    # evaluator-length multiplier vector (row order: inequalities first,
    # then equalities) for the label-gated exact curvature terms
    μ = if je !== nothing && (any(so_ineq) || any(so_eq))
        zeros(je.nineq + je.neq)
    else
        nothing
    end
    irows, erows = je === nothing ? (nothing, nothing) : _jump_rows(je, model, x)
    for (k, i) in enumerate(ineq_rel)
        gv = _vecval(ineq_fs[k](x))
        act = _phr_active(gv, λ[k], ρ * w_ineq[k])
        if je !== nothing && _is_jump_block(model.ineq_constraints.fs[i], je)
            rows = irows[i]
            w = ρ * w_ineq[k] / scales[neq + k]^2
            terms = (terms..., JumpGaussNewtonTerm(je, rows, w, copy(x), act))
            if so_ineq[k]
                s = scales[neq + k]
                for (j, r) in enumerate(rows)
                    act[j] && (μ[r] = (λ[k][j] + ρ * w_ineq[k] * gv[j]) / s)
                end
            end
        else
            terms = (terms..., GaussNewtonTerm(ineq_fs[k], ρ * w_ineq[k], copy(x), act))
        end
    end
    for (k, i) in enumerate(eq_rel)
        if je !== nothing && _is_jump_block(model.eq_constraints.fs[i], je)
            rows = erows[i]
            w = ρ * w_eq[k] / scales[k]^2
            terms = (terms..., JumpGaussNewtonTerm(je, rows, w, copy(x)))
            if so_eq[k]
                s = scales[k]
                cv = _vecval(eq_fs[k](x))
                for (j, r) in enumerate(rows)
                    μ[r] = (y[k][j] + ρ * w_eq[k] * cv[j]) / s
                end
            end
        else
            terms = (terms..., GaussNewtonTerm(eq_fs[k], ρ * w_eq[k], copy(x)))
        end
    end
    μ === nothing || (terms = (terms..., JumpLagrangianTerm(je, μ, copy(x))))
    return terms
end

# The penalty part phi = rho/2 (||c||^2 + ||g_act||^2) of the scaled AL
# objective and its gradient (one reverse pass), for the split-secant
# curvature model: the penalty secant pair uses the exact gradient
# difference, and the remainder receives the corrected pair. With the PHR
# kernel the inequality rows are restricted to the PHR activity set
# {λ + r g > 0} (pass the multiplier buffers `λ`); with `λ = nothing` the
# classical violation part ||g⁺||² is returned (the infeasibility-detection
# measure, where λ = 0). `ρ` may be a `Ref` so the outer loop can update
# the penalty without rebuilding the closure (the split-secant model keeps
# its history across outer iterations while ρ changes).
function _penalty_closure(eq_fs, ineq_fs, w_eq, w_ineq, ρ, λ=nothing)
    return x -> begin
        ρv = ρ isa Base.RefValue ? ρ[] : ρ
        v = 0.0
        for (k, c) in enumerate(eq_fs)
            cv = _vecval(c(x))
            v += (ρv * w_eq[k] / 2) * dot(cv, cv)
        end
        for (k, c) in enumerate(ineq_fs)
            g = _vecval(c(x))
            if λ === nothing
                gp = max.(g, 0.0)
                v += (ρv * w_ineq[k] / 2) * dot(gp, gp)
            else
                act = _phr_active(g, λ[k], ρv * w_ineq[k])
                v += (ρv * w_ineq[k] / 2) * dot(g[act], g[act])
            end
        end
        return v
    end
end
function _penalty_gradient(eq_fs, ineq_fs, w_eq, w_ineq, ρ, λ=nothing)
    φ = _penalty_closure(eq_fs, ineq_fs, w_eq, w_ineq, ρ, λ)
    return x -> begin
        # copy out: the value_gradient buffer may be reused across calls
        g = NonconvexCore.value_gradient(φ, x)[2]
        return g === nothing ? zeros(length(x)) : copy(g)
    end
end

# Refresh the diagonal base operator of the split-secant penalty model when
# the outer penalty changes (the base inverse must scale like 1/ρ).
_refresh_penalty_h0!(::Any, ρ) = nothing
function _refresh_penalty_h0!(P::DiagonalPreconditioner, ρ)
    P.d .= max(ρ, 1.0)
    return P
end

# Refresh the base diagonal (and memory) of a warm-carried quasi-Newton
# approximation: h0 = :penalty depends on the current initial penalty ρ, and
# a changed memory must trim the carried history.
_refresh_base_scaling!(::Any, memory, ρ) = nothing
function _refresh_base_scaling!(H::LBFGSApprox, memory, ρ)
    if H.H0 isa DiagonalPreconditioner
        H.H0.d .= 1 + ρ
    end
    if memory >= 0 && H.memory != memory
        H.memory = memory
        while length(H.s) > H.memory
            popfirst!(H.s)
            popfirst!(H.y)
            popfirst!(H.ρ)
        end
    end
    H.cache_m = -1
    H.cache_lu = nothing
    return H
end
function _refresh_base_scaling!(H::LimitedMemorySR1Approx, memory, ρ)
    if H.B0 isa DiagonalPreconditioner
        H.B0.d .= 1 + ρ
    end
    if memory >= 0 && H.memory != memory
        H.memory = memory
        while length(H.s) > H.memory
            popfirst!(H.s)
            popfirst!(H.u)
            popfirst!(H.α)
        end
    end
    return H
end
# Refresh the penalty-scaled direct base diagonal of the outer curvature
# models when the outer penalty changes (L-BFGS/SR1 base is (1+ρ)I; the
# split-secant penalty model uses the inverse-base diagonal max(ρ,1); the
# composite remainder starts from the identity and needs no refresh).
_refresh_outer_base!(::Any, ρ) = nothing
function _refresh_outer_base!(H::LBFGSApprox, ρ)
    if H.H0 isa DiagonalPreconditioner
        H.H0.d .= 1 + ρ
    end
    H.cache_m = -1
    H.cache_lu = nothing
    return H
end
function _refresh_outer_base!(H::LimitedMemorySR1Approx, ρ)
    if H.B0 isa DiagonalPreconditioner
        H.B0.d .= 1 + ρ
    end
    return H
end
function _refresh_outer_base!(H::SplitSecantApprox, ρ)
    _refresh_penalty_h0!(H.qn_pen.H0, ρ)
    return H
end

# Smooth quadratic penalty over the KEPT (non-relaxed) constraints, folded
# into the built-in quasi-Newton subproblem objective with weight hard_rho
# (the ALM-for-relaxed / penalty-for-kept split; the kept constraints are
# then removed from the submodel so the box-only solver accepts it). The
# feasibility of the kept constraints is traded against hard_rho (an exact
# penalty argument: large hard_rho drives their violation to zero).
function _hard_penalty_objective(obj, kept_eq, kept_ineq, hard_rho, n)
    return z -> begin
        v = obj(z)
        x = length(z) == n ? z : @view(z[1:n])
        for c in kept_eq.fs
            cv = _vecval(c(x))
            v += (hard_rho / 2) * dot(cv, cv)
        end
        for c in kept_ineq.fs
            gv = max.(_vecval(c(x)), 0.0)
            v += (hard_rho / 2) * dot(gv, gv)
        end
        return v
    end
end

# Analytical gradient path for the built-in quasi-Newton subproblems (#32):
# the AL objective's gradient is assembled as grad f + one J'v per
# constraint group (vector-Jacobian products through the existing
# reverse-mode machinery, no materialized Jacobian), and exposed to AD via
# a ChainRules rrule (the same pattern the SDP extension uses for the cone
# projection), so the prox / box-barrier / hard-penalty wrappers keep
# working. Quadratic penalty mode only (the PBM branch has its own
# closed-form derivative, future work).
struct AnalyticalALObjective{TF,TE,TI,TY,TL,TW,TS} <: Function
    scaled_obj::TF
    eq_fs::TE
    ineq_fs::TI
    y::TY
    λ::TL
    w_eq::TW
    w_ineq::TW
    ρ::Float64
    sd_terms::TS
end

function (a::AnalyticalALObjective)(x)
    v = a.scaled_obj(x)
    for (k, c) in enumerate(a.eq_fs)
        cv = _vecval(c(x))
        r = a.ρ * a.w_eq[k]
        v += dot(a.y[k], cv) + r / 2 * dot(cv, cv)
    end
    for (k, c) in enumerate(a.ineq_fs)
        gv = _vecval(c(x))
        r = a.ρ * a.w_ineq[k]
        v += _phr_value(gv, a.λ[k], r)
    end
    return v + a.sd_terms(x)
end

# ∇L(x) = ∇f(x) + Σ Jᵢ(x)ᵀ (yᵢ + ρ wᵢ c̃ᵢ(x)) + Σ Jⱼ(x)ᵀ max(0, λⱼ + ρ wⱼ g̃ⱼ)
# (the PHR activity set, not just the violated rows) + ∇(sd terms); each
# Jᵀv is one reverse pass.
function _analytical_al_gradient(a::AnalyticalALObjective, x)
    _, ∇f = NonconvexCore.value_gradient(a.scaled_obj, x)
    ∇f === nothing && (∇f = zeros(length(x)))
    g = copy(∇f)
    for (k, c) in enumerate(a.eq_fs)
        cv = _vecval(c(x))
        v = a.y[k] .+ (a.ρ * a.w_eq[k]) .* cv
        gJ = NonconvexCore.value_gradient(z -> dot(_vecval(c(z)), v), x)[2]
        gJ === nothing || (g .+= gJ)
    end
    for (k, c) in enumerate(a.ineq_fs)
        gv = _vecval(c(x))
        r = a.ρ * a.w_ineq[k]
        act = _phr_active(gv, a.λ[k], r)
        if any(act)
            v = zero(gv)
            v[act] = a.λ[k][act] .+ r .* gv[act]
            gJ = NonconvexCore.value_gradient(z -> dot(_vecval(c(z)), v), x)[2]
            gJ === nothing || (g .+= gJ)
        end
    end
    # the sd terms carry their own exact rrule (the cone-projection one)
    gsd = NonconvexCore.value_gradient(a.sd_terms, x)[2]
    gsd === nothing || (g .+= gsd)
    return g
end

function ChainRulesCore.rrule(a::AnalyticalALObjective, x)
    val = a(x)
    function analytical_pullback(Δ)
        g = _analytical_al_gradient(a, x)
        return (ChainRulesCore.NoTangent(), Δ .* g)
    end
    return val, analytical_pullback
end

# Violation measure of the relaxed constraints on the scaled functions.
# The relaxed indices are passed in (they are computed once per solve;
# recomputing the subproblem decomposition per call is a hot-path cost).
function _scaled_violation(eq_fs, ineq_fs, sd_rel, sets_rel, model, x, set_scales=nothing)
    v = Float64[]
    for c in eq_fs
        append!(v, abs.(_vecval(c(x))))
    end
    for c in ineq_fs
        append!(v, max.(_vecval(c(x)), 0.0))
    end
    for i in sd_rel
        append!(v, _sd_violation(model, i, x))
    end
    for (k, i) in enumerate(sets_rel)
        sc = set_scales === nothing ? nothing : set_scales[k]
        append!(v, _set_violation(model, i, x, sc))
    end
    return v
end
function _scaled_violation(eq_fs, ineq_fs, sd_rel, model::VecModel, x)
    return _scaled_violation(eq_fs, ineq_fs, sd_rel, Int[], model, x, nothing)
end

# Raw scaled constraint values at x (signed equalities, inequalities as-is)
# — the ingredients of the objective recovery and the violation norm, so
# the hot path evaluates each relaxed constraint exactly once.
function _scaled_constraint_values(eq_fs, ineq_fs, x)
    eqvals = [_vecval(c(x)) for c in eq_fs]
    ineqvals = [_vecval(c(x)) for c in ineq_fs]
    return eqvals, ineqvals
end

# Violation vector from precomputed scaled values (without the sd part).
function _scaled_violation_from(eqvals, ineqvals)
    v = Float64[]
    for cv in eqvals
        append!(v, abs.(cv))
    end
    for gv in ineqvals
        append!(v, max.(gv, 0.0))
    end
    return v
end

# Recover the (unscaled) objective from the AL value and the raw scaled
# constraint values at the same point (classical quadratic mode):
#   f = fscale · (L_ρ − Σ (yᵀc̃ + ρw/2‖c̃‖²) − Σ ψ_PHR(g̃; λ, ρw)).
# The PHR kernel includes its −‖λ‖²/(2r) shift, so the recovery subtracts
# exactly the terms the AL objective added. Saves the extra objective and
# constraint evaluations of re-evaluating obj(x) after every accepted step
# (Percival's objective recovery).
function _recover_objective(mt, eqvals, ineqvals, y, λ, w_eq, w_ineq, ρ, fscale)
    f = mt
    for (k, cv) in enumerate(eqvals)
        r = ρ * w_eq[k]
        f -= dot(y[k], cv) + r / 2 * dot(cv, cv)
    end
    for (k, gv) in enumerate(ineqvals)
        r = ρ * w_ineq[k]
        f -= _phr_value(gv, λ[k], r)
    end
    return fscale == 1.0 ? f : f * fscale
end

# ------------------------------------------------------------------
# Full KKT residuals of the original model
# ------------------------------------------------------------------
# Independently recomputed primal-dual residuals in both the solver's
# internal scaled units and the model's original units. Multipliers are the
# effective estimates of the safeguarded ALM: y + ρw c̃ for the relaxed
# equalities and max(0, λ + ρw g̃) for the relaxed inequalities (the same
# quantities whose gradients vanish at a solved subproblem), lifted to
# original units by μ_orig = fscale · μ̃ / s. Kept-hard constraints enter the
# stationarity through their penalty-gradient terms when the built-in
# sub-solver penalizes them; with an external sub-solver their multipliers
# are unavailable, so `stat_complete` is false and no KKT success is
# claimed. The cone parts (dual projection residual, complementarity and
# stationarity contribution) come from the `_sd_kkt` extension hook.
function _kkt_residuals(
    model::VecModel,
    eq_rel,
    ineq_rel,
    sd_rel,
    kept_eq,
    kept_ineq,
    kept_sd_idx,
    eq_fs,
    ineq_fs,
    x,
    y,
    λ,
    Y,
    scales,
    fscale,
    w_eq,
    w_ineq,
    ρ,
    hard_rho;
    kept_penalty::Bool=true,
    penalty::Symbol=:quadratic,
    b_ineq=nothing,
    eqvals=nothing,
    ineqvals=nothing,
    sets_rel=Int[],
    Msets=nothing,
    set_scales=nothing,
    w_sets=nothing,
    kept_sets=(),
)
    neq = length(eq_rel)
    use_eqvals = eqvals !== nothing && length(eqvals) == length(eq_rel)
    use_ineqvals = ineqvals !== nothing && length(ineqvals) == length(ineq_rel)
    # primal residuals of the relaxed constraints (scaled and raw units);
    # reuse the accepted point's constraint values when the caller has them
    feas_scaled = if use_eqvals && use_ineqvals
        v = _scaled_violation_from(eqvals, ineqvals)
        for i in sd_rel
            append!(v, _sd_violation(model, i, x))
        end
        for (k, i) in enumerate(sets_rel)
            sc = set_scales === nothing ? nothing : set_scales[k]
            append!(v, _set_violation(model, i, x, sc))
        end
        norm(v, Inf)
    else
        norm(_scaled_violation(eq_fs, ineq_fs, sd_rel, sets_rel, model, x, set_scales), Inf)
    end
    feas_raw = 0.0
    for (k, i) in enumerate(eq_rel)
        raw = if use_eqvals
            eqvals[k] .* scales[k]
        else
            _vecval(model.eq_constraints.fs[i](x))
        end
        feas_raw = max(feas_raw, norm(raw, Inf))
    end
    for (k, i) in enumerate(ineq_rel)
        raw = if use_ineqvals
            ineqvals[k] .* scales[neq + k]
        else
            _vecval(model.ineq_constraints.fs[i](x))
        end
        feas_raw = max(feas_raw, norm(max.(raw, 0.0), Inf))
    end
    for i in sd_rel
        feas_raw = max(feas_raw, norm(_sd_violation(model, i, x), Inf))
    end
    for (k, i) in enumerate(sets_rel)
        sc = set_scales === nothing ? nothing : set_scales[k]
        feas_raw = max(feas_raw, norm(_set_violation(model, i, x, sc), Inf))
    end
    # kept-hard residuals (raw units only; the kept constraints are not
    # part of the CJR scaling)
    hard_feas_raw = 0.0
    for c in kept_eq.fs
        hard_feas_raw = max(hard_feas_raw, norm(_vecval(c(x)), Inf))
    end
    for c in kept_ineq.fs
        hard_feas_raw = max(hard_feas_raw, norm(max.(_vecval(c(x)), 0.0), Inf))
    end
    for i in kept_sd_idx
        hard_feas_raw = max(hard_feas_raw, norm(_sd_violation(model, i, x), Inf))
    end
    for c in kept_sets
        hard_feas_raw = max(hard_feas_raw, norm(NonconvexCore.set_violation(c, x), Inf))
    end
    box_viol = 0.0
    for j in eachindex(x)
        box_viol = max(
            box_viol, max(model.box_min[j] - x[j], 0.0), max(x[j] - model.box_max[j], 0.0)
        )
    end
    # stationarity: the box-projected norm of the original-unit Lagrangian
    # gradient with the effective multiplier estimates (one reverse pass
    # per constraint group).
    obj = model.objective
    obj === nothing && throw(ArgumentError("The model has no objective."))
    _, ∇f = NonconvexCore.value_gradient(obj, x)
    g = copy(∇f)
    comp_scaled = 0.0
    for (k, i) in enumerate(eq_rel)
        c̃ = use_eqvals ? eqvals[k] : _vecval(eq_fs[k](x))
        μ = (fscale / scales[k]) .* (y[k] .+ ρ .* w_eq[k] .* c̃)
        gJ = NonconvexCore.value_gradient(
            z -> dot(_vecval(model.eq_constraints.fs[i](z)), μ), x
        )[2]
        gJ === nothing || (g .+= gJ)
    end
    use_pbm = penalty in (:pbm, :mixed, :mixed_logdet)
    for (k, i) in enumerate(ineq_rel)
        g̃ = use_ineqvals ? ineqvals[k] : _vecval(ineq_fs[k](x))
        r = ρ * w_ineq[k]
        if use_pbm
            # PBM effective multiplier = the kernel's actual derivative:
            # u/(1 − r g / u) on the feasible branch g ≤ 0 (PHR on the
            # infeasible branch), matching the multiplier update. No
            # active-set pruning heuristic is needed: the derivative decays
            # quadratically on strictly feasible rows.
            r_eff = b_ineq === nothing ? r : b_ineq[k]
            μ̃ = similar(g̃)
            @inbounds for j in eachindex(g̃)
                if g̃[j] <= 0
                    μ̃[j] = _pbm_multiplier(λ[k][j], g̃[j], r_eff)
                else
                    μ̃[j] = max(0.0, λ[k][j] + r_eff * g̃[j])
                end
            end
        else
            μ̃ = _phr_multiplier(g̃, λ[k], r)
        end
        μ = (fscale / scales[neq + k]) .* μ̃
        comp_scaled = max(comp_scaled, maximum(abs.(μ̃ .* g̃)))
        gJ = NonconvexCore.value_gradient(
            z -> dot(_vecval(model.ineq_constraints.fs[i](z)), μ), x
        )[2]
        gJ === nothing || (g .+= gJ)
    end
    # cone residuals and stationarity contribution (extension hook). The
    # subproblem objective mixes the fscale-scaled objective f/fscale with
    # the UNSCALED semidefinite terms, so its stationarity
    # ∇f/fscale − DP(x)·Z = 0 lifts to the original problem as
    # ∇f − fscale·DP(x)·Z = 0: the sd contribution enters with the fscale
    # factor (the effective cone dual in original units is fscale·Z).
    sd_feas, sd_proj_resid, sd_comp, sd_gstat = _sd_kkt(
        model, sd_rel, x, Y, ρ; penalty=penalty
    )
    isempty(sd_gstat) || (g .+= fscale .* sd_gstat)
    if !isempty(sets_rel) && Msets !== nothing
        ws = w_sets === nothing ? ones(length(sets_rel)) : w_sets
        for (k, i) in enumerate(sets_rel)
            sc = set_scales === nothing ? nothing : set_scales[k]
            gJ = NonconvexCore.value_gradient(
                z -> _set_terms(model, i, ρ, z, Msets[k], penalty, sc, ws[k]), x
            )[2]
            gJ === nothing || (g .+= fscale .* gJ)
            set_comp = _set_complementarity(model, i, x, Msets[k], sc)
            comp_scaled = max(comp_scaled, set_comp)
        end
    end
    if kept_penalty
        # the built-in sub-solver folds kept constraints in as a smooth
        # quadratic penalty (hard_rho/2·‖c‖² in the RAW units of the kept
        # constraints) added to the fscale-scaled objective; multiplying the
        # subproblem stationarity by fscale lifts their effective multiplier
        # to fscale·hard_rho·(c or g⁺)
        for c in kept_eq.fs
            cv = _vecval(c(x))
            μ = (fscale * hard_rho) .* cv
            gJ = NonconvexCore.value_gradient(z -> dot(_vecval(c(z)), μ), x)[2]
            gJ === nothing || (g .+= gJ)
        end
        for c in kept_ineq.fs
            gv = max.(_vecval(c(x)), 0.0)
            μ = (fscale * hard_rho) .* gv
            gJ = NonconvexCore.value_gradient(z -> dot(_vecval(c(z)), μ), x)[2]
            gJ === nothing || (g .+= gJ)
        end
    end
    stat_raw = _projected_gnorm(g, x, model.box_min, model.box_max)
    stat_scaled = stat_raw / fscale
    # KKT success is only claimable when every constraint multiplier is
    # available (kept-hard constraints have no multiplier source here)
    stat_complete =
        isempty(kept_eq.fs) &&
        isempty(kept_ineq.fs) &&
        isempty(kept_sd_idx) &&
        isempty(kept_sets)
    return (
        feas_scaled=feas_scaled,
        feas_raw=feas_raw,
        hard_feas_raw=hard_feas_raw,
        box_viol=box_viol,
        stat_raw=stat_raw,
        stat_scaled=stat_scaled,
        comp_raw=fscale * comp_scaled,
        comp_scaled=comp_scaled,
        sd_feas=sd_feas,
        sd_proj_resid=sd_proj_resid,
        sd_comp=sd_comp,
        sd_comp_raw=fscale * sd_comp,
        sd_stat_raw=fscale * norm(sd_gstat, Inf),
        sd_stat_scaled=norm(sd_gstat, Inf),
        stat_complete=stat_complete,
    )
end

# ------------------------------------------------------------------
# Outer loop
# ------------------------------------------------------------------
# Anderson mixing on the equality multiplier fixed-point update: given the
# last `m` iterates yⱼ with residuals Rⱼ = G(yⱼ) − yⱼ (G the multiplier
# update map), pick the simplex weights θ (Σθⱼ = 1) minimizing the norm of
# the mixed residual ΣθⱼRⱼ and take y ← Σθⱼ(yⱼ + Rⱼ). Cheap (m × m), and
# typically halves the outer iteration count.
function _anderson_mix(history, y_new)
    m = length(history)
    m == 0 && return y_new
    Rs = [h[2] for h in history]
    Ys = [h[1] for h in history]
    m == 1 && return y_new
    R = Rs[end]
    # With θₘ = 1 − Σ_{j<m} θⱼ the mixed residual is R + Σ_{j<m} θⱼ (Rⱼ − R),
    # so the normal equations of min ‖ΣθⱼRⱼ‖² over the simplex are
    #   G θ = b,  Gᵢⱼ = ⟨Rᵢ − R, Rⱼ − R⟩,  bᵢ = −⟨Rᵢ − R, R⟩.
    A = [Rs[j] .- R for j in 1:(m - 1)]
    G = zeros(m - 1, m - 1)
    rhs = zeros(m - 1)
    for i in 1:(m - 1), j in 1:(m - 1)
        G[i, j] = dot(A[i], A[j])
    end
    for i in 1:(m - 1)
        rhs[i] = -dot(A[i], R)
    end
    θf = try
        clamp.(G \ rhs, -2.0, 2.0)
    catch
        # singular normal equations (e.g. identical residuals): keep the
        # unaccelerated update
        zeros(m - 1)
    end
    θ = ones(m) ./ m
    θ[1:(m - 1)] .= θf
    θ[m] = 1 - sum(θf)
    out = zeros(length(y_new))
    for j in 1:m
        out .+= θ[j] .* (Ys[j] .+ Rs[j])
    end
    return out
end

# Fallback for a rejected outer iterate: the previous trajectory point, or
# the run's initial point when the very first iteration fails (the trajectory
# is still empty then and `trajectory[end]` would throw a BoundsError).
# Raw (unscaled) violation norm of the relaxed constraints — the physical
# feasibility metric used to accept restoration points and to choose
# between the final main-phase iterate and the best restoration point
# (the restoration merit minimizes this, while the main phase's internal
# metric is the scaled violation). Includes relaxed semidefinite and
# function-in-set violations plus, when passed, the kept-hard constraints.
function _raw_violation(
    model,
    eq_rel,
    ineq_rel,
    sd_rel,
    x;
    kept_eq=(),
    kept_ineq=(),
    kept_sd_idx=Int[],
    sets_rel=Int[],
    set_scales=nothing,
)
    v = 0.0
    for i in eq_rel
        v = max(v, norm(_vecval(model.eq_constraints.fs[i](x)), Inf))
    end
    for i in ineq_rel
        v = max(v, norm(max.(_vecval(model.ineq_constraints.fs[i](x)), 0.0), Inf))
    end
    for i in sd_rel
        v = max(v, norm(_sd_violation(model, i, x), Inf))
    end
    for (k, i) in enumerate(sets_rel)
        sc = set_scales === nothing ? nothing : set_scales[k]
        v = max(v, norm(_set_violation(model, i, x, sc), Inf))
    end
    for c in kept_eq
        v = max(v, norm(_vecval(c(x)), Inf))
    end
    for c in kept_ineq
        v = max(v, norm(max.(_vecval(c(x)), 0.0), Inf))
    end
    for i in kept_sd_idx
        v = max(v, norm(_sd_violation(model, i, x), Inf))
    end
    return v
end

# Compatibility wrapper for the selection-based call (the hot paths pass
# the precomputed indices).
function _raw_violation(model, relaxed, x)
    eq_rel, ineq_rel, sd_rel, sets_rel, _ = _subproblem(model, relaxed, nothing)
    return _raw_violation(model, eq_rel, ineq_rel, sd_rel, x; sets_rel=sets_rel)
end

function _failed_iterate_fallback(trajectory, x_init)
    return isempty(trajectory) ? copy(x_init) : copy(trajectory[end][1])
end

# Restoration phase (Ipopt-style): solve a feasibility-only problem
# (squared violations of the relaxed constraints over the box) to recover a
# usable iterate after a blow-up, instead of just reverting.
function _restore_feasible(eq_fs, ineq_fs, model, relaxed, submodel0, x, prox=0.0)
    x̄ = copy(x)  # snapshot: the anchor must not drift with the solve
    eq_rel, ineq_rel, sd_rel, sets_rel, _ = _subproblem(model, relaxed, nothing)
    kept_sd_idx = [i for i in 1:length(model.sd_constraints.fs) if !(i in sd_rel)]
    # anchor widths: relative moves are measured against each variable's
    # box width (a raw Euclidean anchor would be dominated by the widest
    # block, e.g. displacements in [-1e3, 1e3] vs densities in [0, 1])
    wscale = map(
        (lo, hi) -> isfinite(lo) && isfinite(hi) && hi > lo ? hi - lo : 1.0,
        submodel0.box_min,
        submodel0.box_max,
    )
    objr = z -> begin
        # RAW constraint values (the physical feasibility metric, not the
        # solver's internal scaled one): pure summation so the objective
        # stays AD-differentiable for the inner quasi-Newton solve.
        v = 0.0
        for i in eq_rel
            v += sum(abs2, _vecval(model.eq_constraints.fs[i](z)))
        end
        for i in ineq_rel
            v += sum(abs2, max.(_vecval(model.ineq_constraints.fs[i](z)), 0.0))
        end
        for i in sd_rel
            v += sum(abs2, _sd_violation(model, i, z))
        end
        for i in sets_rel
            v += sum(abs2, _set_violation(model, i, z))
        end
        for c in submodel0.eq_constraints.fs
            v += sum(abs2, _vecval(c(z)))
        end
        for c in submodel0.ineq_constraints.fs
            v += sum(abs2, max.(_vecval(c(z)), 0.0))
        end
        for i in kept_sd_idx
            v += sum(abs2, _sd_violation(model, i, z))
        end
        # optional Rockafellar anchor: stay close to the pre-restoration
        # iterate (the violation merit alone can wander along its zero
        # manifold). Per-variable scaled pseudo-Huber (log-cosh) penalty:
        # f_i = w_i * log(cosh(Delta_i / w_i)) has gradient
        # tau * tanh(Delta_i / w_i) — magnitude < tau for EVERY variable,
        # saturating instead of growing linearly, with the transition
        # width scaled per variable by its box width (a raw Euclidean
        # anchor would be dominated by the widest block, e.g.
        # displacements in [-1e3, 1e3] vs densities in [0, 1]).
        if prox > 0
            Δ = clamp.((z .- x̄) ./ wscale, -50.0, 50.0)
            v += prox * sum(wscale .* log.(cosh.(Δ)))
        end
        return v
    end
    # Diagonal inverse premultiplier IN THE FORMULATION (not the solver):
    # d_i = sum_j (dF_j/dz_i)^2 over the stacked RAW merit F = [c; g^+] —
    # the diagonal of the least-squares Hessian J'J. The restoration
    # submodel is defined in the scaled variables z = Ds .* zhat with
    # Ds_i = 1/sqrt(max(d_i, eps)), so every column of J * diag(Ds) has
    # unit norm: the raw merit would otherwise be dominated by the most
    # sensitive blocks (e.g. the stiffness-column dominated displacement
    # block in SAND, whose J'J conditioning stalls an unscaled
    # first-order solve). The probe steps stay inside the box and
    # non-finite evaluations (a probe leaving a constraint's domain) are
    # skipped per column.
    nz = length(x)
    hfd = sqrt(eps(Float64)) .* (1 .+ abs.(x))
    dcol = zeros(nz)
    # RAW residual blocks of the restoration merit (kind, function): relaxed
    # and kept equalities, inequalities (positive part) and semidefinite
    # violations. The diagonal of J'J is assembled block by block: each
    # differentiable block uses one AD Jacobian evaluation instead of 2·n
    # constraint probes; blocks whose Jacobian is unavailable (non-AD or
    # out-of-domain at the probe) fall back to box-clipped central finite
    # differences for that block only.
    blocks = Tuple{Symbol,Any}[]
    for i in eq_rel
        push!(blocks, (:eq, model.eq_constraints.fs[i]))
    end
    for i in ineq_rel
        push!(blocks, (:ineq, model.ineq_constraints.fs[i]))
    end
    for i in sd_rel
        push!(blocks, (:sd, z -> _sd_violation(model, i, z)))
    end
    for i in sets_rel
        push!(blocks, (:sd, z -> _set_violation(model, i, z)))
    end
    for c in submodel0.eq_constraints.fs
        push!(blocks, (:eq, c))
    end
    for c in submodel0.ineq_constraints.fs
        push!(blocks, (:ineq, c))
    end
    for i in kept_sd_idx
        push!(blocks, (:sd, z -> _sd_violation(model, i, z)))
    end
    for (kind, f) in blocks
        vals = nothing
        J = try
            y, Jv = NonconvexCore.value_jacobian(f, x)
            vals = kind === :ineq ? _vecval(y) : nothing
            Jm = Jv isa AbstractMatrix ? Jv : Matrix(Jv)
            if kind === :ineq && length(vals) == size(Jm, 1)
                active = vals .> 0
                Jm = Jm[active, :]
            end
            Jm
        catch
            nothing
        end
        jfinite =
            J !== nothing &&
            (J isa SparseMatrixCSC ? all(isfinite, nonzeros(J)) : all(isfinite, J))
        if jfinite && size(J, 2) == nz
            if J isa SparseMatrixCSC
                valsJ = nonzeros(J)
                @inbounds for j in 1:nz
                    ss = 0.0
                    for k in nzrange(J, j)
                        v = valsJ[k]
                        ss += v * v
                    end
                    dcol[j] += ss
                end
            else
                @inbounds for j in 1:nz
                    ss = 0.0
                    for r in axes(J, 1)
                        v = J[r, j]
                        ss += v * v
                    end
                    dcol[j] += ss
                end
            end
        else
            # finite-difference fallback for this block only (reuse the
            # perturbation buffers across coordinates)
            zp = copy(x)
            zm = copy(x)
            for i in 1:nz
                step_f = min(hfd[i], max(submodel0.box_max[i] - x[i], 0.0))
                step_b = min(hfd[i], max(x[i] - submodel0.box_min[i], 0.0))
                den = step_f + step_b
                den > 0 || continue
                zp .= x
                zm .= x
                zp[i] = x[i] + step_f
                zm[i] = x[i] - step_b
                rp = try
                    _vecval(f(zp))
                catch
                    nothing
                end
                rm = try
                    _vecval(f(zm))
                catch
                    nothing
                end
                (rp === nothing || rm === nothing) && continue
                length(rp) == length(rm) || continue
                if kind === :ineq
                    rp = max.(rp, 0.0)
                    rm = max.(rm, 0.0)
                end
                bad = false
                ss = 0.0
                @inbounds for k in eachindex(rp)
                    a = rp[k]
                    b = rm[k]
                    if !(isfinite(a) && isfinite(b))
                        bad = true
                        break
                    end
                    t = (a - b) / den
                    ss += t * t
                end
                bad || (dcol[i] += ss)
            end
        end
    end
    Ds = 1 ./ sqrt.(max.(dcol, 1e-12))
    rm = VecModel(
        Objective(zhat -> objr(Ds .* zhat)),
        VectorOfFunctions(NonconvexCore.EqConstraint[]),
        VectorOfFunctions(NonconvexCore.IneqConstraint[]),
        VectorOfFunctions(NonconvexCore.SDConstraint[]),
        submodel0.box_min ./ Ds,
        submodel0.box_max ./ Ds,
        submodel0.init ./ Ds,
        submodel0.integer,
    )
    r = optimize(
        rm,
        QuasiNewtonAlg(
            LBFGSApprox(50; H0=IdentityPreconditioner());
            max_iter=2000,
            tol=1e-10,
            globalization=:trustregion,
        ),
        x ./ Ds,
    )
    return Ds .* copy(r.minimizer)
end

# Two-way penalty decrease (Curtis-Gould-Jiang-Robinson): once feasibility
# is attained with an escalated penalty, back rho down toward rho_init so
# the subproblems stay well conditioned. The no-op case (feasibility
# reached without an escalated penalty, or the two-way update disabled)
# returns rho unchanged.
function _two_way_step(ρ, options, two_way, vnorm, η)
    if two_way && vnorm <= η && ρ > options.rho_init
        return max(ρ / options.rho_decr, options.rho_init)
    end
    return ρ
end

# Broyden secant correction on the equality multiplier map (Birgin-Martinez
# "Improving ultimate convergence" device): C is the inverse secant model of
# the Jacobian of the residual map c(x(y)). It starts as -I (so the first
# corrected step reproduces the plain ascent y + r) and is refined with the
# good-Broyden inverse update (Sherman-Morrison) from the secant pairs
# (dy, dr) of the multiplier map. The corrected step y - C*r replaces the
# plain ascent, safeguarded: the model step must not exceed twice the plain
# step's norm, and degenerate denominators leave C unchanged.
function _dual_secant_init!(bdual::Ref{Any}, m::Int)
    bdual[] = -Matrix{Float64}(I, m, m)
    return bdual
end

function _dual_secant_update!(C, Δy, Δc)
    dydy = dot(Δy, Δy)
    dydy > 0 || return C
    Cdc = C * Δc
    den = dot(Δy, Cdc)
    abs(den) > 1e-12 * norm(Δy) * norm(Cdc) || return C
    # good Broyden inverse update (Sherman-Morrison):
    #   C += (Δy - C Δc)(Δy'C)/(Δy'CΔc)
    u = (Δy .- Cdc) ./ den
    v = C' * Δy
    C .+= u .* v'
    return C
end

# Feasibility-driven penalty update on a bad step: escalate the most
# violated constraint groups (selective weights, when enabled) or the
# global penalty when no single group stands out.
# Feasibility-driven penalty update on a bad step: escalate the most
# violated constraint groups (selective weights, when enabled) or the
# global penalty when no single group stands out. The per-group weight cap
# is derived from the CURRENT penalty (`rho_max / ρ`), so the effective
# group penalty `ρ·w` never exceeds `rho_max`.
function _escalate_penalty!(
    ρ,
    η,
    ω,
    w_eq,
    w_ineq,
    w_sets,
    w_max,
    options,
    eq_rel,
    ineq_rel,
    sets_rel,
    eq_fs,
    ineq_fs,
    model,
    set_scales,
    x,
)
    bumped = false
    if options.selective
        for k in eachindex(eq_rel)
            vk = norm(_vecval(eq_fs[k](x)), Inf)
            if vk > η && w_eq[k] < w_max
                w_eq[k] = min(w_eq[k] * options.rho_incr, w_max)
                bumped = true
            end
        end
        for k in eachindex(ineq_rel)
            vk = norm(max.(_vecval(ineq_fs[k](x)), 0.0), Inf)
            if vk > η && w_ineq[k] < w_max
                w_ineq[k] = min(w_ineq[k] * options.rho_incr, w_max)
                bumped = true
            end
        end
        for (k, i) in enumerate(sets_rel)
            vk = norm(_set_violation(model, i, x, set_scales[k]), Inf)
            if vk > η && w_sets[k] < w_max
                w_sets[k] = min(w_sets[k] * options.rho_incr, w_max)
                bumped = true
            end
        end
    end
    if !bumped
        ρ = min(options.rho_max, ρ * options.rho_incr)
        if options.outer_schedule === :bm
            η = max(options.eta0 / ρ, options.ctol)
            ω = max(1 / ρ, sqrt(eps(Float64)))
        else
            # the gentler pre-0.2.10 exponents ρ^-0.9 (η) and ρ^-0.1 (ω)
            η = max(options.eta0 / ρ^0.9, options.ctol)
            ω = max(1 / ρ^0.1, sqrt(eps(Float64)))
        end
        # re-cap the selective weights at the new penalty so the effective
        # group penalty ρ·w never exceeds rho_max
        w_cap = Float64(options.rho_max) / ρ
        for k in eachindex(w_eq)
            w_eq[k] = min(w_eq[k], w_cap)
        end
        for k in eachindex(w_ineq)
            w_ineq[k] = min(w_ineq[k], w_cap)
        end
        for k in eachindex(w_sets)
            w_sets[k] = min(w_sets[k], w_cap)
        end
    end
    return ρ, η, ω
end

# Objective/violation filter acceptance test (Fletcher-Leyffer with
# Ipopt-style margins): a trial (fs, φ) — the scaled objective f/fscale and
# the scaled violation norm, both frozen metrics of the current solve — is
# accepted unless some previous entry dominates it. The objective margin is
# additive and violation-scaled (γ·max(φⱼ, φ_floor)), so negative objectives
# and large objective offsets cannot reverse the logic; the violation margin
# is multiplicative (1 − γ)·φⱼ on the nonnegative violation.
function _filter_accepts(fs, φ, filter_f, filter_v; γ=1e-4, φ_floor=1e-12)
    for i in eachindex(filter_f)
        if !(
            fs <= filter_f[i] - γ * max(filter_v[i], φ_floor) || φ <= filter_v[i] * (1 - γ)
        )
            return false
        end
    end
    return true
end

function optimize!(workspace::AugLagWorkspace)
    @unpack model, x0, options, sub_alg = workspace
    @unpack relaxed, penalty, max_iter, ctol, eta0, omega0 = options
    @unpack lsq_multipliers, scaling, keep_all, sub_options, memory = options
    @unpack elastic, elastic_mu, elastic_bound, warm_continue = options
    @unpack qn_outer_reset = options
    auto_weights = options.auto_weights
    scale_mode = options.scale_mode
    @unpack filter, stall_retry, selective, safeguard, two_way = options
    anderson_ineq = options.anderson_ineq
    anderson_depth = options.anderson_depth
    multiplier_relax = options.multiplier_relax
    spectral_rho = options.spectral_rho
    dual_secant = options.dual_secant
    watchdog = options.watchdog
    watchdog_tau = Float64(options.watchdog_tau)
    watchdog_tol = Float64(options.watchdog_tol)
    levenberg = options.levenberg
    @unpack h0, sub_tol_schedule = options
    hard_rho = Float64(options.hard_rho)
    sub_tol_rel = Float64(options.sub_tol_rel)
    first_sub_tol =
        options.first_sub_tol === nothing ? nothing : Float64(options.first_sub_tol)
    first_sub_iters = options.first_sub_iters
    max_time = Float64(options.max_time)
    on_iteration = options.on_iteration
    analytical_gradient = options.analytical_gradient
    stop_kkt = options.stop_kkt
    kkt_tol = Float64(options.kkt_tol)
    inexact_cg = options.inexact_cg
    outer_schedule = options.outer_schedule
    @unpack two_level, two_level_iters, two_level_tau = options
    @unpack box_barrier_scale = options
    restore = options.restore
    restore_stall = options.restore_stall
    restore_tol = Float64(options.restore_tol)
    restore_tol_mode = options.restore_tol_mode
    restore_prox = Float64(options.restore_prox)
    pbm_adaptive = options.pbm_adaptive
    prox = Float64(options.prox)
    # automatic box-barrier selection by subproblem order: on with the
    # exact-Hessian (`newton`) subproblems, off with the first-order
    # quasi-Newton subproblems (measured 5.3x faster / harmful resp.)
    box_barrier = if options.box_barrier === missing
        options.curvature === :newton
    else
        options.box_barrier
    end
    obj = model.objective
    obj === nothing && throw(ArgumentError("The model has no objective."))
    ρ = Float64(options.rho_init)
    x = copy(x0)
    # Warm continuation restarts from the previous final iterate so the
    # constraint scales and multipliers are computed at the carried-over
    # design rather than the original x0.
    if warm_continue && workspace.state !== nothing && workspace.state.n == length(x)
        x = copy(workspace.state.x)
    end
    # The starting point of this run, for the first-iteration failure fallback.
    x_init = copy(x)
    eq_rel, ineq_rel, sd_rel, sets_rel, submodel0 = _subproblem(
        model, relaxed, options.weights
    )
    # Objective scale: minimize f/s_f so the AL objective terms are O(1).
    # (The PBM barrier parameters are calibrated to the unscaled objective,
    # so only the classical quadratic mode scales f.)
    fscale = 1.0
    if scaling && penalty === :quadratic
        f0 = obj(x)
        fscale = max(1.0, abs(f0))
    end
    scaled_obj = fscale == 1.0 ? obj : (x -> obj(x) / fscale)
    y, λ = _init_multipliers(model, relaxed, x)
    if scaling
        eq_fs, ineq_fs, scales = _scaled_problem(model, relaxed, x, scale_mode)
    else
        eq_fs = [model.eq_constraints.fs[i] for i in eq_rel]
        ineq_fs = [model.ineq_constraints.fs[i] for i in ineq_rel]
        scales = ones(length(eq_rel) + length(ineq_rel))
    end
    if options.auto_rho_init
        # calibrate ρ so the penalty gradient balances the objective gradient
        # at x0 (on the scaled constraints and scaled objective): avoids the
        # escalation waste of a too-small rho_init (measured: ~130 outer
        # iterations on AC-OPF).
        _, ∇f = NonconvexCore.value_gradient(scaled_obj, x)
        ∇f === nothing && (∇f = zeros(length(x)))
        viol0 = 0.0
        for c in eq_fs
            viol0 = max(viol0, norm(_vecval(c(x)), Inf))
        end
        for c in ineq_fs
            viol0 = max(viol0, norm(max.(_vecval(c(x)), 0.0), Inf))
        end
        ρ = clamp(norm(∇f) / max(viol0, 1e-8), 1.0, 1e6)
    end
    # Internal per-group penalty weights (selective bumps modify these; the
    # user-provided weights are the initial values). The convention is one
    # entry per relaxed group in the order [eq; ineq; sets], copied and
    # validated by _group_weights so the options are never mutated/aliased.
    w_eq, w_ineq, w_sets = _group_weights(
        options.weights, length(eq_fs), length(ineq_fs), length(sets_rel)
    )
    n = length(x)
    m_eq = sum(c -> length(_vecval(c(x))), eq_fs; init=0)
    use_elastic = elastic && m_eq > 0
    # KKT completion is claimable for the quadratic and C² PBM/mixed kernels
    # with every classical constraint relaxed (the PBM effective dual is its
    # derivative); function-in-set constraints, the logdet cone barriers,
    # kept-hard constraints and the elastic mode remain feasibility-only
    # (their combined set dual residual is not part of the certified gate).
    kkt_capable = penalty in (:quadratic, :pbm, :mixed) && !use_elastic && isempty(sets_rel)
    # Warm continuation: reuse the previous run's multipliers (rescaled to
    # the new constraint and objective scales), per-group penalty weights
    # and quasi-Newton curvature when the structure AND the algorithm
    # configuration (penalty mode, curvature, base operator) match. ρ, η, ω,
    # the filter and the Anderson history are re-initialized from the new
    # options.
    warm = warm_continue && workspace.state !== nothing
    # PSD multiplier buffers (warm-continued below when the structure
    # matches); initialized before the warm block so the reuse check can
    # compare against the fresh structure
    Y = _sd_init(model, sd_rel, ρ)
    if warm
        st = workspace.state
        (
            st.n == n &&
            st.m_eq == m_eq &&
            st.neq == length(eq_fs) &&
            st.nineq == length(ineq_fs) &&
            st.elastic == use_elastic &&
            st.eq_rel == eq_rel &&
            st.ineq_rel == ineq_rel &&
            st.sd_rel == sd_rel &&
            (!hasproperty(st, :sets_rel) || st.sets_rel == sets_rel) &&
            (!hasproperty(st, :nsets) || st.nsets == length(sets_rel)) &&
            all(length(st.y[k]) == length(y[k]) for k in eachindex(y)) &&
            all(length(st.λ[k]) == length(λ[k]) for k in eachindex(λ)) &&
            hasproperty(st, :penalty) &&
            st.penalty === penalty &&
            (!hasproperty(st, :curvature) || st.curvature == options.curvature) &&
            (!hasproperty(st, :h0) || st.h0 == h0)
        ) || (warm = false)
    end
    if warm
        st = workspace.state
        # Multipliers are stored in the scaled-objective / scaled-constraint
        # units (μ_orig = fscale·y/scales), so the carried estimates rescale
        # by scales_new/scales_old · fscale_old/fscale_new. The PSD duals
        # live on the unscaled-objective side of the mixed objective and
        # rescale by fscale_old/fscale_new alone.
        fs_ratio = hasproperty(st, :fscale) ? st.fscale / fscale : 1.0
        for k in eachindex(eq_rel)
            y[k] = st.y[k] .* (scales[k] / st.scales[k]) .* fs_ratio
        end
        for k in eachindex(ineq_rel)
            λ[k] =
                st.λ[k] .* (scales[length(eq_rel) + k] / st.scales[length(eq_rel) + k]) .*
                fs_ratio
        end
        if options.weights === nothing
            # reuse the stored selective weights only when the user did not
            # supply new ones for this solve
            w_eq .= st.w_eq
            w_ineq .= st.w_ineq
            if hasproperty(st, :w_sets) && length(st.w_sets) == length(w_sets)
                w_sets .= st.w_sets
            end
        end
        # warm-continue the PSD multipliers when the block structure
        # matches (same count and dimensions)
        warm_Y = hasproperty(st, :Y) ? st.Y : nothing
        if warm_Y isa AbstractVector &&
            Y isa AbstractVector &&
            length(warm_Y) == length(Y) &&
            all(size(a) == size(b) for (a, b) in zip(warm_Y, Y))
            Y = [copy(a) .* fs_ratio for a in warm_Y]
        end
    else
        if penalty in (:pbm, :mixed, :mixed_logdet)
            # the C² PBM kernel is inactive for u = 0; initialize the
            # feasible-side multipliers positive
            for k in eachindex(λ)
                λ[k] .= 1.0
            end
        end
        if lsq_multipliers && !isempty(eq_rel)
            y = _lsq_multipliers_scaled(scaled_obj, eq_fs, x)
        end
    end
    # Per-group PBM effective penalty coefficients (in adaptive mode the
    # effective penalty tracks the complementarity of the implied duals
    # instead of the global penalty); initialized after the warm weight
    # reuse so the first barrier uses the active weights.
    b_ineq = Float64[ρ * w_ineq[k] for k in eachindex(w_ineq)]
    # Multiplier buffers of the relaxed function-in-set constraints
    # (y_eq, λ_ineq, Y_psd per constraint) and their Anderson histories.
    Msets = [_set_init_multipliers(model, i, ρ) for i in sets_rel]
    set_and_hist = [
        (
            Tuple{Vector{Float64},Vector{Float64}}[],
            Tuple{Vector{Float64},Vector{Float64}}[],
        ) for _ in sets_rel
    ]
    # Set-constraint component scales (with scaling on, per scale_mode;
    # otherwise unit scales).
    set_scales = if options.scaling
        [_set_scales(model, i, x, scale_mode) for i in sets_rel]
    else
        [
            fill(1.0, length(NonconvexCore.components(model.set_constraints.fs[i].set))) for i in sets_rel
        ]
    end
    if auto_weights
        _, ∇f0 = NonconvexCore.value_gradient(obj, x)
        ∇f0 === nothing && (∇f0 = zeros(length(x)))
        gscale = max(norm(∇f0), 1e-8)
        w_eq = [_auto_weight(c, x, gscale) for c in eq_fs]
        w_ineq = [_auto_weight(c, x, gscale) for c in ineq_fs]
        w_sets = [
            _auto_weight_set(model, i, x, set_scales[k], gscale) for
            (k, i) in enumerate(sets_rel)
        ]
    end
    η = max(eta0, ctol)
    ω = max(omega0, 1 / ρ^0.1)
    trajectory = Tuple{typeof(x),Real,Real}[]
    fx = obj(x)
    vprev = Inf
    vnorm = Inf
    and_history = Tuple{Vector{Float64},Vector{Float64}}[]
    # the AL objective ref for the finite-difference-gradient curvature
    # (updated each outer iteration once the subproblem is built)
    al_obj_ref = Ref{Any}(nothing)
    and_ineq_history = Tuple{Vector{Float64},Vector{Float64}}[]
    # spectral-penalty history: the flat constraint values and multipliers
    # of the previous good step (the Barzilai-Borwein estimate uses the
    # last two iterates of the dual map).
    cflat_prev = nothing
    yflat_prev = nothing
    # Broyden dual-secant state (equality multiplier map)
    bdual = Ref{Any}(nothing)
    ysec_prev = nothing
    csec_prev = nothing
    # termination bookkeeping: explicit reasons for the final status
    infeasible_flag = false   # first-order stationarity of the violation measure
    user_stopped = false
    max_time_hit = false
    kkt_flag = false
    feas_flag = false
    last_inner_ok = true
    ρ_history = Float64[]
    # The built-in quasi-Newton solver handles only box-constrained
    # subproblems: kept (non-relaxed) constraints are folded into its
    # objective as a smooth quadratic penalty with weight hard_rho (the
    # ALM-for-relaxed / penalty-for-kept split). External sub-solvers
    # receive the kept constraints natively instead.
    use_hard_penalty =
        sub_alg === nothing &&
        (!isempty(submodel0.eq_constraints.fs) || !isempty(submodel0.ineq_constraints.fs))
    # original indices of the kept-hard constraints (residual evaluation
    # through the extension hook and the JuMP Hessian kept-penalty terms)
    kept_sd_idx = [i for i in 1:length(model.sd_constraints.fs) if !(i in sd_rel)]
    kept_eq_idx = [i for i in 1:length(model.eq_constraints.fs) if !(i in eq_rel)]
    kept_ineq_idx = [i for i in 1:length(model.ineq_constraints.fs) if !(i in ineq_rel)]
    # Ipopt-style restoration accounting: window of recent violation values
    # (for the stall trigger) and the number of restorations already
    # performed this solve.
    vhist = Float64[]
    n_restores = 0
    # Best restoration point: the main phase is not feasibility-preserving,
    # so a restoration point can be strictly more feasible than the final
    # main-phase iterate — track it and report it if so (opt-in behavior).
    x_rest = nothing
    fx_rest = 0.0
    vraw_rest = Inf
    # Fletcher-Leyffer filter for the outer globalization: a step is
    # accepted unless a previous iterate dominates it in both the AL merit
    # and the violation.
    filter_f = Float64[]
    filter_v = Float64[]
    # Nonmonotone watchdog reference (Birgin–Martínez style): a recursive
    # mean of the accepted AL merits; a step passing the filter must also
    # stay below this reference when `watchdog` is on.
    watchdog_fbar = Inf
    # Built-in quasi-Newton subsolver state: created once per solve with
    # `reset = false` so the L-BFGS curvature of the previous subproblem
    # warm-starts the next one; reset whenever the penalty changes scale.
    qn_base_maxiter = 800
    qn_tol_override = nothing
    qn_globalization = :trustregion
    qn_reset = false
    qn_nonmonotone = false
    qn_soc = false
    qn_approx = nothing
    # The built-in quasi-Newton subproblem options (parsed unconditionally
    # so the loop sites are well-typed for JET; used only when
    # sub_alg === nothing — external sub-solver options are not named
    # tuples and keep the defaults).
    qn_opts_is_nt = sub_options === nothing || sub_options isa NamedTuple
    # NB: the built-in default must NOT carry a `tol` key — an explicit
    # sub_options.tol is a user override that wins over the schedule; when
    # no sub_options are given the adaptive schedule (sub_tol_schedule +
    # first_sub_tol) governs the inner tolerance.
    qn_opts = if sub_options === nothing
        (; max_iter=800, globalization=:trustregion)
    else
        sub_options
    end
    qn_base_maxiter = qn_opts_is_nt ? get(qn_opts, :max_iter, 800) : 800
    qn_tol_override = qn_opts_is_nt ? get(qn_opts, :tol, nothing) : nothing
    qn_globalization =
        qn_opts_is_nt ? get(qn_opts, :globalization, :trustregion) : :trustregion
    qn_reset = qn_opts_is_nt ? get(qn_opts, :reset, false) : false
    qn_nonmonotone = qn_opts_is_nt ? get(qn_opts, :nonmonotone, false) : false
    qn_soc = qn_opts_is_nt ? get(qn_opts, :soc, false) : false
    qn_projected_stop = qn_opts_is_nt ? get(qn_opts, :projected_stop, true) : true
    qn_cg_maxiter = qn_opts_is_nt ? get(qn_opts, :cg_maxiter, nothing) : nothing
    qn_precond = qn_opts_is_nt ? get(qn_opts, :precond, false) : false
    split_ρ = Ref{Float64}(ρ)
    if sub_alg === nothing
        # The base operator of the L-BFGS recursion is the *direct*
        # Hessian approximation H0 (solve! applies H0⁻¹): the AL penalty
        # Hessian scales like ρ (unit-scaled constraints), so the base
        # inverse is 1/(1+ρ), i.e. the diagonal entries are 1+ρ. The
        # split-secant penalty model uses the same convention below.
        h0_op = if h0 === :penalty
            DiagonalPreconditioner(fill(1 + ρ, n + (use_elastic ? m_eq : 0)))
        elseif h0 === :identity
            IdentityPreconditioner()
        else
            throw(ArgumentError("h0 must be :penalty or :identity"))
        end
        # the JuMP evaluator behind a JuMP-converted objective, for the
        # exact-Jacobian hybrid terms
        je_hybrid =
            options.curvature === :hybrid ? _jump_evaluator(model.objective) : nothing
        # per-group second-order flags for the hybrid terms (label-gated)
        so_eq, so_ineq = _second_order_flags(options.second_order, model, eq_rel, ineq_rel)
        qn_approx = if warm && workspace.state.approx !== nothing
            st_approx = workspace.state.approx
            if st_approx isa CompositeHessianApprox
                # keep the warm-started quasi-Newton history but rebuild
                # the exact terms with this run's penalty state
                CompositeHessianApprox(
                    st_approx.qn,
                    x -> _hybrid_terms(
                        x,
                        model,
                        eq_rel,
                        ineq_rel,
                        eq_fs,
                        ineq_fs,
                        w_eq,
                        w_ineq,
                        ρ,
                        je_hybrid,
                        scales,
                        so_eq,
                        so_ineq,
                        y,
                        λ,
                    ),
                )
            elseif st_approx isa SplitSecantApprox
                SplitSecantApprox(
                    st_approx.qn_rem,
                    st_approx.qn_pen,
                    _penalty_gradient(eq_fs, ineq_fs, w_eq, w_ineq, split_ρ, λ),
                )
            elseif st_approx isa FDGradHessianApprox
                # the FD-gradient model captures the previous solve's AL
                # objective ref; rebuild it for this call (it has no warm
                # history to carry)
                FDGradHessianApprox(z -> NonconvexCore.value_gradient(al_obj_ref[], z)[2])
            else
                # reuse the carried curvature but refresh a penalty-scaled
                # base diagonal for this solve's initial ρ (and memory)
                _refresh_base_scaling!(st_approx, memory, ρ)
            end
        elseif options.curvature === :sr1
            LimitedMemorySR1Approx(memory; H0=h0_op)
        elseif options.curvature === :hybrid
            penalty === :quadratic || throw(
                ArgumentError("curvature = :hybrid requires penalty = :quadratic")
            )
            use_elastic && throw(
                ArgumentError("curvature = :hybrid does not support the elastic mode"),
            )
            # the exact Gauss-Newton terms already carry the penalty scale,
            # so the remainder model starts from the identity
            base_qn = LBFGSApprox(memory; H0=IdentityPreconditioner())
            CompositeHessianApprox(
                base_qn,
                x -> _hybrid_terms(
                    x,
                    model,
                    eq_rel,
                    ineq_rel,
                    eq_fs,
                    ineq_fs,
                    w_eq,
                    w_ineq,
                    ρ,
                    je_hybrid,
                    scales,
                    so_eq,
                    so_ineq,
                    y,
                    λ,
                ),
            )
        elseif options.curvature === :split
            penalty === :quadratic ||
                throw(ArgumentError("curvature = :split requires penalty = :quadratic"))
            use_elastic && throw(
                ArgumentError("curvature = :split does not support the elastic mode"),
            )
            # split-secant: the penalty part phi and the remainder psi get
            # separate L-BFGS histories (structured secant from gradient
            # differences alone - no exact Hessians), and the penalty
            # model's inverse is the CG preconditioner
            base_rem = LBFGSApprox(memory; H0=IdentityPreconditioner())
            base_pen = LBFGSApprox(memory; H0=DiagonalPreconditioner(fill(max(ρ, 1.0), n)))
            SplitSecantApprox(
                base_rem,
                base_pen,
                _penalty_gradient(eq_fs, ineq_fs, w_eq, w_ineq, split_ρ, λ),
            )
        elseif options.curvature === :fdgrad
            penalty === :quadratic || throw(
                ArgumentError("curvature = :fdgrad requires penalty = :quadratic")
            )
            use_elastic && throw(
                ArgumentError("curvature = :fdgrad does not support the elastic mode"),
            )
            # inexact Newton from one-sided finite differences of the
            # Zygote-computed AL gradient (one extra gradient evaluation
            # per Hessian-vector product); pair with a small cg_maxiter
            FDGradHessianApprox(z -> NonconvexCore.value_gradient(al_obj_ref[], z)[2])
        else
            LBFGSApprox(memory; H0=h0_op)
        end
    end
    # Exact-Hessian subproblem solves for JuMP-converted models (opt-in):
    # the AL objective's Hessian comes from the MathOptInterface evaluator
    # for JuMP-converted models and from AD otherwise.
    ρref = Ref(ρ)
    jump_newton_active = false
    if options.curvature === :newton
        penalty === :quadratic ||
            throw(ArgumentError("newton requires penalty = :quadratic"))
        isempty(sd_rel) ||
            throw(ArgumentError("newton does not support semidefinite constraints"))
        use_elastic && throw(ArgumentError("newton does not support the elastic mode"))
        qn_globalization = :trustregion
        je = _jump_evaluator(model.objective)
        qn_approx = if je !== nothing
            # JuMP-converted: exact evaluator Hessians with the
            # stale-Cholesky-preconditioned Steihaug CG.
            jump_newton_active = true
            JumpNewtonTRApprox(
                x -> begin
                    irows_all, erows_all = _jump_rows(je, model, x)
                    ineq_rows = [irows_all[i] for i in ineq_rel]
                    eq_rows = [erows_all[i] for i in eq_rel]
                    kept_terms = _jump_kept_terms(
                        model,
                        je,
                        x,
                        irows_all,
                        erows_all,
                        Float64(hard_rho),
                        kept_eq_idx,
                        kept_ineq_idx,
                    )
                    H = _jump_al_hessian(
                        je,
                        x,
                        eq_fs,
                        ineq_fs,
                        scales,
                        y,
                        λ,
                        w_eq,
                        w_ineq,
                        ρref,
                        fscale,
                        box_barrier ? submodel0.box_min : nothing,
                        box_barrier ? submodel0.box_max : nothing,
                        μref,
                        δbar;
                        ineq_rows=ineq_rows,
                        eq_rows=eq_rows,
                        kept_terms=kept_terms,
                    )
                    # the prox term adds τI to the subproblem Hessian
                    prox > 0 && (H[diagind(H)] .+= prox)
                    H
                end,
            )
        else
            # other models: exact Hessians through AD (value_hessian)
            NewtonTRApprox()
        end
    end
    if two_level
        sub_alg === nothing ||
            throw(ArgumentError("two_level requires the built-in sub-solver (AugLagAlg())"))
        isempty(sd_rel) && throw(
            ArgumentError(
                "two_level requires relaxed semidefinite constraints " *
                "(RelaxConstraintSelection(sd = true))",
            ),
        )
    end
    if box_barrier && use_elastic
        throw(ArgumentError("box_barrier does not support the elastic mode"))
    end
    # Exact second-order plain subproblems for JuMP-converted models with
    # the Ipopt sub-solver: the subproblem Lagrangian Hessian is the AL
    # objective's Hessian assembled from the MathOptInterface evaluator
    # (nested AD through the JuMP functions is not supported). Requires the
    # quadratic penalty, no elastic mode, no semidefinite block, every
    # constraint block to belong to one evaluator, and none kept hard in the
    # subproblem.
    je_plain = nothing
    if penalty === :quadratic &&
        !use_elastic &&
        isempty(sd_rel) &&
        sub_alg !== nothing &&
        nameof(typeof(sub_alg)) === :IpoptAlg
        je = _jump_evaluator(model.objective)
        if je !== nothing &&
            all(i -> i in eq_rel, 1:length(model.eq_constraints.fs)) &&
            all(i -> i in ineq_rel, 1:length(model.ineq_constraints.fs)) &&
            all(_is_jump_block(model.eq_constraints.fs[i], je) for i in eq_rel) &&
            all(_is_jump_block(model.ineq_constraints.fs[i], je) for i in ineq_rel)
            je_plain = je
        end
    end
    δbar = 1e-4
    μref = Ref(0.0)
    if box_barrier
        # bound-push (Ipopt's bound_push): start strictly inside the finite
        # bounds by the barrier thickness, so the first subproblem sees the
        # log branch of the barrier rather than the quadratic extension. For
        # narrow boxes the push is capped at a quarter of the box width so
        # the start never leaves the box.
        for i in 1:n
            lo, hi = submodel0.box_min[i], submodel0.box_max[i]
            if isfinite(lo) && isfinite(hi)
                d = min(δbar, 0.25 * (hi - lo))
                x[i] = clamp(x[i], lo + d, hi - d)
            else
                isfinite(lo) && (x[i] = max(x[i], lo + δbar))
                isfinite(hi) && (x[i] = min(x[i], hi - δbar))
            end
        end
        μref[] = Float64(box_barrier_scale)
    end
    t0 = time()
    # State snapshot for the KKT residuals: initialized before the loop so a
    # zero-iteration run still has a defined snapshot.
    y_snap = [copy(v) for v in y]
    λ_snap = [copy(v) for v in λ]
    Y_snap = Y === nothing ? nothing : [copy(m) for m in Y]
    Msets_snap = deepcopy(Msets)
    ρ_snap = ρ
    b_ineq_snap = copy(b_ineq)
    eqvals_acc = nothing
    ineqvals_acc = nothing
    last_kkt = nothing
    last_kkt_x = nothing
    # Restoration helper: solve the feasibility-only problem from the
    # current iterate, validate the result and return
    # (ok, x_restored, v_scaled, f, v_raw) so callers can commit it and
    # track the best restoration point for reporting.
    function _run_restore(xanchor)
        xr = _restore_feasible(
            eq_fs, ineq_fs, model, relaxed, submodel0, copy(xanchor), restore_prox
        )
        vr = norm(
            _scaled_violation(eq_fs, ineq_fs, sd_rel, sets_rel, model, xr, set_scales), Inf
        )
        fr = obj(xr)
        ok = isfinite(vr) && isfinite(fr) && all(isfinite, xr)
        vraw = if ok
            _raw_violation(
                model,
                eq_rel,
                ineq_rel,
                sd_rel,
                xr;
                kept_eq=submodel0.eq_constraints.fs,
                kept_ineq=submodel0.ineq_constraints.fs,
                kept_sd_idx=kept_sd_idx,
                sets_rel=sets_rel,
                set_scales=set_scales,
            )
        else
            Inf
        end
        return ok, xr, vr, fr, vraw
    end
    for iter in 1:max_iter
        # Wall-clock budget: no new subproblem is started once the budget
        # is exhausted (the elapsed check is per outer iteration).
        if time() - t0 > max_time
            max_time_hit = true
            break
        end
        # Pre-update snapshot of the multiplier/penalty state that defines
        # this iteration's subproblem: the effective multipliers of the KKT
        # residuals are computed against this state, never against the
        # post-update values (which already include the ρw·c̃ increment).
        y_snap = [copy(v) for v in y]
        λ_snap = [copy(v) for v in λ]
        Y_snap = Y === nothing ? nothing : [copy(m) for m in Y]
        Msets_snap = deepcopy(Msets)
        ρ_snap = ρ
        b_ineq_snap = copy(b_ineq)
        # Subproblem tolerance: fixed, adaptive (tied to the outer
        # feasibility target η), relative to the current violation, or an
        # explicit sub_options.tol override (previously silently ignored for
        # the built-in QN).
        sub_tol = _sub_tol_value(sub_tol_schedule, qn_tol_override, η, vprev, sub_tol_rel)
        # Optional first-subproblems tightening: the first inner solves
        # select the local basin the whole solve follows (measured on the
        # TopOpt local-stress problem: a loose first solve lands in a
        # heavier design's basin), so they can be solved more accurately
        # than the schedule without paying the tight tolerance on later
        # subproblems.
        if iter <= first_sub_iters && first_sub_tol !== nothing
            sub_tol = min(sub_tol, first_sub_tol)
        end
        # the barrier parameter relaxes with η but keeps a nonzero floor
        # (like Ipopt's final μ): a vanishing μ lets the soft-bounded
        # iterate leave the box at convergence
        μref[] = if box_barrier
            _box_barrier_μ(
                μref[],
                x,
                submodel0.box_min,
                submodel0.box_max,
                δbar,
                Float64(box_barrier_scale),
            )
        else
            0.0
        end
        # Ipopt-style restoration on stall: when the violation has not
        # improved by more than `restore_tol` over the last `restore_stall`
        # outer iterations, solve the feasibility-only problem to recover a
        # feasible reference point, re-seed the equality multipliers there
        # and continue the main phase from it.
        if restore &&
            restore_stall > 0 &&
            length(vhist) == restore_stall &&
            (
                if restore_tol_mode === :relative
                    vhist[end] >= (1 - restore_tol) * vhist[1]
                else
                    vhist[end] >= vhist[1] - restore_tol
                end
            ) &&
            n_restores < 2
            xr = _restore_feasible(
                eq_fs, ineq_fs, model, relaxed, submodel0, copy(x), restore_prox
            )
            vraw_r = _raw_violation(
                model,
                eq_rel,
                ineq_rel,
                sd_rel,
                xr;
                kept_eq=submodel0.eq_constraints.fs,
                kept_ineq=submodel0.ineq_constraints.fs,
                kept_sd_idx=kept_sd_idx,
                sets_rel=sets_rel,
                set_scales=set_scales,
            )
            vraw_cur = _raw_violation(
                model,
                eq_rel,
                ineq_rel,
                sd_rel,
                x;
                kept_eq=submodel0.eq_constraints.fs,
                kept_ineq=submodel0.ineq_constraints.fs,
                kept_sd_idx=kept_sd_idx,
                sets_rel=sets_rel,
                set_scales=set_scales,
            )
            if vraw_r < vraw_cur
                x = copy(xr)
                vnorm = norm(
                    _scaled_violation(
                        eq_fs, ineq_fs, sd_rel, sets_rel, model, x, set_scales
                    ),
                    Inf,
                )
                fx = obj(x)
                if lsq_multipliers && !isempty(eq_rel)
                    y = _lsq_multipliers_scaled(scaled_obj, eq_fs, x)
                end
                if vraw_r < vraw_rest
                    x_rest = copy(xr)
                    fx_rest = fx
                    vraw_rest = vraw_r
                end
                n_restores += 1
            end
            empty!(vhist)
        end
        sd_terms = _sd_terms(model, sd_rel, ρ, x, Y, penalty)
        set_terms = _set_terms_closure(
            model, sets_rel, ρ, x, Msets, penalty, set_scales, w_sets
        )
        if !isempty(sets_rel)
            sd_terms0 = sd_terms
            sd_terms = z -> sd_terms0(z) + set_terms(z)
        end
        # the adaptive PBM effective penalty is passed to the objective only
        # in the adaptive mode; otherwise the kernel uses the current
        # penalty ρ·w, matching the multiplier update
        b_obj = pbm_adaptive && penalty in (:pbm, :mixed, :mixed_logdet) ? b_ineq : nothing
        build_al =
            sd_t -> if use_elastic
                _elastic_objective(
                    scaled_obj,
                    eq_fs,
                    ineq_fs,
                    w_eq,
                    w_ineq,
                    ρ,
                    y,
                    λ,
                    penalty,
                    sd_t,
                    elastic_mu,
                    n,
                    m_eq,
                    b_obj,
                )
            else
                _auglag_objective_scaled(
                    model,
                    relaxed,
                    (w_eq, w_ineq),
                    ρ,
                    y,
                    λ,
                    sd_t,
                    penalty,
                    scaled_obj,
                    eq_fs,
                    ineq_fs,
                    b_obj,
                )
            end
        al_obj =
            if analytical_gradient &&
                penalty === :quadratic &&
                !use_elastic &&
                sub_alg === nothing &&
                options.curvature !== :newton
                # analytical Jᵀv-based subproblem gradient (issue #32): the
                # rrule on AnalyticalALObjective supplies the assembled
                # gradient, and the prox / box-barrier / hard-penalty
                # wrappers compose through it.
                AnalyticalALObjective(
                    scaled_obj, eq_fs, ineq_fs, y, λ, w_eq, w_ineq, Float64(ρ), sd_terms
                )
            else
                build_al(sd_terms)
            end
        # The built-in quasi-Newton solver handles only box-constrained
        # subproblems: kept (non-relaxed) constraints are folded into its
        # objective as a smooth quadratic penalty with weight hard_rho
        # (the ALM-for-relaxed / penalty-for-kept split, hoisted above).
        no_eq = VectorOfFunctions(NonconvexCore.EqConstraint[])
        no_ineq = VectorOfFunctions(NonconvexCore.IneqConstraint[])
        make_submodel =
            o -> begin
                wo = if use_hard_penalty
                    _hard_penalty_objective(
                        o,
                        submodel0.eq_constraints,
                        submodel0.ineq_constraints,
                        Float64(hard_rho),
                        n,
                    )
                else
                    o
                end
                if use_elastic
                    VecModel(
                        Objective(wo),
                        use_hard_penalty ? no_eq : submodel0.eq_constraints,
                        use_hard_penalty ? no_ineq : submodel0.ineq_constraints,
                        submodel0.sd_constraints,
                        submodel0.set_constraints,
                        submodel0.set_variables,
                        [submodel0.box_min; fill(-Float64(elastic_bound), m_eq)],
                        [submodel0.box_max; fill(Float64(elastic_bound), m_eq)],
                        [submodel0.init; zeros(m_eq)],
                        [submodel0.integer; falses(m_eq)],
                    )
                elseif box_barrier
                    # Ipopt-style box barrier with hard projected bounds: the
                    # barrier smooths the merit near the boundary while the
                    # projection enforces it (fraction-to-boundary at tau = 1), so
                    # the iterate can never leave the box - no soft-bounds bias.
                    VecModel(
                        Objective(
                            _box_barrier_objective(
                                wo, submodel0.box_min, submodel0.box_max, μref[], δbar
                            ),
                        ),
                        use_hard_penalty ? no_eq : submodel0.eq_constraints,
                        use_hard_penalty ? no_ineq : submodel0.ineq_constraints,
                        submodel0.sd_constraints,
                        submodel0.set_constraints,
                        submodel0.set_variables,
                        submodel0.box_min,
                        submodel0.box_max,
                        submodel0.init,
                        submodel0.integer,
                    )
                else
                    VecModel(
                        Objective(wo),
                        use_hard_penalty ? no_eq : submodel0.eq_constraints,
                        use_hard_penalty ? no_ineq : submodel0.ineq_constraints,
                        submodel0.sd_constraints,
                        submodel0.set_constraints,
                        submodel0.set_variables,
                        submodel0.box_min,
                        submodel0.box_max,
                        submodel0.init,
                        submodel0.integer,
                    )
                end
            end
        x_sub = use_elastic ? [x; zeros(m_eq)] : x
        al_sub = if prox > 0
            # proximal regularization (Rockafellar): conditions the
            # subproblems of the escalated penalty
            z -> al_obj(z) + (prox / 2) * sum(abs2, z .- x_sub)
        else
            al_obj
        end
        # the finite-difference-gradient curvature reads the current AL
        # objective through this ref
        al_obj_ref[] = al_sub
        submodel = make_submodel(al_sub)
        checksubproblem!(
            submodel,
            if sub_alg === nothing
                QuasiNewtonAlg(qn_approx::AbstractHessianApprox)
            else
                sub_alg
            end;
            context="the augmented Lagrangian subproblem",
            hint="relax the constraint in `RelaxConstraintSelection` or choose a sub-solver that supports it.",
        )
        result_i = if sub_alg === nothing
            # Stall detection: if the first solve does not decrease the AL
            # merit, retry once with a 4x budget and a relaxed tolerance.
            m_old = al_obj(x_sub)
            r1 = optimize(
                submodel,
                QuasiNewtonAlg(
                    qn_approx::AbstractHessianApprox;
                    max_iter=qn_base_maxiter,
                    tol=sub_tol,
                    globalization=qn_globalization,
                    reset=qn_reset,
                    levenberg=levenberg,
                    nonmonotone=qn_nonmonotone,
                    soc=qn_soc,
                    projected_stop=qn_projected_stop,
                    cg_tol=inexact_cg ? sub_tol : nothing,
                    cg_maxiter=qn_cg_maxiter,
                    precond=qn_precond,
                ),
                x_sub,
            )
            m1 = al_obj(r1.minimizer)
            if stall_retry && !(isfinite(m1) && m1 < m_old - 1e-12 * max(1.0, abs(m_old)))
                r2 = optimize(
                    submodel,
                    QuasiNewtonAlg(
                        qn_approx::AbstractHessianApprox;
                        max_iter=4 * qn_base_maxiter,
                        tol=10 * sub_tol,
                        globalization=qn_globalization,
                        reset=qn_reset,
                        levenberg=levenberg,
                        nonmonotone=qn_nonmonotone,
                        soc=qn_soc,
                        projected_stop=qn_projected_stop,
                        cg_tol=inexact_cg ? 10 * sub_tol : nothing,
                        cg_maxiter=qn_cg_maxiter,
                        precond=qn_precond,
                    ),
                    x_sub,
                )
                m2 = al_obj(r2.minimizer)
                if isfinite(m2) && m2 < m1
                    r1 = r2
                end
            end
            r1
        else
            lh = if je_plain === nothing
                nothing
            else
                (z, σ, lam) -> begin
                    H = _jump_al_hessian(
                        je_plain,
                        z,
                        eq_fs,
                        ineq_fs,
                        scales,
                        y,
                        λ,
                        w_eq,
                        w_ineq,
                        Ref(ρ),
                        fscale,
                        box_barrier ? submodel0.box_min : nothing,
                        box_barrier ? submodel0.box_max : nothing,
                        μref,
                        δbar,
                    )
                    prox > 0 && (H[diagind(H)] .+= prox)
                    σ .* H
                end
            end
            sub_opts_i = if options.sub_options === nothing
                _set_sub_tol(sub_alg, nothing, sub_tol)
            else
                _set_sub_tol(sub_alg, options.sub_options, sub_tol)
            end
            if sub_opts_i === nothing
                if lh === nothing
                    optimize(submodel, sub_alg, x_sub)
                else
                    optimize(submodel, sub_alg, x_sub; lagrangian_hessian=lh)
                end
            elseif lh === nothing
                optimize(submodel, sub_alg, x_sub; options=sub_opts_i)
            else
                optimize(submodel, sub_alg, x_sub; options=sub_opts_i, lagrangian_hessian=lh)
            end
        end
        x_new = copy(result_i.minimizer)
        two_level_Y = nothing
        two_level_Msets = nothing
        two_level_set_hist = nothing
        if two_level
            # Two-level semi-proximal inner loop (SDPNAL+-style sPADMM for
            # the semidefinite block): alternate the multiplier projection
            # with prox-augmented subproblem solves AL(x) + τ/2‖x - x̂‖².
            # The PSD multiplier updates are staged on a copy: they are only
            # committed if this outer trial is accepted (transactional).
            x_two = x_new
            τ = Float64(two_level_tau)
            Y_two = Y === nothing ? nothing : [copy(m) for m in Y]
            Msets_two = deepcopy(Msets)
            set_hist_two = deepcopy(set_and_hist)
            for _ in 1:two_level_iters
                _sd_multiplier_update!(model, sd_rel, ρ, x_two, Y_two, penalty)
                _set_update!(
                    model,
                    sets_rel,
                    ρ,
                    x_two,
                    Msets_two,
                    penalty,
                    set_scales,
                    w_sets,
                    1.0,
                    options.safeguard,
                    set_hist_two,
                    options.anderson_ineq,
                    options.anderson_depth,
                )
                sd_t2 = _sd_terms(model, sd_rel, ρ, x_two, Y_two, penalty)
                if !isempty(sets_rel)
                    set_t2 = _set_terms_closure(
                        model, sets_rel, ρ, x_two, Msets_two, penalty, set_scales, w_sets
                    )
                    sd_t2_0 = sd_t2
                    sd_t2 = z -> sd_t2_0(z) + set_t2(z)
                end
                al_two = build_al(sd_t2)
                # NB: a separate name — assigning to `prox` here would
                # rebind the outer Float64 proximal parameter and break
                # the next outer iteration's `prox > 0` check
                prox_two = z -> al_two(z) + (τ / 2) * sum(abs2, z .- x_two)
                # the FD-gradient curvature model reads the current
                # subproblem objective through this ref (inner solve too)
                al_obj_ref[] = prox_two
                sub2 = make_submodel(prox_two)
                r2 = optimize(
                    sub2,
                    QuasiNewtonAlg(
                        qn_approx::AbstractHessianApprox;
                        max_iter=max(50, qn_base_maxiter ÷ 2),
                        tol=sub_tol,
                        globalization=qn_globalization,
                        reset=qn_reset,
                        levenberg=levenberg,
                        nonmonotone=qn_nonmonotone,
                        soc=qn_soc,
                        projected_stop=qn_projected_stop,
                        cg_tol=inexact_cg ? sub_tol : nothing,
                        cg_maxiter=qn_cg_maxiter,
                        precond=qn_precond,
                    ),
                    x_two,
                )
                x_two = r2.minimizer
            end
            x_new = x_two
            two_level_Y = Y_two
            two_level_Msets = Msets_two
            two_level_set_hist = set_hist_two
        end
        # Filter-based outer globalization: backtrack along the subsolver
        # direction until the (objective, violation) pair — the scaled
        # objective f/fscale and the scaled violation norm, frozen metrics
        # of the current solve so filter entries stay comparable across
        # multiplier/penalty states — is not dominated by any previous
        # filter entry. The margins are additive on the objective
        # (Ipopt-style, so negative objectives and large offsets cannot
        # reverse the logic) and multiplicative on the nonnegative
        # violation. Acceptance is transactional: the primal point, the
        # multipliers and the curvature are only committed for an accepted,
        # finite trial; a rejected or blown-up trial is discarded outright
        # and the outer update escalates from the current iterate.
        d = x_new .- x_sub
        α = 1.0
        accepted = false
        f_new = fx
        any_finite = false
        # Objective recovery ingredients (classical quadratic mode, no
        # elastic, no sd): the AL value and the raw scaled constraint
        # values at the accepted point recover f without re-evaluating
        # anything (Percival's objective recovery, and it also removes the
        # duplicate constraint evaluation of the violation recomputation).
        can_recover =
            penalty === :quadratic && !use_elastic && isempty(sd_rel) && isempty(sets_rel)
        f_acc = Inf
        φt_acc = Inf
        eqvals_acc = nothing
        ineqvals_acc = nothing
        for _ in 1:10
            xt = x_sub .+ α .* d
            mt = al_obj(xt)
            xt_orig = use_elastic ? @view(xt[1:n]) : xt
            eqvals, ineqvals = _scaled_constraint_values(eq_fs, ineq_fs, xt_orig)
            vvals = _scaled_violation_from(eqvals, ineqvals)
            for i in sd_rel
                append!(vvals, _sd_violation(model, i, xt_orig))
            end
            for (k, i) in enumerate(sets_rel)
                append!(vvals, _set_violation(model, i, xt_orig, set_scales[k]))
            end
            φt = norm(vvals, Inf)
            f_xt = if can_recover
                _recover_objective(mt, eqvals, ineqvals, y, λ, w_eq, w_ineq, ρ, fscale)
            else
                obj(xt_orig)
            end
            fs_xt = f_xt / fscale
            if isfinite(mt) && isfinite(φt) && isfinite(fs_xt)
                any_finite = true
                if _filter_accepts(fs_xt, φt, filter_f, filter_v) && (
                    !watchdog ||
                    !isfinite(watchdog_fbar) ||
                    fs_xt <= watchdog_fbar + watchdog_tol * max(abs(watchdog_fbar), 1.0)
                )
                    x_new = xt
                    accepted = true
                    f_acc = f_xt
                    φt_acc = φt
                    eqvals_acc = eqvals
                    ineqvals_acc = ineqvals
                    break
                end
            end
            α *= 0.5
        end
        two_level_trial_ok = two_level && accepted && α == 1.0
        if accepted
            x_trial = use_elastic ? x_new[1:n] : x_new
            if isfinite(φt_acc) && isfinite(f_acc) && φt_acc < 1e3 * max(vprev, 1.0)
                x = x_trial
                vnorm = φt_acc
                f_new = f_acc
                if filter &&
                    isfinite(vprev) &&
                    f_acc / fscale > fx / fscale - 1e-4 * max(vprev, 1e-12)
                    # The objective did not decrease enough for an accepted
                    # step: block the old iterate in the filter (Ipopt's
                    # filter augmentation), so later steps cannot climb back
                    # above it in both coordinates.
                    push!(filter_f, fx / fscale)
                    push!(filter_v, vprev)
                end
            elseif restore
                # The subproblem blew up (typical of an over-aggressive
                # penalty): discard the trial; the restoration phase
                # (opt-in) recovers a feasibility-improved point anchored
                # at the last good iterate (x still holds it here).
                two_level_trial_ok = false
                eqvals_acc = nothing
                ineqvals_acc = nothing
                ok_r, xr, vr, fr, vraw_r = _run_restore(x)
                if ok_r
                    x = xr
                    vnorm = vr
                    f_new = fr
                    x_new = use_elastic ? [x; zeros(m_eq)] : copy(x)
                    n_restores += 1
                    if vraw_r < vraw_rest
                        x_rest = copy(xr)
                        fx_rest = fr
                        vraw_rest = vraw_r
                    end
                else
                    x = _failed_iterate_fallback(trajectory, x_init)
                    accepted = false
                    vnorm = vprev
                    f_new = obj(x)
                end
            else
                # reverted: keep the previous point and recompute its
                # objective (fx may have been replaced by a stall-restored
                # point that is not in the trajectory)
                two_level_trial_ok = false
                eqvals_acc = nothing
                ineqvals_acc = nothing
                x = _failed_iterate_fallback(trajectory, x_init)
                accepted = false
                vnorm = vprev
                f_new = obj(x)
            end
        end
        if !accepted && !any_finite
            # The subproblem itself failed (no finite trial on any
            # backtracking step): restore a feasible point (opt-in) or
            # revert to the last good iterate, then escalate.
            eqvals_acc = nothing
            ineqvals_acc = nothing
            if restore
                ok_r, xr, vr, fr, vraw_r = _run_restore(x)
                if ok_r
                    x = xr
                    vnorm = vr
                    f_new = fr
                    x_new = use_elastic ? [x; zeros(m_eq)] : copy(x)
                    accepted = true
                    n_restores += 1
                    if vraw_r < vraw_rest
                        x_rest = copy(xr)
                        fx_rest = fr
                        vraw_rest = vraw_r
                    end
                else
                    x = _failed_iterate_fallback(trajectory, x_init)
                    vnorm = vprev
                    f_new = obj(x)
                end
            else
                x = _failed_iterate_fallback(trajectory, x_init)
                vnorm = vprev
                f_new = obj(x)
            end
        end
        if watchdog && accepted
            # Recursive-mean update of the nonmonotone reference (BM style);
            # left unchanged on rejection so persistent failures escalate.
            # Updated only for the finally committed iterate (after the
            # finite-acceptance check, including restored points).
            fbar_new = f_new / fscale
            watchdog_fbar = if isfinite(watchdog_fbar)
                (1 - watchdog_tau) * watchdog_fbar + watchdog_tau * fbar_new
            else
                fbar_new
            end
        end
        if !accepted
            # The iterate did not move (or was reverted): report its actual
            # violation so the outer bookkeeping, the trajectory and the
            # infeasibility test stay truthful.
            vnorm = norm(
                _scaled_violation(eq_fs, ineq_fs, sd_rel, sets_rel, model, x, set_scales),
                Inf,
            )
        end
        if !accepted && filter
            # No acceptable step: block the current point in the filter and
            # keep it (the rejected trial is discarded; the outer update
            # escalates from here).
            push!(filter_f, f_new / fscale)
            push!(filter_v, vnorm)
        end
        if two_level && accepted && two_level_trial_ok && two_level_Y !== nothing
            for k in eachindex(Y)
                Y[k] = copy(two_level_Y[k])
            end
            if two_level_Msets !== nothing
                for k in eachindex(Msets)
                    Msets[k] = two_level_Msets[k]
                end
                for k in eachindex(set_and_hist)
                    set_and_hist[k] = two_level_set_hist[k]
                end
                Msets_snap = deepcopy(Msets)
            end
            # the KKT effective-multiplier convention uses the subproblem
            # base multipliers: after the accepted two-level inner loop that
            # base is the committed Y (before the outer multiplier update)
            Y_snap = [copy(m) for m in Y]
        end
        fx = f_new
        push!(trajectory, (copy(x), fx, vnorm))
        # one penalty entry per recorded outer iteration (the penalty that
        # built this iteration's subproblem)
        push!(ρ_history, ρ)
        # Optional per-iteration callback: receives (iter, x, f(x), vnorm)
        # with a copy of the iterate; returning true stops the loop (the
        # reported result is the iterate just recorded).
        if on_iteration !== nothing
            if on_iteration(iter, copy(x), fx, vnorm)
                user_stopped = true
                break
            end
        end

        ρ_before = ρ
        w_eq_before = copy(w_eq)
        w_ineq_before = copy(w_ineq)
        w_sets_before = copy(w_sets)
        # Transactional outer update: multipliers are only updated from an
        # accepted (or successfully restored) iterate; a rejected trial
        # escalates the penalty from the current point instead.
        if accepted && (vnorm <= η || vnorm <= ω * vprev)
            eqvals_x = if eqvals_acc === nothing
                [_vecval(c(x)) for c in eq_fs]
            else
                eqvals_acc
            end
            ineqvals_x = if ineqvals_acc === nothing
                [_vecval(c(x)) for c in ineq_fs]
            else
                ineqvals_acc
            end
            # Multiplier updates (the practical ALM condition: update whenever
            # feasibility improved sufficiently, not only once η is reached —
            # this stops the penalty from escalating unnecessarily).
            # Eckstein-style adaptive relaxation of the multiplier step: when
            # the subproblem was solved less accurately than requested (its
            # stationarity residual at the accepted iterate exceeds the
            # requested tolerance), the dual step is scaled down by the
            # achieved-accuracy ratio, so a loose inner solve cannot poison
            # the multiplier estimates. The residual is the projected
            # gradient of the subproblem objective (the same metric the
            # built-in quasi-Newton solver uses to stop); the barrier/prox
            # corrections are ignored (cheap approximation). A non-finite
            # residual (e.g. after a restored blow-up) takes the full step.
            θ_mult = 1.0
            if multiplier_relax
                gal = NonconvexCore.value_gradient(al_sub, x_new)[2]
                galn = use_elastic ? @view(gal[1:n]) : gal
                xn = use_elastic ? @view(x_new[1:n]) : x_new
                pg = _projected_gnorm(galn, xn, submodel0.box_min, submodel0.box_max)
                θ_mult = isfinite(pg) ? clamp(sub_tol / max(pg, sub_tol), 0.1, 1.0) : 1.0
            end
            if dual_secant && !use_elastic && !isempty(eq_rel)
                # Broyden secant-corrected equality multiplier update (the
                # Birgin-Martinez "improving ultimate convergence" device):
                # C is the inverse secant model of the residual map of
                # y += theta*rho*w*c; the step becomes the quasi-Newton
                # step -C*r (the first step reproduces the plain ascent,
                # C = -I) with the good-Broyden inverse update from the
                # secant pairs of the map, safeguarded to the plain ascent
                # when the model step exceeds twice its norm. Replaces the
                # plain update and the equality Anderson mixing.
                cflat = Float64[]
                for k in eachindex(eq_rel)
                    append!(cflat, θ_mult .* (ρ * w_eq[k]) .* eqvals_x[k])
                end
                yflat = reduce(vcat, y; init=Float64[])
                if bdual[] === nothing
                    _dual_secant_init!(bdual, length(yflat))
                    step = cflat
                else
                    if ysec_prev !== nothing
                        _dual_secant_update!(
                            bdual[], yflat .- ysec_prev, cflat .- csec_prev
                        )
                    end
                    step = .-(bdual[] * cflat)
                    norm(step) <= 2 * norm(cflat) || (step = cflat)
                end
                ysec_prev = yflat
                csec_prev = cflat
                off = 0
                for k in eachindex(eq_rel)
                    mk = length(y[k])
                    y[k] .= clamp.(
                        yflat[(off + 1):(off + mk)] .+ step[(off + 1):(off + mk)], -1e8, 1e8
                    )
                    off += mk
                end
            else
                if use_elastic
                    s = x_new[(n + 1):end]
                    off = 0
                    for k in eachindex(eq_rel)
                        ck = eqvals_x[k]
                        sk = s[(off + 1):(off + length(ck))]
                        y[k] .= y[k] .+ θ_mult .* (ρ * w_eq[k]) .* (ck .- sk)
                        off += length(ck)
                    end
                else
                    for k in eachindex(eq_rel)
                        y[k] .= y[k] .+ θ_mult .* (ρ * w_eq[k]) .* eqvals_x[k]
                    end
                end
                # Anderson acceleration of the equality multiplier updates.
                # The residual must match the fixed-point map actually being
                # iterated: in elastic mode the update is y += ρw(c − s), so the
                # slack `s` belongs in the residual too (using ρw·c accelerated
                # the wrong map).
                if !isempty(eq_rel)
                    y_new_flat = reduce(vcat, y; init=Float64[])
                    resid = Float64[]
                    if use_elastic
                        s = x_new[(n + 1):end]
                        off = 0
                        for k in eachindex(eq_rel)
                            ck = eqvals_x[k]
                            sk = s[(off + 1):(off + length(ck))]
                            append!(resid, θ_mult .* (ρ * w_eq[k]) .* (ck .- sk))
                            off += length(ck)
                        end
                    else
                        for k in eachindex(eq_rel)
                            append!(resid, θ_mult .* (ρ * w_eq[k]) .* eqvals_x[k])
                        end
                    end
                    y_prev_flat = y_new_flat .- resid
                    push!(and_history, (y_prev_flat, resid))
                    length(and_history) > anderson_depth && popfirst!(and_history)
                    y_mixed = _anderson_mix(and_history, y_new_flat)
                    off = 0
                    for k in eachindex(eq_rel)
                        mk = length(y[k])
                        y[k] .= if safeguard
                            clamp.(y_mixed[(off + 1):(off + mk)], -1e8, 1e8)
                        else
                            y_mixed[(off + 1):(off + mk)]
                        end
                        off += mk
                    end
                end
                for k in eachindex(eq_rel)
                    safeguard && clamp!(y[k], -1e8, 1e8)
                end
            end
            k = 1
            # flat buffer of the projected-map residuals
            # max(0, λ + θ·ρw·g) − λ of the inequality multiplier update
            # (stashed here so the Anderson mixing below does not
            # re-evaluate the constraint functions). The residual must come
            # from the actual projected fixed-point map: subtracting the
            # unprojected increment θ·ρw·g from an already projected
            # iterate does not reconstruct the old multiplier when the
            # projection is active.
            ineq_resid = Float64[]
            for i in eachindex(ineq_rel)
                g = ineqvals_x[i]
                w = w_ineq[k]
                cbar = pbm_adaptive ? b_ineq[k] : ρ * w
                λ_old = anderson_ineq && penalty === :quadratic ? copy(λ[k]) : nothing
                if penalty in (:pbm, :mixed, :mixed_logdet)
                    r_eff = cbar
                    # C² PBM feasible-side update = the barrier derivative
                    # ∂φ/∂g = u/(1 − r g / u) (denominator ≥ 1 for g ≤ 0);
                    # infeasible side = the PHR projected update with the
                    # same effective penalty.
                    @inbounds for j in eachindex(g)
                        if g[j] <= 0
                            λ[k][j] = _pbm_multiplier(λ[k][j], g[j], r_eff)
                        else
                            λ[k][j] = max(0.0, λ[k][j] + r_eff * g[j])
                        end
                    end
                else
                    λ[k] .= max.(λ[k] .+ θ_mult .* (ρ * w) .* g, 0.0)
                end
                λ_old === nothing || append!(ineq_resid, λ[k] .- λ_old)
                safeguard && clamp!(λ[k], 0.0, 1e8)
                if pbm_adaptive && penalty in (:pbm, :mixed, :mixed_logdet)
                    # Ipopt-style adaptation: the effective PBM penalty
                    # tracks the complementarity of the implied duals on the
                    # feasible side (grow when far from complementary, shrink
                    # when well-complemented).
                    feas = g .<= 0
                    if any(feas)
                        gf = λ[k][feas] .* g[feas]
                        θ = sum(abs, gf) / length(gf)
                        θ_target = min(1e-2, max(kkt_tol, 1e-8))
                        hi = ρ * w
                        lo = min(1e-2, hi)
                        b_ineq[k] = clamp(
                            b_ineq[k] * clamp(θ_target / max(θ, 1e-12), 0.5, 2.0), lo, hi
                        )
                    end
                end
                k += 1
            end
            if anderson_ineq && penalty === :quadratic && !isempty(ineq_resid)
                # Anderson acceleration of the inequality multiplier map (the
                # classical quadratic penalty): the depth-2 least-squares mix
                # of the projected iterates max(λ + θ·ρw·g, 0), re-projected
                # onto the nonnegative orthant (ADMM-style Anderson with
                # re-projection). The history stores (λ_old, R) with the
                # projected-map residual R = max(0, λ_old + θ·ρw·g) − λ_old,
                # so λ_old + R reconstructs the projected iterate exactly.
                λ_new_flat = reduce(vcat, λ; init=Float64[])
                λ_prev_flat = λ_new_flat .- ineq_resid
                push!(and_ineq_history, (λ_prev_flat, ineq_resid))
                length(and_ineq_history) > anderson_depth && popfirst!(and_ineq_history)
                λ_mixed = _anderson_mix(and_ineq_history, λ_new_flat)
                off = 0
                for i in eachindex(ineq_rel)
                    mk = length(λ[i])
                    λ[i] .= if safeguard
                        clamp.(λ_mixed[(off + 1):(off + mk)], 0.0, 1e8)
                    else
                        max.(λ_mixed[(off + 1):(off + mk)], 0.0)
                    end
                    off += mk
                end
            end
            # PSD multiplier update uses the same frozen penalty as the
            # scalar updates above (the spectral ρ change below applies to
            # the NEXT outer iteration)
            _sd_multiplier_update!(model, sd_rel, ρ, x, Y, penalty)
            _set_update!(
                model,
                sets_rel,
                ρ,
                x,
                Msets,
                penalty,
                set_scales,
                w_sets,
                θ_mult,
                options.safeguard,
                set_and_hist,
                options.anderson_ineq,
                options.anderson_depth,
            )
            if spectral_rho && !use_elastic && (!isempty(eq_rel) || !isempty(ineq_rel))
                # Spectral (Barzilai-Borwein) penalty update on the dual map
                # (Xu-Figueiredo-Goldstein style, ADMM-flavored): the dual
                # step 1/rho is estimated from the last two iterates as
                # rho ~ ||dc||^2 / <dc, dy> with dc the change in the
                # constraint values and dy the change in the multipliers.
                # Safeguards: only a credible positive correlation updates
                # rho, the change is limited to [rho/rho_decr, rho*rho_incr]
                # and the result to [rho_init/10, rho_max]. Replaces the
                # two-way decrease on good steps (it subsumes it). The
                # semidefinite multipliers (matrices) are not part of the
                # flat vectors; the elastic mode is not supported.
                cflat = Float64[]
                for k in eachindex(eq_rel)
                    append!(cflat, eqvals_x[k])
                end
                for i in eachindex(ineq_rel)
                    append!(cflat, ineqvals_x[i])
                end
                yflat = reduce(vcat, vcat(y, λ); init=Float64[])
                if cflat_prev !== nothing && yflat_prev !== nothing
                    Δc = cflat .- cflat_prev
                    Δy = yflat .- yflat_prev
                    num = dot(Δc, Δc)
                    den = dot(Δc, Δy)
                    if num > 0 && den > 0
                        ρ_spec = clamp(
                            num / den,
                            ρ / Float64(options.rho_decr),
                            ρ * Float64(options.rho_incr),
                        )
                        ρ = clamp(
                            ρ_spec, Float64(options.rho_init) / 10, Float64(options.rho_max)
                        )
                    end
                end
                cflat_prev = cflat
                yflat_prev = yflat
            end
            η_step = η
            if outer_schedule === :bm
                # Birgin-Martinez complexity scaling: η, ω tighten with 1/ρ.
                η = max(η / ρ, ctol)
                ω = max(ω / ρ, sqrt(eps(Float64)))
            else
                η = max(η / ρ^0.9, ctol)
                ω = max(ω / ρ^0.1, sqrt(eps(Float64)))
            end
            # Two-way update (Curtis, Jiang & Robinson): once feasibility is
            # nearly attained, back the penalty down so the subproblems stay
            # well conditioned. The spectral update (when enabled) subsumes
            # this on good steps. The condition is evaluated against the
            # feasibility target that classified the step (before the
            # tightening above).
            spectral_rho || (ρ = _two_way_step(ρ, options, two_way, vnorm, η_step))
        else
            # Selective penalty update: escalate only the most-violated
            # constraint groups instead of the global penalty.
            w_max = Float64(options.rho_max) / ρ
            ρ, η, ω = _escalate_penalty!(
                ρ,
                η,
                ω,
                w_eq,
                w_ineq,
                w_sets,
                w_max,
                options,
                eq_rel,
                ineq_rel,
                sets_rel,
                eq_fs,
                ineq_fs,
                model,
                set_scales,
                x,
            )
        end
        vprev = vnorm
        if restore && restore_stall > 0
            push!(vhist, vnorm)
            length(vhist) > restore_stall && popfirst!(vhist)
        end
        if watchdog && ρ != ρ_before
            # The AL objective's scale changed with the penalty: the frozen
            # reference no longer applies, so give the next step a free pass
            # and re-anchor the running mean.
            watchdog_fbar = Inf
        end
        jump_newton_active && (ρref[] = ρ)
        if qn_approx isa SplitSecantApprox
            # the split-secant penalty gradient and base operator follow the
            # current ρ (the closure reads the Ref; the diagonal base is
            # refreshed in place)
            split_ρ[] = ρ
            _refresh_penalty_h0!(qn_approx.qn_pen.H0, ρ)
        end
        if qn_outer_reset !== :never &&
            qn_approx !== nothing &&
            (
                qn_outer_reset === :always ||
                ρ != ρ_before ||
                w_eq != w_eq_before ||
                w_ineq != w_ineq_before ||
                w_sets != w_sets_before
            )
            # drop the stale secant history of the previous outer AL
            # objective (penalty/multiplier/weight changes alter its Hessian)
            reset!(qn_approx)
            # with a fresh history the penalty-scaled base diagonal follows
            # the current penalty; when history is carried (:never) the base
            # stays matched to it (changing it mid-history was measured to
            # degrade the default AC-OPF trajectory)
            _refresh_outer_base!(qn_approx, ρ)
        end
        if jump_newton_active && qn_approx isa JumpNewtonTRApprox
            # Warm-start the Steihaug preconditioner with the Cholesky of
            # the AL Hessian at the accepted iterate: it is stale across
            # outer iterations (multipliers and ρ change), but it is a
            # strong preconditioner for the ill-conditioned subproblems.
            Hc = qn_approx.hessfun(x)
            qn_approx.precond = try
                cholesky(Hermitian(Hc + 1e-8 * I); check=false)
            catch
                nothing
            end
        end
        # Complete KKT evaluation at the current iterate (the effective-
        # multiplier convention: y + ρw c̃ / max(0, λ + ρw g̃)), reported in
        # both scaled and original units. Kept-hard feasibility is part of
        # the gate, so partially relaxed models cannot pass with hidden
        # violations. The residual snapshot is computed at the accepted
        # Complete KKT evaluation at the current iterate with the
        # effective-multiplier convention (y + ρw c̃ / max(0, λ + ρw g̃) /
        # Π(Y − ρP)) against the PRE-UPDATE subproblem state (y_snap,
        # λ_snap, Y_snap, ρ_snap): the update block above already added the
        # ρw·c̃ increment to y/λ and projected Y, so passing the post-update
        # values would double-count the penalty increment. Reported in both
        # scaled and original units. Kept-hard feasibility and the box are
        # part of the gate, so partially relaxed models and out-of-box
        # subsolver outputs cannot pass with hidden violations. The
        # residual snapshot is computed at the accepted point only (once
        # feasible).
        kkt = if vnorm <= ctol
            _kkt_residuals(
                model,
                eq_rel,
                ineq_rel,
                sd_rel,
                submodel0.eq_constraints,
                submodel0.ineq_constraints,
                kept_sd_idx,
                eq_fs,
                ineq_fs,
                x,
                y_snap,
                λ_snap,
                Y_snap,
                scales,
                fscale,
                w_eq,
                w_ineq,
                ρ_snap,
                hard_rho;
                kept_penalty=use_hard_penalty,
                penalty=penalty,
                b_ineq=if pbm_adaptive && penalty in (:pbm, :mixed, :mixed_logdet)
                    b_ineq_snap
                else
                    nothing
                end,
                eqvals=eqvals_acc,
                ineqvals=ineqvals_acc,
                sets_rel=sets_rel,
                Msets=Msets_snap,
                set_scales=set_scales,
                w_sets=w_sets,
                kept_sets=submodel0.set_constraints.fs,
            )
        else
            nothing
        end
        if kkt !== nothing
            last_kkt = kkt
            last_kkt_x = copy(x)
        end
        last_inner_ok = accepted
        if kkt !== nothing &&
            kkt.feas_scaled <= ctol &&
            kkt.hard_feas_raw <= ctol &&
            kkt.box_viol <= ctol
            if !stop_kkt || !kkt_capable || !kkt.stat_complete
                feas_flag = true
                break
            elseif kkt.stat_scaled <= kkt_tol &&
                kkt.comp_scaled <= kkt_tol &&
                kkt.sd_comp <= kkt_tol &&
                kkt.sd_proj_resid <= kkt_tol
                # complete KKT success of the original model
                kkt_flag = true
                break
            end
        end
        # Infeasibility detection: once the penalty is capped and the
        # iterate is still infeasible, a vanishing bound-projected
        # unit-weight penalty-part gradient ∇(½Σ‖c̃‖² + ½Σ‖g̃⁺‖²) is only
        # first-order stationarity of a violation measure — potentially a
        # local maximum or saddle of the violation, NOT a feasibility
        # certificate for nonconvex constraints. Report it as
        # `:infeasible_stationary`; certified infeasibility needs a
        # separately validated certificate under appropriate assumptions.
        # Only evaluated when the relaxed equalities/inequalities are the
        # whole constraint set (the violation measure it differentiates
        # covers exactly those groups): with relaxed semidefinite or
        # kept-hard constraints the verdict would be blind to their
        # violation and is not claimed.
        if !infeasible_flag &&
            vnorm > ctol &&
            ρ >= Float64(options.rho_max) &&
            penalty === :quadratic &&
            !use_elastic &&
            (!isempty(eq_rel) || !isempty(ineq_rel)) &&
            isempty(sd_rel) &&
            isempty(kept_sd_idx) &&
            isempty(submodel0.eq_constraints.fs) &&
            isempty(submodel0.ineq_constraints.fs)
            gp = _penalty_gradient(
                eq_fs, ineq_fs, ones(length(eq_fs)), ones(length(ineq_fs)), 1.0
            )(
                x
            )
            pgnorm = _projected_gnorm(gp, x, submodel0.box_min, submodel0.box_max)
            if pgnorm < sqrt(ctol) * vnorm
                infeasible_flag = true
                break
            end
        end
    end
    # Report the best restoration point when it is strictly more feasible
    # (in the raw metric the restoration minimizes) than the final
    # main-phase iterate — the main phase is not feasibility-preserving,
    # so its terminal iterate can be infeasible even though a restoration
    # phase reached feasibility earlier. When a restoration point is
    # reported, the equality multipliers are re-estimated there (least
    # squares) so the primal-dual snapshot never mixes a restored primal
    # point with incompatible final main-phase multipliers. The raw metric
    # includes the relaxed semidefinite and kept-hard constraints.
    vraw_final = _raw_violation(
        model,
        eq_rel,
        ineq_rel,
        sd_rel,
        x;
        kept_eq=submodel0.eq_constraints.fs,
        kept_ineq=submodel0.ineq_constraints.fs,
        kept_sd_idx=kept_sd_idx,
        sets_rel=sets_rel,
        set_scales=set_scales,
    )
    use_rest = x_rest !== nothing && vraw_rest < vraw_final
    reported_x = use_rest ? x_rest : x
    reported_fx = use_rest ? fx_rest : fx
    if use_rest && lsq_multipliers && !isempty(eq_rel)
        y = _lsq_multipliers_scaled(scaled_obj, eq_fs, reported_x)
    end
    # Final residual snapshot, independently recomputed at the reported
    # point with the multiplier state consistent with that point: for the
    # main-phase iterate it is the last iteration's pre-update subproblem
    # state (reused directly when the in-loop evaluation was at the same
    # point); for a restoration point the re-estimated equality multipliers
    # with the last penalty/derivative state.
    final_kkt = if !use_rest && last_kkt !== nothing && last_kkt_x == x
        last_kkt
    elseif use_rest
        _kkt_residuals(
            model,
            eq_rel,
            ineq_rel,
            sd_rel,
            submodel0.eq_constraints,
            submodel0.ineq_constraints,
            kept_sd_idx,
            eq_fs,
            ineq_fs,
            reported_x,
            y,
            λ_snap,
            Y_snap,
            scales,
            fscale,
            w_eq,
            w_ineq,
            ρ_snap,
            hard_rho;
            kept_penalty=use_hard_penalty,
            penalty=penalty,
            b_ineq=if pbm_adaptive && penalty in (:pbm, :mixed, :mixed_logdet)
                b_ineq_snap
            else
                nothing
            end,
            sets_rel=sets_rel,
            Msets=Msets_snap,
            set_scales=set_scales,
            w_sets=w_sets,
            kept_sets=submodel0.set_constraints.fs,
        )
    else
        _kkt_residuals(
            model,
            eq_rel,
            ineq_rel,
            sd_rel,
            submodel0.eq_constraints,
            submodel0.ineq_constraints,
            kept_sd_idx,
            eq_fs,
            ineq_fs,
            reported_x,
            y_snap,
            λ_snap,
            Y_snap,
            scales,
            fscale,
            w_eq,
            w_ineq,
            ρ_snap,
            hard_rho;
            kept_penalty=use_hard_penalty,
            penalty=penalty,
            b_ineq=if pbm_adaptive && penalty in (:pbm, :mixed, :mixed_logdet)
                b_ineq_snap
            else
                nothing
            end,
            eqvals=eqvals_acc,
            ineqvals=ineqvals_acc,
            sets_rel=sets_rel,
            Msets=Msets_snap,
            set_scales=set_scales,
            w_sets=w_sets,
            kept_sets=submodel0.set_constraints.fs,
        )
    end
    # When a restoration point different from the main-phase iterate is
    # reported, the in-loop `:kkt_converged` flag no longer applies to the
    # reported point: re-verify the gate there and downgrade to feasibility
    # completion when it fails.
    if kkt_flag && use_rest
        kkt_flag =
            kkt_capable &&
            final_kkt.stat_complete &&
            final_kkt.feas_scaled <= ctol &&
            final_kkt.hard_feas_raw <= ctol &&
            final_kkt.box_viol <= ctol &&
            final_kkt.stat_scaled <= kkt_tol &&
            final_kkt.comp_scaled <= kkt_tol &&
            final_kkt.sd_comp <= kkt_tol &&
            final_kkt.sd_proj_resid <= kkt_tol
        feas_flag =
            feas_flag || (
                final_kkt.feas_scaled <= ctol &&
                final_kkt.hard_feas_raw <= ctol &&
                final_kkt.box_viol <= ctol
            )
    end
    # Explicit termination reason. `:kkt_converged` is only claimed when
    # every constraint multiplier is available (no kept-hard constraints),
    # the residuals passed the gate, and the reported point is the one that
    # passed it.
    status =
        if !isfinite(reported_fx) ||
            !isfinite(final_kkt.feas_scaled) ||
            !isfinite(final_kkt.feas_raw) ||
            !isfinite(final_kkt.stat_scaled) ||
            !isfinite(final_kkt.stat_raw) ||
            !isfinite(final_kkt.comp_scaled)
            :numerical_error
        elseif infeasible_flag
            :infeasible_stationary
        elseif user_stopped
            :user_stopped
        elseif max_time_hit
            :max_time
        elseif kkt_flag
            :kkt_converged
        elseif feas_flag
            :feasibility_completed
        elseif !last_inner_ok
            :inner_failure
        else
            :iteration_limit
        end
    result_conv = _result_convstate(status, final_kkt, ctol)
    workspace.state = (
        n=n,
        m_eq=m_eq,
        neq=length(eq_fs),
        nineq=length(ineq_fs),
        eq_rel=copy(eq_rel),
        ineq_rel=copy(ineq_rel),
        sd_rel=copy(sd_rel),
        sets_rel=copy(sets_rel),
        nsets=length(sets_rel),
        elastic=use_elastic,
        x=copy(reported_x),
        y=[copy(yk) for yk in y],
        λ=[copy(λk) for λk in λ],
        Y=Y === nothing ? nothing : [copy(Yk) for Yk in Y],
        scales=copy(scales),
        fscale=fscale,
        penalty=penalty,
        curvature=options.curvature,
        h0=h0,
        w_eq=copy(w_eq),
        w_ineq=copy(w_ineq),
        w_sets=copy(w_sets),
        ρ=ρ,
        η=η,
        ω=ω,
        and_history=copy(and_history),
        and_ineq_history=copy(and_ineq_history),
        filter_f=copy(filter_f),
        filter_v=copy(filter_v),
        approx=qn_approx,
        status=status,
        residuals=final_kkt,
        convstate=result_conv,
        iter=length(trajectory),
        ρ_history=copy(ρ_history),
    )
    return AugLagResult(
        copy(reported_x),
        reported_fx,
        nothing,
        keep_all ? trajectory : nothing,
        status,
        result_conv,
    )
end

# Least-squares multiplier initialization over the scaled equality
# functions, solved matrix-free with conjugate gradients: the algorithm only
# ever needs Jacobian-vector products (Jv and Jᵀv), never a full Jacobian.
function _cg_solve!(y, A, b; max_cg=min(length(b), 50), rtol=1e-2)
    r = b .- A(y)
    p = copy(r)
    rsold = dot(r, r)
    (isfinite(rsold) && rsold > 0) || (y.=0; return y)
    for _ in 1:max_cg
        Ap = A(p)
        den = dot(p, Ap)
        # guard nonpositive/non-finite curvature (rank-deficient or
        # FD-inconsistent normal equations): stop without poisoning y
        (isfinite(den) && den > 0) || break
        α = rsold / den
        y .+= α .* p
        r .-= α .* Ap
        rsnew = dot(r, r)
        isfinite(rsnew) || break
        rsnew <= rtol^2 * dot(b, b) && break
        p .= r .+ (rsnew / rsold) .* p
        rsold = rsnew
    end
    return y
end

function _lsq_multipliers_scaled(obj, eq_fs, x)
    _, ∇f = NonconvexCore.value_gradient(obj, x)
    ∇f === nothing && (∇f = zeros(length(x)))
    ∇f = copy(∇f)
    y = Vector{Vector{Float64}}()
    ε = sqrt(eps(Float64)) * (1 + norm(x))
    for c in eq_fs
        c0 = _vecval(c(x))
        m = length(c0)
        # Jv: one finite-difference directional derivative per CG iteration
        # (this is a warm start, so FD precision is more than adequate and no
        # full Jacobian is ever formed).
        Jv(v) =
            (_vecval(c(x .+ (ε / max(norm(v), 1e-12)) .* v)) .- c0) ./
            (ε / max(norm(v), 1e-12))
        # Jᵀv: one reverse pass (adjoint product).
        Jtv(v) = something(
            NonconvexCore.value_gradient(x -> dot(_vecval(c(x)), v), x)[2],
            zeros(length(x)),
        )
        b = -Jv(∇f)
        A(y) = Jv(Jtv(y)) .+ 1e-8 .* y
        yk = zeros(m)
        _cg_solve!(yk, A, b)
        push!(y, yk)
    end
    return y
end

# Elastic augmented Lagrangian objective on z = [x; s]: the equality groups
# get slack variables with an l1-like (pseudo-Huber) penalty.
_huber(t, ε) = sqrt(t^2 + ε^2)
function _elastic_objective(
    scaled_obj,
    eq_fs,
    ineq_fs,
    w_eq,
    w_ineq,
    ρ::Real,
    y,
    λ,
    penalty::Symbol,
    sd_terms::Function,
    μ::Real,
    n::Int,
    m_eq::Int,
    b_ineq=nothing,
)
    ε = 1e-4
    function _objective(z)
        x = @view z[1:n]
        s = @view z[(n + 1):end]
        target = scaled_obj(x)
        off = 0
        for (k, c) in enumerate(eq_fs)
            cv = _vecval(c(x))
            sk = s[(off + 1):(off + length(cv))]
            r = ρ * w_eq[k]
            target += dot(y[k], cv .- sk) + r / 2 * dot(cv .- sk, cv .- sk)
            for si in sk
                target += μ * _huber(si, ε)
            end
            off += length(cv)
        end
        for (k, c) in enumerate(ineq_fs)
            g = _vecval(c(x))
            r = ρ * w_ineq[k]
            cbar = b_ineq === nothing ? r : b_ineq[k]
            if penalty in (:pbm, :mixed, :mixed_logdet)
                r_eff = b_ineq === nothing ? r : b_ineq[k]
                feas = g .<= 0
                target += _pbm_barrier(g[feas], λ[k][feas], r_eff)
                if any(.!feas)
                    target += _phr_value(g[.!feas], λ[k][.!feas], r_eff)
                end
            else
                target += _phr_value(g, λ[k], r)
            end
        end
        target += sd_terms(x)
        return target
    end
    return _objective
end

# Extension hooks for semidefinite constraints (see ext/NonconvexAugLagLabSDPExt.jl)
function _sd_init(model, sd_rel, ρ)
    isempty(sd_rel) && return nothing
    return _sd_violation(model, first(sd_rel), model.init) # throws when the extension is missing
end
function _sd_terms(model, sd_rel, ρ, x, Y, penalty)
    return x -> 0.0
end
_sd_multiplier_update!(model, sd_rel, ρ, x, Y, penalty) = nothing

# The matrix blocks of one semidefinite constraint at `x`: a single matrix
# for an `SDConstraint`, the tuple of clique blocks for a chordal
# `BlockSDConstraint` (overridden by the extension when the chordal helpers
# of NonconvexSemidefinite are available).
_sd_blocks_hook(c, x) = (c(x),)

# PSD projection of a symmetric matrix (extension hook; throws when the
# semidefinite extension is not loaded).
function _sd_project_psd(M)
    return throw(
        ArgumentError(
            "Semidefinite constraints are selected for relaxation but " *
            "NonconvexSemidefinite is not loaded; load it to enable the " *
            "projected augmented Lagrangian for semidefinite constraints.",
        ),
    )
end

# Cone KKT residuals of the relaxed semidefinite constraints at `x` with the
# stored multipliers `Y`: returns (primal infeasibility, relative projection
# residual ‖Y − Π(Y − ρP)‖/max(‖Y‖,1), complementarity |⟨Z, P(x)⟩| with the
# effective dual Z = Π(Y − ρP), stationarity gradient contribution −DP(x)*Z
# in original units). For the logdet penalty modes the extension uses the
# dual implied by the logdet kernel instead. Overridden by
# NonconvexAugLagLabSDPExt.
function _sd_kkt(model, sd_rel, x, Y, ρ; penalty::Symbol=:quadratic)
    isempty(sd_rel) && return (0.0, 0.0, 0.0, zeros(length(x)))
    return throw(
        ArgumentError(
            "Semidefinite constraints are selected for relaxation but " *
            "NonconvexSemidefinite is not loaded; load it to enable the " *
            "projected augmented Lagrangian for semidefinite constraints.",
        ),
    )
end

# ------------------------------------------------------------------
# Jump (JuMP-converted) Newton trust region: the exact Hessian of the
# quadratic augmented Lagrangian objective comes from the MathOptInterface
# evaluator instead of AD (Zygote cannot differentiate the evaluator rrules
# a second time).
# ------------------------------------------------------------------
mutable struct JumpNewtonTRApprox <: AbstractHessianApprox
    hessfun::Function
    n::Int
    H::Matrix{Float64}
    precond::Any          # stale Cholesky warm-start for the Steihaug CG
end
JumpNewtonTRApprox(hessfun) = JumpNewtonTRApprox(hessfun, 0, zeros(0, 0), nothing)
function init!(H::JumpNewtonTRApprox, n::Int, x0)
    H.n = n
    H.H = zeros(n, n)
    H.precond = nothing
    return H
end
reset!(H::JumpNewtonTRApprox) = H
update!(H::JumpNewtonTRApprox, s, y) = H
function apply!(Hv, H::JumpNewtonTRApprox, v)
    return mul!(Hv, H.H, v)
end
solve!(d, H::JumpNewtonTRApprox, g) = copyto!(d, g)
_is_newton(::JumpNewtonTRApprox) = true

# Unwrap the JuMPEvaluator behind a JuMP-converted VecModel objective, or
# `nothing` when the model is not JuMP-converted.
function _jump_evaluator(obj)
    raw = obj isa Objective ? NonconvexCore.getfunction(obj) : obj
    raw = raw isa NonconvexCore.FlattenedFunction ? NonconvexCore.getrawfunction(raw) : raw
    raw isa NonconvexCore.JuMPModelObjective || return nothing
    return raw.m
end

# Whether a constraint block belongs to the given JuMP evaluator (one of the
# JuMP-converted model's own blocks, not a composite of several).
function _is_jump_block(c, je)
    raw = c isa NonconvexCore.AbstractConstraint ? NonconvexCore.getfunction(c) : c
    raw = raw isa NonconvexCore.FlattenedFunction ? NonconvexCore.getrawfunction(raw) : raw
    raw = raw isa NonconvexCore.FunctionWrapper ? NonconvexCore.getfunction(raw) : raw
    return (raw isa NonconvexCore.JuMPModelIneq || raw isa NonconvexCore.JuMPModelEq) &&
           raw.m === je
end

# ------------------------------------------------------------------
# Box barrier (Ipopt-style): the subproblem's finite box bounds enter as a
# log barrier with a C² extension outside, making the subproblem smooth and
# unconstrained; μ relaxes with the outer feasibility target η.
# ------------------------------------------------------------------
# Smooth C² extension of log(t) below the thickness δ: matches the value,
# gradient and Hessian of log at t = δ, and stays defined (quadratic) for
# t ≤ 0, so the barrier objective is smooth everywhere.
function _box_barrier_term(t, δ)
    if t >= δ
        return log(t)
    else
        return log(δ) + (t - δ) / δ - (t - δ)^2 / (2δ^2)
    end
end
# Hessian of the barrier term: 1/t² for t ≥ δ and 1/δ² below.
_box_barrier_curv(t, δ) = inv(max(t, δ)^2)

# Ipopt-style barrier adaptation for the box barrier: μ tracks the mean
# implied dual μ/dist on the near-bound coordinates (grow when the duals
# are weak, shrink when well-established), clamped to [1e-4, 10·scale].
function _box_barrier_μ(μ, x, l, u, δ, scale)
    s = 0.0
    k = 0
    for i in eachindex(x)
        if isfinite(l[i]) && x[i] - l[i] < 10δ
            s += μ / max(x[i] - l[i], δ)
            k += 1
        end
        if isfinite(u[i]) && u[i] - x[i] < 10δ
            s += μ / max(u[i] - x[i], δ)
            k += 1
        end
    end
    κ = k == 0 ? 0.0 : s / k
    if k == 0
        # no coordinate near a bound: the barrier is irrelevant, decay μ
        return max(μ / 2, 1e-4)
    end
    return clamp(μ * clamp(1e-2 / max(κ, 1e-12), 0.5, 2.0), 1e-4, 10.0 * scale)
end

function _box_barrier_objective(f, l, u, μ, δ)
    return x -> begin
        val = f(x)
        for i in eachindex(x)
            isfinite(l[i]) && (val -= μ * _box_barrier_term(x[i] - l[i], δ))
            isfinite(u[i]) && (val -= μ * _box_barrier_term(u[i] - x[i], δ))
        end
        return val
    end
end

# Exact dense Hessian of the (scaled) quadratic augmented Lagrangian
# objective at `x`, assembled from the evaluator's Lagrangian Hessian and
# the exact Jacobian:
#     H = ∇²f/fscale + Σ μᵢ ∇²c̃ᵢ + ρ Σᵢ(active) wᵢ ∇c̃ᵢ ∇c̃ᵢᵀ
# with c̃ = c/s the scaled constraint functions, μ = (multiplier + ρ w c̃)/s,
# and the ρ JᵀJ term restricted to the PHR-active inequality rows
# {λ + ρ w g̃ > 0}.
function _jump_al_hessian(
    je,
    x,
    eq_fs,
    ineq_fs,
    scales,
    y,
    λ,
    w_eq,
    w_ineq,
    ρref,
    fscale,
    l=nothing,
    u=nothing,
    μref=Ref(0.0),
    δ=1e-4;
    ineq_rows=nothing,
    eq_rows=nothing,
    kept_terms=nothing,
)
    n = length(x)
    H = zeros(n, n)
    neq = length(eq_fs)
    # multipliers in the evaluator's converted row order: inequalities first
    μ = zeros(je.nineq + je.neq)
    # row ranges of the relaxed groups: the caller's evaluator offsets when
    # given (covering kept/interleaved blocks), otherwise sequential offsets
    # over the passed groups (correct for all-relaxed single-evaluator models)
    irows = if ineq_rows === nothing || eq_rows === nothing
        off = 0
        seq_i = UnitRange{Int}[]
        for k in eachindex(ineq_fs)
            g = _vecval(ineq_fs[k](x))
            push!(seq_i, (off + 1):(off + length(g)))
            off += length(g)
        end
        seq_e = UnitRange{Int}[]
        for k in eachindex(eq_fs)
            c = _vecval(eq_fs[k](x))
            push!(seq_e, (off + 1):(off + length(c)))
            off += length(c)
        end
        ineq_rows === nothing ? seq_i : ineq_rows
    else
        ineq_rows
    end
    erows = if eq_rows === nothing
        off = isempty(irows) ? 0 : last(irows).stop
        seq_e = UnitRange{Int}[]
        for k in eachindex(eq_fs)
            c = _vecval(eq_fs[k](x))
            push!(seq_e, (off + 1):(off + length(c)))
            off += length(c)
        end
        seq_e
    else
        eq_rows
    end
    for k in eachindex(ineq_fs)
        g = _vecval(ineq_fs[k](x))
        s = scales[neq + k]
        w = w_ineq[k]
        act = _phr_active(g, λ[k], ρref[] * w)
        rows = irows[k]
        for (i, r) in enumerate(rows)
            μ[r] = act[i] ? (λ[k][i] + ρref[] * w * g[i]) / s : 0.0
        end
    end
    for k in eachindex(eq_fs)
        c = _vecval(eq_fs[k](x))
        s = scales[k]
        w = w_eq[k]
        rows = erows[k]
        for (i, r) in enumerate(rows)
            μ[r] = (y[k][i] + ρref[] * w * c[i]) / s
        end
    end
    # kept-hard blocks folded in as the smooth hard_rho/2‖c‖² penalty of the
    # built-in subproblem objective: (rows, μ increment, D increment)
    if kept_terms !== nothing
        for (rows, μvals, _) in kept_terms
            for (i, r) in enumerate(rows)
                μ[r] += μvals[i]
            end
        end
    end
    sv = zeros(length(je.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(je, sv, x, 1.0 / fscale, μ)
    @inbounds for k in eachindex(je.hess_rows)
        i = je.hess_rows[k]
        j = je.hess_cols[k]
        H[i, j] += sv[k]
        i == j || (H[j, i] += sv[k])
    end
    # ρ JᵀJ: exact Jacobian rows scaled by sqrt(ρ w)/s, PHR-inactive rows zeroed
    J = NonconvexCore.jump_jacobian(je, x)
    D = zeros(size(J, 1))
    for k in eachindex(ineq_fs)
        g = _vecval(ineq_fs[k](x))
        s = scales[neq + k]
        w = w_ineq[k]
        act = _phr_active(g, λ[k], ρref[] * w)
        rows = irows[k]
        for (i, r) in enumerate(rows)
            D[r] = act[i] ? sqrt(ρref[] * w) / s : 0.0
        end
    end
    for k in eachindex(eq_fs)
        c = _vecval(eq_fs[k](x))
        s = scales[k]
        w = w_eq[k]
        rows = erows[k]
        for (i, r) in enumerate(rows)
            D[r] = sqrt(ρref[] * w) / s
        end
    end
    if kept_terms !== nothing
        for (rows, _, dvals) in kept_terms
            for (i, r) in enumerate(rows)
                D[r] += dvals[i]
            end
        end
    end
    DJ = D .* J
    H .+= DJ' * DJ
    # box-barrier curvature (diagonal; 1/max(t, δ)² on each side)
    if l !== nothing
        μv = μref[]
        for i in 1:n
            isfinite(l[i]) && (H[i, i] += μv * _box_barrier_curv(x[i] - l[i], δ))
            isfinite(u[i]) && (H[i, i] += μv * _box_barrier_curv(u[i] - x[i], δ))
        end
    end
    return H
end
