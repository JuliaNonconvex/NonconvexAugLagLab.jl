# NEWS

## Unreleased

- **Consistent PHR inequality kernel (correctness)**: the classical
  `λᵀg⁺ + ρ/2‖g⁺‖²` inequality term is replaced everywhere (objective,
  gradient, analytical-gradient, Gauss-Newton/exact-Hessian, elastic,
  split-secant and objective-recovery paths) by the shifted
  Powell–Hestenes–Rockafellar kernel `(‖max(0, λ+ρg)‖² − ‖λ‖²)/(2ρ)`,
  whose derivative *is* the projected multiplier update
  `max(0, λ+ρg)`. The previous objective had zero derivative on the
  strictly feasible side (kinking at `g = 0` when `λ > 0`), so the smooth
  inner solve did not match the stated multiplier update; activity is now
  `λ+ρg > 0`, not merely `g > 0`. The PBM modes use the PHR kernel on the
  infeasible side, joining the barrier C¹ at `g = 0`.

- **Complete KKT termination (new default)**: `stop_kkt = true` is now the
  default success criterion. Once the violation passes `ctol`, a shared
  residual evaluator checks the full primal-dual residuals of the
  *original* model — box-projected stationarity with the effective
  multiplier estimates, scalar and cone complementarity, the PSD
  projection residual and kept-hard feasibility — against `kkt_tol`.
  `:kkt_converged` is claimed for the classical quadratic and PBM/mixed
  kernels with every constraint relaxed; the logdet modes, kept-hard
  constraints and the elastic mode stop at feasibility and report
  `:feasibility_completed` with the residual snapshot instead. The
  residuals (scaled and original units) are stored on the workspace state.

- **Explicit termination statuses (breaking)**: `AugLagResult.status` now
  reports the termination reason: `:kkt_converged`,
  `:feasibility_completed`, `:iteration_limit`, `:max_time`,
  `:infeasible_stationary`, `:inner_failure`, `:user_stopped`,
  `:numerical_error`. The old `:infeasible` verdict is renamed
  `:infeasible_stationary`: the penalty-gradient test is only first-order
  stationarity of the violation measure (it can hold at local maxima or
  saddles, e.g. `x²−1` at `x = 0`) and is not a feasibility certificate
  for nonconvex constraints.

- **Transactional objective/violation filter (correctness)**: the outer
  filter now stores state-independent `(f/fscale, ‖violation‖∞)` pairs
  with additive objective margins (negative objectives and large offsets
  can no longer reverse the acceptance logic) and multiplicative violation
  margins. Acceptance is transactional — a rejected or blown-up trial is
  discarded outright, the current point is blocked in the filter and the
  penalty escalates from there; a step whose objective does not decrease
  enough blocks its departure point (Ipopt-style filter augmentation). The
  watchdog reference is now the scaled objective with an additive,
  scale-aware slack.

- **Anderson residual on the projected map**: the inequality Anderson
  history records the projected-map residual `max(0, λ+θρw·g) − λ` instead
  of the unprojected increment, so the old multiplier is reconstructed
  exactly when the projection is active.

- **Restoration-point consistency**: when a restoration point is reported,
  the equality multipliers are re-estimated there and the final residual
  snapshot is recomputed at the reported point, so results never combine
  incompatible primal-dual states. The PSD multipliers `Y` are saved in the
  workspace state and warm-continued when the block structure matches.

- **PSD cone residuals**: the projected-ALM extension now reports cone
  primal infeasibility, the relative multiplier projection residual
  `‖Y − Π(Y−ρP)‖/max(‖Y‖,1)`, the complementarity `|⟨Z, P(x)⟩|` and the
  stationarity contribution `−DP(x)·Z` with the effective dual
  `Z = Π(Y−ρP)`. For the logdet penalty modes the kernel is now a smooth
  spectral C² extension (`ψ(λ) = −log λ` for `λ ≥ δ` with matched
  quadratic extension below), defined and continuous on all of `Sym(n)`;
  its implied dual `(1/ρ)V diag(g(λ))Vᵀ` feeds both the multiplier update
  and the residual hook.

- **Review fixes**: KKT residuals are evaluated against the pre-update
  multiplier/penalty state (no double-counted `ρ·c̃` at high penalty);
  `weights` are copied, independent per kind and one entry per relaxed
  group ordered equalities-then-inequalities; the default
  `sub_options = nothing` no longer injects `tol = 1e-8`, so
  `sub_tol_schedule` and `first_sub_tol` are active by default (external
  sub-solvers get default options with the scheduled tolerance too); the
  KKT gate checks cone complementarity and box violation; kept-hard
  stationarity is lifted by `fscale`; warm continuation rescales carried
  multipliers by the objective scale and validates group dimensions,
  penalty mode, curvature and `h0`; the PBM barrier coefficient follows
  the current penalty unless `pbm_adaptive`; `_raw_violation` and the
  restoration phase cover semidefinite and kept-hard constraints; the
  scaling and restoration finite-difference probes stay inside the box and
  skip non-finite (out-of-domain) evaluations; restored points are
  re-gated before `:kkt_converged` is claimed; the
  split-secant penalty model follows the current `ρ`; hybrid/exact JuMP
  Hessians use evaluator row offsets covering kept/interleaved blocks;
  the `w_max` weight cap follows the current `ρ`; `auto_rho_init`
  balances the scaled gradient; the `:default` schedule uses the
  documented `ρ^-0.9` for `η`; `h0 = :penalty` implements the documented
  `(1+ρ)⁻¹` inverse base; the two-way update evaluates the pre-tightening
  `η`; watchdog/filter bookkeeping is fully transactional; infeasibility
  detection is restricted to the constraint sets it can see; the box
  barrier bound-push stays inside narrow boxes; the PBM multiplier update
  guards its barrier denominator; `ρ_history` records every outer
  iteration; option/input validation was extended (including
  `rho_max ≥ rho_init`, `DiagonalPreconditioner` positivity, relaxed
  index validation, `_cg_solve!` curvature guards, normalization timer
  `_init_multipliers` at the start point).

- **Sub-solver (`QuasiNewtonAlg`) fixes**: preconditioned Steihaug CG uses
  the correct `α = z·r / p'Bp` (with indefinite-preconditioner fallback)
  and a scale-relative residual floor instead of the absolute `‖r‖² <
  1e-14` cutoff that returned zero steps for small-gradient scaled
  objectives; exact-Hessian models refresh on the `:tron` path; the TRON projected
  line search uses the model gradient at the Cauchy point; the predicted
  reduction includes the Levenberg `τI` term; `soc` is formulated
  consistently around the rejected trial; `:wolfe` implements a real
  strong Wolfe line search; L-SR1 rejects zero update vectors (no NaN);
  dense BFGS falls back on a failed Cholesky and validates `form`;
  structured BFGS applies the full dense update to dense containers and
  validates `form` at construction; the compact L-BFGS/dense/structured
  factorizations are cached between updates; `_tron_pcg` runs exactly
  `cg_maxiter` face iterations; `_tron_cauchy` returns early at a
  stationary point; the driver projects the start, exits immediately when
  stationary, sets `maxiter_reached`/`fcalls` truthfully, and validates
  `delta0`/`tol`/`max_iter` plus curvature/globalization combinations
  (Newton/FD-gradient/composite/split-secant models require a trust
  region).

- **SQSDP rebuild**: the subproblem is the quadratic model of the
  augmented Lagrangian merit with multiplier-aware merit; linearized
  scalar constraints use frozen Jacobians; semidefinite blocks are
  linearized by exactly linear directional-derivative maps (precomputed
  per outer iteration); block/chordal constraints are supported; original
  box bounds are intersected with the trust region and included in the
  merit and violation; trial steps leaving the PSD cone are backtracked;
  sub-solver capabilities are checked; options are validated; results
  carry a `status` (`:kkt_converged` is the default success criterion,
  `:feasibility_completed` with `stop_kkt = false`). Multipliers are
  recovered from the stationarity least-squares at the accepted iterate
  (μ free, λ ≥ 0 on active rows, Z ⪰ 0, box-projected residual), because
  the hard linearized constraints pin active iterates to the boundary
  where the projected-AL dual map is the identity.

- **Sub-solver extensions**: NLopt `_set_sub_tol` zeroes the relative
  stopping criteria so the scheduled absolute tolerance actually governs
  the subproblem; MMA options are reconstructed by copying every field
  (no hard-coded 1.x field list).

- **Docs**: option keywords in `docs/src/options.md` use the actual ASCII
  names and document all five penalty modes and the kept-hard fallback;
  the semidefinite example runs (single-vector variables); `subsolvers.md`
  uses `globalization`/`delta0` and `NonconvexAugLagLab.reset!`; the
  theory page's base-operator, TRON keyword and PBM statements are
  corrected.

- **Third-pass correctness/robustness fixes**:
  - PBM barrier `-b log(1 - λg/b)` on the feasible side now matches its
    multiplier update `λ/(1 - λg/b)` on the barrier branch (no clamping),
    with strictly feasible rows pruned to zero by the active-set
    projection (so inactive multipliers vanish as in the PHR map and the
    effective dual is consistent across the objective, update and KKT
    residual); PBM/mixed now pass the complete KKT gate. Elastic slack
    bounds are configurable (`elastic_bound`, default `1e3`).
  - The logdet semidefinite option is a documented smooth log-det interior
    barrier with its derivative-implied dual; the linear `⟨Y,P⟩` term that
    cancelled the barrier gradient is removed.
  - The two-level inner loop stages its PSD multiplier updates on a copy
    (committed only for an accepted outer trial) and the KKT snapshot uses
    the committed subproblem multipliers.
  - Warm continuation no longer overwrites user-supplied weights and
    refreshes the L-BFGS/SR1 memory and penalty-scaled base diagonal;
    `qn_outer_reset` (`:never`/`:penalty`/`:always`) can drop the stale
    secant history across outer AL objectives and refresh the penalty-scaled
    base when a reset occurs (keeping the carried base matched to the
    retained history by default preserves the AC-OPF trajectory).
  - Restoration column scaling uses one AD Jacobian per differentiable
    block with a box-clipped finite-difference fallback only for
    non-differentiable/out-of-domain blocks, instead of probing every
    block at every coordinate.
  - `QuasiNewtonAlg`: results now carry a populated `ConvergenceState` and
    a real `Tolerance`; dense/structured BFGS factorizations validate their
    cached matrix copy against direct user mutations; reference TRON uses
    the projected-gradient initial radius, reports small-step/negative-
    prediction statuses, and constrains the reduced-CG step by the total
    displacement `‖s + w‖ ≤ Δ`; TRON Hessian products, reduced CG, and the
    composite/split-secant `update!`/`apply!` reuse scratch buffers.
  - `SQSDP`: dual recovery uses a Barzilai–Borwein step with backtracking,
    computes the block directional derivatives once per iteration inside a
    domain guard, and builds the QP objective matrix-free through
    `CustomGradFunction` (no dense `n×n` Hessian materialization); scalar
    JuMP-converted constraint blocks are covered by tests.
  - MMA option updates copy the mutable options object with a type-stable
    `tol` replacement instead of dynamic field reconstruction.

- **Follow-up robustness/performance fixes**:
  - PBM KKT residuals use the current `ρ·w` barrier coefficient in
    non-adaptive mode (the stale initial `b_ineq` was previously passed);
    regression test added.
  - Two-level PSD multiplier staging is cleared when an accepted trial is
    discarded/replaced by restoration, so `Y`/`Y_snap` cannot commit
    discarded inner-loop multipliers.
  - TRON rejects non-finite trial objectives/predictions and non-finite
    radius ratios by shrinking the trust region instead of poisoning `Δ`
    with NaN.
  - Scratch buffers for composite/split-secant curvature are now pooled,
    so nested/reentrant `apply!`/`update!` calls cannot corrupt active
    buffers; L-BFGS `solve!`/`apply!`, Steihaug CG, and TRON projected CG
    reuse workspaces; restoration uses sparse Jacobians where available;
    SQSDP avoids trajectory storage when `keep_all=false`, caches the
    matrix-free curvature action between value/gradient calls, and hoists
    the block domain guard out of the dual-recovery loop.
  - QuasiNewton results count gradient/Hessian objective evaluations in
    `fcalls`, track `f_increased`, and report TRON small-step convergence
    consistently; `delta0` semantics for `:tron` documented.
  - Removed dead SDP `_sd_logdet`/rrule code and the unused `Y` argument of
    the logdet term; MMA option updates fall back cleanly when a custom
    `Tolerance` has a different concrete parameterization.

- **Remaining review fixes**:
  - Two-level staged PSD multipliers are committed only when the full
    trial (alpha = 1) is accepted; backtracked trials no longer commit
    multipliers computed at the full trial.
  - `CompositeHessianApprox.update!` passes a fresh corrected secant pair
    to arbitrary extension `update!` implementations (pooled buffers are
    used only as internal outputs), and L-BFGS `solve!`/`apply!` workspaces
    are pooled for reentrant/allocation-free use.
  - TRON additionally guards non-finite trial directions and non-finite
    predicted reductions, rejecting/shrinking those steps separately from
    valid nonpositive-prediction exits.
  - SQSDP dual recovery guards per-block gradients with an AD + finite-
    difference fallback, caches small-block symmetric basis gradients so
    line-search trials do not rerun reverse AD, and uses a merit
    backtracking line search along the trial direction (with PSD
    interiority).
  - The accepted point's scaled constraint values are reused across the
    multiplier update, Anderson residual, spectral penalty update and KKT
    residual evaluation.
  - PBM uses the C² Ben-Tal–Zibulevsky quadratic-log kernel with
    `b = u²/r`: value and first/second derivatives match the PHR branch at
    `g = 0` for active rows, the effective multiplier decays quadratically
    on inactive rows without the `-ctol` pruning heuristic, and adaptive
    PBM targets `min(1e-2, kkt_tol)`.
  - `AugLagResult` and `SQSDPResult` now carry a `convstate`
    (`ConvergenceState`) snapshot alongside `status` (backwards-compatible
    constructors retained); restoration fallback reuses perturbation
    buffers.

- **Final robustness cleanup**:
  - PBM barrier/multiplier evaluation guards overflow for tiny multipliers
    (`log1p`/`0*Inf`), and adaptive PBM clamps with valid
    `min(1e-2, ρw) ≤ ρw` bounds.
  - SQSDP basis gradients use `M[i,j] + M[j,i]` (symmetric/exact for
    non-symmetric block evaluations), are built lazily only for blocks that
    become nonzero, and defer `_merit(x)` until an interior trial exists.
  - `convstate.kkt_residual` reports the worst active KKT component
    (stationarity, complementarity, cone residuals), and workspace states
    expose the same `convstate` object as the result.
  - TRON counts repeated non-finite trial rejections and exits instead of
    consuming the full iteration budget.
  - Removed the now-unused `feas_tol` KKT-evaluator argument; relaxed raw
    feasibility uses the cached scaled values; SQSDP result docs updated.


## 0.5.2

- **Sets support** (function-in-set constraints and set variables in the
  augmented Lagrangian): `AugLagAlg` relaxes `FunctionInSet` constraints
  (incl. `SetProduct` bundles with PSD, simplex and chance components) and
  handles `VariableInSet` blocks. The `_set_terms` ALM penalty has one
  analytic rule — the forward is a native loop over the bundle components
  (no traced per-component loops) and the pullback assembles the
  bundle-value cotangent natively (batched PSD rule + closed forms for
  the order/simplex components) and routes it through the bundle's own
  rule in the raw output's shape. Bundles with only eq/ineq components
  now optimize without the SDP extension loaded, and chance bundles
  (two-argument `f(x, ξ)`) pull back through the native scenario loop.
- Fix the violation-Jacobian signs of the set ALM (`EqualTo`/`Zeros` use
  `sign`, `GreaterThan`/`Nonnegatives` get their minus back) — the set
  penalty gradient was sign-flipped for these components.
- A NonconvexUno extension forwards the ALM's adaptive subproblem
  tolerances to the Uno sub-solver.

## 0.5.1

- Docs: the logo now appears only in the sidebar, not in the page body.
## 0.5.0

- **Breaking**: the `tron_cauchy` option is removed. The reference TRON
  (`globalization = :tron`, see below) always computes its projected-Cauchy
  starting point; the old `tron_cauchy = true` toggle was inert in the
  rewritten solver, and the simple-TRON stack it belonged to is gone.

- **Reference TRON (opt-in)**: `globalization = :tron` now mirrors the
  JSOSolvers Lin–Moré structure — a safeguarded projected-Cauchy
  starting point (search parameter warm-started across iterations),
  projected CG on the free set with a reduced-gradient exit (`cg_tol`,
  default 0.1), a projected line search on the free face, and the
  TRONTrustRegion radius rules — and works with every curvature model
  (first-order quasi-Newton and exact-Hessian). Measured on the TopOpt
  local-stress single-level solve: no completion within 13 min vs the
  4.5 min `:trustregion` default (the per-step matvecs dominate on
  FEA-heavy constraints), so the default stays `:trustregion`.
- **Objective recovery (new default path)**: the accepted step's
  objective is recovered from the AL value and the captured scaled
  constraint values (`f = fscale·(L_ρ − penalty terms)`, Percival's
  recovery) instead of re-evaluating `obj(x)` — one fewer objective
  evaluation per outer iteration, and the violation norm reuses the
  same capture (the hot path evaluates each relaxed constraint once).
  Bit-for-bit trajectory-neutral on the TopOpt stress solve (266.9 vs
  264.6 s, same design).
- **Infeasibility detection (Percival's dual certificate)**:
  `AugLagResult` gains a backward-compatible `status` field; once the
  penalty is capped and the iterate is still infeasible, a vanishing
  unit-weight penalty-part gradient certifies `status = :infeasible`
  and stops the loop (classical quadratic mode).
- **Perf nits**: the relaxed-constraint violation helpers take the
  precomputed indices (no more `_subproblem` reconstruction per call),
  and the JuMP Gauss-Newton term reuses its matvec buffer. A candidate
  fix resetting η/ω on selective weight bumps was measured harmful on
  the stress default (53% slower) and reverted.
- **Spectral penalty update (opt-in)**: `AugLagOptions(spectral_rho = true)`
  replaces the two-way penalty decrease on good steps with a spectral
  (Barzilai–Borwein) update of the dual step, `ρ ← ‖Δc‖²/⟨Δc, Δy⟩` from
  the last two iterates, correlation-safeguarded and clamped to
  `[ρ/rho_decr, ρ·rho_incr] ∩ [rho_init/10, rho_max]`. Measured on the
  TopOpt local-stress single-level solve (current default config): 3.0%
  slower (272.6 vs 264.6 s) and a 1.3% heavier design (obj 0.0950 vs
  0.0938) — a straight loss, off by default. (An earlier 6.2%-faster
  measurement was against a fixed-tolerance configuration and does not
  carry over.)
- **Broyden dual-secant correction (opt-in)**: `AugLagOptions(dual_secant =
  true)` replaces the plain equality-multiplier ascent with a quasi-Newton
  step `y − C·(ρw·c)`, where `C` is the good-Broyden inverse secant model
  of the multiplier map's residual (the Birgin–Martínez "improving ultimate
  convergence" device), safeguarded back to the plain ascent when the model
  step exceeds twice its norm. Inert on the TopOpt local-stress problem
  (bit-for-bit identical: it has no relaxed equalities) — awaiting the
  AC-OPF measurement, off by default.
- **First-subproblem tightening (new default)**: `AugLagOptions(first_sub_tol
  = 1e-6)` solves the first subproblem to `min(sub_tol, first_sub_tol)` —
  the first inner solve selects the local basin the whole solve follows.
  Measured on the TopOpt local-stress single-level p=3 solve: the default
  `:eta` schedule plus this tightening reproduces the light-design
  trajectory of a fixed-`1e-6` subproblem tolerance bit-for-bit at 12.7%
  less wall-clock (264.6 vs 303.1 s, 11 outer iterations, obj 0.0938 vs
  0.0976 for the untightened schedule). Set `first_sub_tol = nothing` for
  the previous behavior.
- **Projected-gradient stopping for the built-in quasi-Newton solver (new default)**:
  `QuasiNewtonAlg(projected_stop = true)` terminates on the box-projected
  gradient norm — the correct stationarity measure when the optimum sits on
  a box bound, where the raw gradient does not vanish and the solver
  previously burned its iteration budget — and reports that projected norm
  as the KKT residual. Measured on the TopOpt local-stress single-level
  p=3 solve (80×20, 1600 stress constraints): bit-for-bit identical
  trajectory and solution at 7.2% less wall-clock (303.1 vs 326.7 s,
  11 outer iterations). Set `projected_stop = false` for the previous
  behavior.
- **Anderson acceleration on the inequality multipliers (opt-in)**:
  `AugLagOptions(anderson_ineq = true)` extends the depth-2 Anderson
  mixing from the equality block to the inequality multiplier map of the
  classical quadratic penalty (the unprojected update is mixed, the mix
  re-projected onto λ ≥ 0). Measured on the TopOpt local-stress
  single-level solve (current default config): a wall-clock wash
  (262.6 vs 264.6 s) with a 4.6% lighter feasible design (obj 0.0895 vs
  0.0938, reproduced exactly across configurations) and a marginally
  larger final violation (6.2e-6 vs 5.7e-6) — no time win, off by
  default; the opt-in "light-design recipe". With the new
  `anderson_depth = 5` the design is a further 0.2% lighter and the
  violation beats the default (obj 0.0893, viol 5.4e-6) at the same
  wall-clock.
- **`anderson_depth` and `first_sub_iters` options (new)**:
  `AugLagOptions(anderson_depth = d)` sets the Anderson mixing depth
  (default `2`, ≥ 1; `1` disables) for both multiplier maps;
  `AugLagOptions(first_sub_iters = k)` extends the `first_sub_tol`
  tightening to the first `k` subproblems (default `1`, ≥ 1). Measured
  on the TopOpt single-level solve: `first_sub_iters = 2` is bit-for-bit
  inert — the basin is selected by the first solve alone.
- **Hard constraints with the built-in sub-solver (new capability)**:
  `AugLagAlg()` now accepts partially-relaxed problems: kept (non-relaxed)
  equality/inequality constraints are folded into the built-in
  quasi-Newton subproblem as a smooth quadratic penalty with the new
  `hard_rho` option (default `1e3`, the ALM-for-relaxed /
  penalty-for-kept split) instead of erroring; kept semidefinite
  constraints still require an external sub-solver. Measured on the
  TopOpt local-stress single-level solve with the stress constraints
  kept hard: one outer iteration (132.7 s) with the expected hard_rho
  residual (max solid stress 5.7e-4 over the threshold, 2.2× heavier
  design) — the relaxed ALM is strictly better there; the path targets
  problems with a cheap-hard/expensive-soft constraint split.
- **Analytical Jᵀv-based subproblem gradient (opt-in)**:
  `AugLagOptions(analytical_gradient = true)` assembles the built-in
  subproblem's gradient as `∇f + Σ Jᵀv` (one vector-Jacobian product per
  constraint group, exposed via a ChainRules rrule; `ChainRulesCore` is
  now a direct dependency). Measured on the TopOpt local-stress
  single-level solve: bit-for-bit the same trajectory as the
  composed-AD path at 17.8% more wall-clock (311.6 vs 264.6 s) — the
  per-group reverse passes cost more than the single composed pass on
  this one-group problem; off by default, an architecture/robustness
  option for multi-group problems.
- **`max_time` and `on_iteration` options (new)**:
  `AugLagOptions(max_time = t)` stops the outer loop once the wall-clock
  budget is exhausted (no new subproblem started past it, the last
  completed iterate is reported); `AugLagOptions(on_iteration = f)`
  calls `f(iter, x, f(x), vnorm)` after every accepted outer iterate and
  stops the loop when `f` returns `true`.
- **KKT-complete stopping (opt-in)**: `AugLagOptions(stop_kkt = true,
  kkt_tol = t)` extends the convergence test from feasibility-only to
  stationarity + complementarity. Measured on the TopOpt local-stress
  single-level solve: at `kkt_tol = 1e-6` the stationarity test never
  fires within 100 outer iterations (the multiplier-error scale is
  ~ρ·viol) — the solve refines to viol 1.8e-8 in 1819.8 s instead of the
  264.6 s feasibility stop; opt-in, use a looser `kkt_tol` (≳ 1e-4) or
  bound the run with `max_time`.
- **Hybrid curvature (experimental, opt-in)**: `AugLagOptions(curvature =
  :hybrid)` sums the exact Gauss-Newton penalty terms `ρw·JᵀJ` of the
  relaxed constraint groups (matrix-free, active-set-restricted
  inequalities, via the new `GaussNewtonTerm`/`CompositeHessianApprox`
  interface) plus an L-BFGS model of the remainder — the first cut of
  the hybrid first/second-order curvature plan. Measured: on the TopOpt
  local-stress single-level solve the matvec cost dominates (no
  completion within 20 min vs the 4.5 min L-BFGS baseline); on Rosetta
  case5 the per-iteration convergence is much stronger than L-BFGS
  (viol 3.2e-2 vs 0.60 at 200 outer iterations) but the solve is still
  unconverged at 508 s vs 80 s for SR1 and 43.8 s for Newton — opt-in;
  the known cost fix is an exact-Jacobian matvec (JuMP evaluator /
  ForwardDiff) instead of the finite difference. With the exact sparse
  evaluator Jacobian for JuMP-converted blocks (two sparse matvecs per
  CG iteration): matches L-BFGS's wall-clock (230.9 vs ~219 s) at 15×
  better feasibility per 200 outer iterations (viol 3.9e-2 vs 0.60).
- **Second-order labels for the hybrid curvature (opt-in)**:
  `AugLagOptions(second_order = SecondOrderSelection(eq, ineq, labels))`
  selects which relaxed constraint groups contribute their exact
  multiplier-weighted curvature `μᵀ∇²c` (MOI Lagrangian-Hessian
  triplets) on top of the Gauss-Newton term. Together with the
  structured-secant composite update (the exact terms' curvature is
  subtracted from the secant pairs, so the L-BFGS models only the
  remainder — the fix that unblocked the outer loop), labeling all
  groups on Rosetta case5 converges to machine-precision feasibility in
  29 outer iterations / 34.3 s (viol 9.3e-14) vs 80 s for SR1 and
  43.8 s for Newton, at a 1.4% higher objective (f = 17808 vs the 17553
  optimum — a different feasible local solution). The remainder-only
  L-BFGS inverse was also measured as a Steihaug CG preconditioner and
  is deliberately not wired (it stalled the solve on case5).
- **Inexact Steihaug CG (opt-in)**: `AugLagOptions(inexact_cg = true)`
  passes the subproblem tolerance to the built-in trust-region solver as
  a relative CG residual tolerance (Dembo–Eisenstat–Steihaug). Measured
  on Rosetta case5 (hybrid + all labels): bit-for-bit the same
  trajectory at 3.6% less wall-clock (251.9 vs 261.4 s) — a small win,
  off by default pending the TopOpt characterization.
- **Split-secant and FD-of-gradient curvature (experimental, opt-in)**:
  `curvature = :split` maintains separate L-BFGS histories for the
  penalty part and the remainder with the structured-secant correction
  in gradient-difference form (no exact Hessians, any model);
  `curvature = :fdgrad` takes inexact-Newton steps from one-sided
  finite differences of the Zygote gradient with a `cg_maxiter` budget;
  `sub_options.precond = true` enables the L-BFGS two-loop as the CG
  preconditioner. All three lose on the TopOpt local-stress
  single-level solve (no completion within 40 / 15 / 28 min
  respectively vs the 4.5 min L-BFGS baseline — every per-step or
  per-CG-iteration extra evaluation is a full FEA adjoint there); the
  mechanics are unit-tested and the modes target problems with cheap
  constraint evaluations.
- **Practical relative subproblem tolerance (opt-in)**:
  `AugLagOptions(sub_tol_schedule = :relative, sub_tol_rel = τ)` sets the
  inner tolerance proportional to the current constraint violation
  (`clamp(τ·v_prev, 1e-10, 1e-2)`, Eckstein–Silva). Measured on the TopOpt
  local-stress single-level solve: bit-for-bit the same trajectory as the
  `:eta` schedule at 3% more wall-clock (290.9 vs 282.2 s) — no win, so
  `:eta` stays the default. The duplicate `_set_sub_tol`/`_sub_tol_value`
  definitions inside `optimize!` were removed along the way (the inner
  copies shadowed the module-level ones).
- **Relaxed multiplier step (opt-in)**: `AugLagOptions(multiplier_relax =
  true)` scales each dual increment by the achieved-accuracy ratio
  `θ = clamp(sub_tol/‖res‖, 0.1, 1)` of the subproblem stationarity
  residual (Eckstein-style adaptive relaxation), so loose inner solves
  cannot poison the multipliers with a full step. Measured on the TopOpt
  local-stress single-level solve: 2.1% slower (309.5 vs 303.1 s) but a
  2.1% lighter feasible design (obj 0.0918 vs 0.0938) with marginally
  better feasibility — a small quality-for-time trade, off by default.

## 0.4.1

- Docs: package-name section titles and left-aligned logos (no code changes).

## 0.4.0

- **Adaptive subproblem tolerance for every sub-solver** (default): the new `sub_tol_schedule = :eta` loosens the inner tolerance as the outer feasibility target tightens (`clamp(η², 1e-6, 1e-2)`), 28% faster than the old schedule on TopOpt stress with 4.8× tighter final feasibility. External sub-solvers receive the per-iteration tolerance through their options via the new package extensions (`_set_sub_tol`): Ipopt (`tol`), MMA (`Tolerance`) and NLopt (`ftol_abs`/`xtol_abs`).
- **`sub_options.tol` is now honored for the built-in QN** (previously silently ignored) and overrides the schedule.
- **Exact Hessians for plain ALM subproblems on JuMP models**: with the Ipopt sub-solver, the subproblem Lagrangian Hessian is assembled from the MathOptInterface evaluator (requires NonconvexIpopt 0.9 and NonconvexCore 2.2.8).
## 0.3.0

- **Proximal regularization (opt-in)**: `AugLagOptions(prox = τ)` adds
  `τ/2‖x − x̄‖²` to the AL subproblems. 10% faster on Rosetta case5 with
  slightly better feasibility (151.7 vs 169.2 s, viol 0.584 vs 0.599); on
  TopOpt local-stress the single-level solve is 32% faster and more
  feasible but converges to a heavier design (anchor bias), while the
  3-stage SIMP continuation wins outright: 2.7× faster (204 vs 560 s) and
  a lighter final design (obj 0.186 vs 0.187) at viol 5.3e-9 — opt-in.
  Prox composes with every penalty mode and with `curvature = :sr1`; the
  `curvature = :newton` subproblems now add the τI term to their exact Hessians.
  Combinations measured on Rosetta case5: prox+PBM is 13% faster with a
  lower f but less feasible (159.5 s, viol 0.524 vs 183.4 s, 0.399);
  prox+SR1 is 27% faster but far from the optimum (f = 14187, viol 0.158
  vs f = 17576, viol 0.016) — not recommended.
- **L-SR1 subproblem curvature (opt-in)**: `AugLagOptions(curvature = :sr1)`
  uses limited-memory symmetric rank-one for the trust-region subproblems.
  Massive Rosetta case5 win (80 vs 219 s, viol 0.016 vs 0.60) but slower on
  TopOpt — opt-in, L-BFGS stays the default.
- **Auto rho_init calibration (opt-in)**: `AugLagOptions(auto_rho_init = true)`
  calibrates the initial penalty from ‖∇f(x0)‖ / ‖c̃⁺(x0)‖. Wins Rosetta
  case5 (viol 0.34 vs 0.60 at 200 outer iterations) but loses TopOpt
  (near-feasible starts → over-large penalty); opt-in, off by default.
- **Ipopt-style restoration trigger (opt-in)**: `AugLagOptions(restore = true,
  restore_stall = k, restore_tol = t, restore_tol_mode = :relative|:absolute,
  restore_prox = τ)` enters the feasibility-restoration phase not only on
  subproblem blow-ups (existing `restore`) but also when feasibility
  stalls: the violation improves by less than `restore_tol` (relative or
  absolute) over `restore_stall` outer iterations. The restoration
  minimizes the raw squared violations over the box with the built-in
  quasi-Newton driver, in the formulation-scaled variables (diagonal
  inverse premultiplier from the JᵀJ diagonal), with an optional
  per-variable pseudo-Huber anchor (`restore_prox`); the restored point
  replaces the iterate, the equality multipliers are re-estimated there,
  and the most-feasible point (restoration or final iterate) is reported.
  Measured on Rosetta AC-OPF case5: viol 0.60 → 1.6e-6 with f = 17858
  (the true optimum) at ~1.8× the default time — a decisive opt-in win
  (both tolerance modes). On the TopOpt SAND tutorial it fires but cannot
  close the equilibrium gap (first-order KᵀK conditioning wall; the
  nested solve is the documented NAND fix); `restore_stall = 0` (default)
  keeps the blow-up-only trigger.
- **Breaking (unreleased branch)**: the `QuasiNewtonAlg` step-strategy option
  is renamed `linesearch` → `globalization` (the values include
  `:trustregion` and `:tron`, which are not line searches). The
  `AugLagOptions.sub_options` named tuple forwards `globalization` now.
- **Breaking (unreleased branch)**: `sub_approx` is renamed `curvature` and
  subsumes the old `newton` flag — the curvature models are now
  `curvature ∈ (:lbfgs, :sr1, :newton)` (`AugLagOptions(newton = true)`
  becomes `AugLagOptions(curvature = :newton)`). The Greek option names
  are ASCII-ified: `ρ_init/ρ_max/ρ_incr/ρ_decr/auto_ρ_init` →
  `rho_init/rho_max/rho_incr/rho_decr/auto_rho_init`, `η₀` → `eta0`,
  `ω₀` → `omega0`, `elastic_μ` → `elastic_mu`, and the
  `QuasiNewtonAlg` trust-region radius `Δ0` → `delta0`.

- **Defaults updated from the Rosetta measurements**: `outer_schedule = :bm`
  and `sub_tol_schedule = :eta2` are now the defaults (16% faster each on
  Rosetta case5 with the same or better feasibility; `:bm` also 13% faster
  on the TopOpt single-level solve). The box barrier is automatic by
  subproblem order (`box_barrier = missing`): on with `curvature = :newton`, off
  with the first-order subproblems. Confirmed on the TopOpt local-stress
  benchmarks (first-order, PR #356 subproblem budget): 14% faster on the
  single-level p=3 solve (11 vs 13 outer iterations) and 4% faster with a
  lighter feasible design on the SIMP continuation, no feasibility
  regressions.

- **Nonmonotone watchdog (opt-in)**: `AugLagOptions(watchdog = true)`
  adds a Birgin–Martínez-style nonmonotone acceptance test to the outer
  loop — a step is accepted only when its AL merit does not exceed the
  recursive-mean reference `f̄ ← (1−τ)f̄ + τ·merit` (`watchdog_tau`, default
  0.5; the reference starts at the first accepted merit and is frozen on
  rejected steps so persistent failures escalate the penalty), with an
  optional relative slack `merit ≤ (1 + watchdog_tol)·f̄` (`watchdog_tol`,
  default 0.0). Combined with `filter = true`, both tests must pass.
  Measured mixed: inert on the TopOpt local-stress problem (bit-for-bit
  identical trajectories) and a wash on Rosetta case5, but on Rosetta
  cases 14/118 it hurts — with merit-increasing subproblem steps the
  watchdog rejects them outright and the iterate can freeze (case118 ends
  at the start point, f = 0, viol 23 vs 0.62 for the default). A positive
  `watchdog_tol` relaxes the rejection and is the intended setting for
  such problems. Kept as an opt-in safety net.
- **Outer tolerance schedule (opt-in)**: `AugLagOptions(outer_schedule = :bm)`
  switches the feasibility/accuracy targets to the Birgin–Martínez
  complexity scaling (both tighten with the full `1/ρ` factor on good steps
  and reset with `1/ρ` on escalation) instead of the default gentler
  `ρ^-0.9` / `ρ^-0.1` exponents. Measured consistently faster: on the
  TopOpt local-stress single-level `p = 3` solve it converges in 11 vs 13
  outer iterations (312 vs 360 s) at a slightly worse final accuracy, and
  on Rosetta AC-OPF case5 it is 16% faster with marginally better
  feasibility. Also re-measured on Rosetta case5 (300 outer iterations):
  `sub_tol_schedule = :eta2` is 16% faster with the identical trajectory,
  and `penalty = :pbm` / `:mixed` make better feasibility progress than
  `:quadratic` (viol 0.334 vs 0.369) at ~8% less time — the opposite of
  the TopOpt measurement, so `:quadratic` stays the default.
- **Newton subproblem solves (experimental, opt-in)**:
  `AugLagOptions(curvature = :newton)` uses exact Hessians for the AL
  subproblems — from the MathOptInterface evaluator for JuMP-converted
  models (with a stale-Cholesky-preconditioned Steihaug CG), from AD
  otherwise. Measured on Rosetta AC-OPF case5 with `rho_init = 100`:
  converges to `viol = 1e-6` in 86 s while the L-BFGS subproblem solves
  stall at viol ≈ 0.34 after 268 s; with the automatic box barrier it
  converges in 13 outer iterations (10.9 s warm) to the exact optimum at
  an O(μ)-floor bound bias.
- **Adaptive PBM barrier (opt-in)**: `AugLagOptions(pbm_adaptive = true)`
  tracks each inequality group's barrier coefficient to the complementarity
  of its implied duals instead of the global penalty. Measured on Rosetta
  AC-OPF case5: ~10% faster (256 vs 284 s) at the same feasibility.
- **Restoration phase (opt-in)**: `AugLagOptions(restore = true)` recovers
  from subproblem blow-ups with a feasibility-only solve (squared
  violations of the relaxed constraints over the box) instead of reverting
  to the previous point — validated by a NaN-returning subsolver test
  (recovers the feasible point [0.5, 0.5] instead of staying at x0).
- **Box-barrier subproblems (experimental, opt-in)**:
  `AugLagOptions(box_barrier = true)` barrierifies the subproblem's box
  bounds Ipopt-style (log barrier with a C² extension, κ-driven μ
  adaptation, bound-push initialization), with the hard box still projected
  (fraction-to-boundary at τ = 1). Measured on Rosetta AC-OPF case5 with
  `curvature = :newton` and `rho_init = 100`: converges in 12 outer iterations (43.8 s)
  to f = 17553 (the true optimum) at viol 3.5e-8. Second-order only: with
  the first-order (L-BFGS) subproblems it degrades feasibility on case5
  (viol 0.66 vs 0.40). The Steihaug CG also gained inertia-driven
  regularization (τ grows faster after negative-curvature rejections;
  neutral on the measured benchmarks, kept as the Ipopt-correct mechanism).
- **SQSDP (experimental, first cut)**: `SQSDPAlg` / `SQSDPOptions`
  implement sequential quadratic semidefinite programming (Freund-Jarre-
  Vogelbusch style): at each iterate the constraints are linearized (the
  semidefinite one becomes an LMI) and a QP-with-LMI subproblem is solved
  for the step by an injected sub-solver (e.g. `BarrierAlg(IpoptAlg())`),
  globalized by the AL merit with L-BFGS curvature. First-cut verdicts:
  on the BMI it finds the most stable closed loop of all the sd algorithms
  (λ = −1.14 vs −0.82/−1.07) but is slow (barrier-Ipopt subproblems), and
  on the covariance MLE it lands short (f = 56.1 vs f* = 28.7) — exact
  second-order curvature and a faster LSDP sub-solver are the known next
  steps.
- **Two-level semi-proximal inner loop (experimental, opt-in)**:
  `AugLagOptions(two_level = true)` alternates the sd multiplier projection
  with prox-augmented subproblem solves (SDPNAL+-style sPADMM adapted to
  nonlinear `P(x)`). Measured: 12× faster on the N=8 covariance MLE (1.9 vs
  23.2 s, same 1.3e-8 accuracy) and 2.7× faster on the BMI (5.7 vs 15.6 s,
  more stable closed loop).
- **Logdet sd kernels (experimental)**: `penalty = :logdet` and
  `:mixed_logdet` replace the projected quadratic semidefinite penalty with
  the logdet nonlinear rescaling `φ(P) = -(1/ρ) logdet P + ⟨Y, P⟩`
  (Polyak–Teboulle / Kočvara–Stingl modified barrier for the PSD cone,
  clean-room), with the multiplier update `Y ← Π_{S₊ⁿ}(P⁻¹/ρ)` and a
  projected-quadratic fallback outside the cone. Measured on the N=8
  covariance MLE: both converge but land short of the projected quadratic
  (|f-f*| = 0.39 vs 1.3e-8) — the barrier fixed point needs
  complementarity-aware multiplier updates; kept experimental until that
  is added.

## 0.2.10

- Fixed the elastic-mode Anderson acceleration residual: the slack is now included (`ρw(c − s)`), matching the fixed-point map actually being iterated.
## 0.2.9

- Removed a stray planning note from the `AugLagOptions` docstring;
  restructured NEWS.md (newest-first order, no `v` prefixes, added the
  missing 0.1.5-0.2.1 entries).

## 0.2.8

- **100% test coverage** of src/ and the SDP extension: regression tests
  for every option branch (scaling, h0, sub_tol_schedule, selective,
  safeguard, two_way, levenberg, tron_cauchy, elastic + PBM/mixed
  inequality terms, LS-multiplier CG sweeps, TRON negative curvature,
  Cauchy refine fallback and path search, damped-secant guards, structured
  and dense BFGS solve/update paths), plus unit tests for the extracted
  penalty-update helpers.
- **StructuredBFGSApprox seeds the identity** on its structural pattern:
  the previous zero start made every secant update skip (s^T Bs <= 0), so
  the approximation silently degraded to the steepest-descent fallback.
- Removed two unreachable branches (the DenseBFGS solve! Cholesky
  fallback - the update keeps the matrix positive definite - and a dead
  case in the TRON quadratic root helper).

## 0.2.7



- **`h0` default reverts to `:penalty`** (the diagonal `1/(1+ρ)` scaling).
  Re-measured on 0.2.6: `:identity` is 12% slower on single-shot TopOpt
  solves for a ~1% better objective and better PGLib case5 feasibility,
  and on a warm 6-step SIMP continuation it is 9% faster but loses 21% of
  the final objective with a 3x larger stress violation - by the
  faster-only-if-almost-same-accuracy rule, `:penalty` wins both settings
  once the continuation is included.

## 0.2.6



- **L-BFGS base operator defaults to the identity** (`h0 = :identity`; the
  penalty-scaled diagonal remains as `h0 = :penalty`). Re-measured on the
  fixed 0.2.5 code: slightly better TopOpt stress objective (-0.23808 vs
  -0.23559) and better PGLib case5 feasibility (gap 0.10 vs 0.12,
  violation 1.02 vs 1.14) at +12% TopOpt wall-clock.
- **New toggles for the accepted defaults** (each default `true` unless
  noted): `filter`, `stall_retry`, `selective`, `safeguard`, `two_way`,
  `levenberg`, plus `sub_tol_schedule = :fixed | :eta2` and
  `tron_cauchy = false` (Lin-More Cauchy fallback for the TRON option).
  Re-measured: removing the selective weights costs ~79% TopOpt
  wall-clock, removing the safeguard degrades PGLib case14 (gap 0.19 ->
  0.28), removing the Levenberg damping trades speed for quality; the
  filter, stall retry and the two-way rho decrease are inert on the
  measured benchmarks (kept as safety nets).
- `sub_options` now forwards `reset`, `nonmonotone` and `soc` to the
  built-in sub-solver.

## 0.2.5



- Fix the elastic-mode filter backtrack: it evaluated the constraint
  violation on the slack-augmented vector, crashing any model whose
  constraint functions index the variable vector by position
  (e.g. the TopOpt SAND tutorial model).

## 0.2.4



- **Label-based relaxation selection:** `RelaxConstraintSelection(labels = ...)`
  relaxes every constraint whose `flags` contain one of the given labels
  (set with `add_ineq_constraint!(m, f, s; flags = [:relax])`), independently
  of the kind selection.
- Fixes: L-BFGS direct Hessian matvec, label normalization, Anderson residual
  blending, first-iteration failure fallback, dense-BFGS nonpositive sᵀBs
  guard, early gradient-convergence stop in the sub-solver driver.

## 0.2.3



- **TRON inner solver (`sub_options=(; linesearch=:tron)`, opt-in):** a
  projected-CG trust-region step with active-set identification on the
  bound-constrained AL subproblem. ~32% faster than the default
  `:trustregion` on the TopOpt local-stress benchmark; `:trustregion`
  remains the default.
- **`warm_continue` option:** reuse the previous run's final iterate,
  multipliers (rescaled to the new constraint scales), per-group penalty
  weights and quasi-Newton curvature when `optimize!` is called again on the
  same workspace - e.g. across SIMP continuation stages. `ρ`, `η`, `ω`, the
  filter and the Anderson history re-initialize from the new options; a
  structure mismatch falls back to a cold start. Pays off when the parameter
  changes between solves are small: on the TopOpt local-stress benchmark a
  fine 6-step SIMP schedule ended 21% faster and with a better design than
  cold restarts, while a coarse 3-step schedule traded a better design for
  comparable-or-higher wall-clock.
- **Warm-started L-BFGS across AL outer iterations** (`memory=50`,
  `reset=false`), penalty-scaled diagonal preconditioner, Fletcher-Leyffer
  filter globalization, Anderson acceleration (depth 2), Levenberg damping,
  stall retry, selective penalty weights, safeguarded multipliers, elastic
  mode (opt-in).
- NonconvexIpopt compat widened to `0.7, 0.8`.

## 0.2.2



- **Scaling (default on):** the relaxed constraints are normalized by their
  gradient magnitudes and the objective by its initial magnitude
  (Curtis–Jiang–Robinson style), so the penalty applies to balanced,
  unit-scaled violations. This removes the ill-conditioning that made the
  classical scheme diverge on problems like AC-OPF.
- **Least-squares multiplier initialization is now the default** for equality
  constraints.
- **Blow-up guard:** subproblem iterates with non-finite or exploding
  violations are discarded and the penalty is escalated instead of poisoning
  the multipliers.
- **Thorough built-in subsolver defaults:** the quasi-Newton subproblem solver
  now defaults to `max_iter = 800, tol = 1e-8` (configurable through
  `sub_options`).
- **Two-way penalty update** (Curtis et al.) backs the penalty down once
  feasibility is nearly attained.

## 0.2.1


- **Block semidefinite constraints** in the projected augmented
  Lagrangian: vector-of-matrices `BlockSDConstraint`s are handled with
  per-block projections and multipliers.

## 0.2.0


- NonconvexCore 2 with strict solver capability declarations.
- Documentation and test coverage of all the ALM options, penalty modes and
  quasi-Newton variants; tests migrated to TestItems with JET, Aqua and
  formatting quality gates.

## 0.1.6


- Widened the compat bounds and adapted the code to Optim 2 and
  IntervalArithmetic 1 APIs.

## 0.1.5


- Fixed AugLag2 equality handling, empty residuals and iteration
  counters, with regression tests for equality rejection and unconstrained
  models.

## 0.1.4



- Fixed invalid stdlib compat bounds (`LinearAlgebra = "1.12.0 - 1"`) that
  accidentally shipped in 0.1.3 and made the package uninstallable on
  Julia 1.10/1.11 (users silently resolved to 0.1.2).
- Requires Julia 1.10+.
