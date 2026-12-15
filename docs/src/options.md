## Options

[`AugLagOptions`](@ref) controls the outer augmented Lagrangian loop:

| Option | Default | Meaning |
|---|---|---|
| `sub_options` | `nothing` | options for the sub-solver (or the built-in `QuasiNewtonAlg`) |
| `relaxed` | `RelaxConstraintSelection()` | which constraint kinds to relax (see below) |
| `penalty` | `:quadratic` | `:quadratic` (classical PHR ALM), `:pbm` (penalty-barrier-multiplier for inequalities) or `:mixed` (PBM for inequalities, quadratic for equalities); the experimental cone kernels `:logdet` / `:mixed_logdet` are also available (see below) |
| `rho_init` | `10.0` | initial penalty weight |
| `rho_max` | `1e10` | penalty cap (infeasibility detection) |
| `rho_incr` | `10.0` | penalty increase factor on insufficient progress |
| `rho_decr` | `10.0` | penalty decrease factor on successful multiplier steps (two-way adaptation) |
| `max_iter` | `1000` | maximum outer iterations |
| `ctol` | `1e-6` | feasibility tolerance |
| `eta0` | `0.5` | initial feasibility target of the subproblems |
| `omega0` | `1.0` | initial optimality target of the subproblems |
| `weights` | `nothing` | per-relaxed-group penalty weights, one entry per relaxed constraint group ordered equality groups first, then inequality groups (default: all ones) |
| `lsq_multipliers` | `true` | initialize equality multipliers from the least-squares stationarity residual (matrix-free CGLS on `Jv`/`Jᵀv` products only) |
| `scaling` | `true` | normalize relaxed constraints by their gradient magnitudes and the objective by its initial magnitude |
| `memory` | `50` | L-BFGS memory of the built-in sub-solver (one warm-started history across outer iterations) |
| `qn_outer_reset` | `:never` | drop the carried secant history across outer iterations: `:never`, `:penalty` (when `ρ` or a group weight changes, refreshing the penalty-scaled base) or `:always` |
| `elastic` | `false` | elastic ALM: relax equalities through slack variables |
| `elastic_mu` | `1e3` | slack penalty coefficient of the elastic mode |
| `elastic_bound` | `1e3` | box bound on the elastic slack variables |
| `warm_continue` | `false` | reuse the previous run's iterate, rescaled multipliers, weights and curvature when `optimize!` is called again on the same workspace |
| `stop_kkt` | `true` | complete KKT termination (see the status table in [Result](result.md)) |
| `kkt_tol` | `1e-6` | tolerance of the KKT residuals (scaled units) |
| `keep_all` | `false` | keep the trajectory of outer iterates in the result |

### Penalty modes

The `penalty` modes differ in how the relaxed *inequality* constraints
enter the augmented Lagrangian objective; relaxed equalities always use the
quadratic term.

```julia
# Classical quadratic ALM: the PHR kernel (‖max(0, λ+ρg)‖² − ‖λ‖²)/(2ρ),
# whose gradient IS the projected multiplier estimate max(0, λ+ρg)
options = AugLagOptions(penalty = :quadratic)

# PBM (Ben-Tal & Zibulevsky): C² quadratic-log barrier on the feasible side
# (φ = -(λ²/r) log(1 - r g/λ), derivative-matched to the multiplier update),
# PHR quadratic on the infeasible side (matching value/first/second
# derivatives for active multipliers at g = 0)
options = AugLagOptions(penalty = :pbm)

# Mixed: PBM for inequalities, quadratic for equalities
options = AugLagOptions(penalty = :mixed)

# Experimental cone kernel on the semidefinite blocks:
# :logdet (smooth log-det interior barrier) / :mixed_logdet (PBM + logdet)
options = AugLagOptions(penalty = :logdet)
```

### Relaxation selection

[`RelaxConstraintSelection`](@ref) selects which constraints are relaxed
into the augmented Lagrangian. Each entry is `true` (relax all of that
kind), `false` (keep all hard) or a vector of constraint indices (relax
those only). Box constraints are always handled by the sub-solver.

```julia
# relax all equalities and inequalities
RelaxConstraintSelection()

# keep equalities hard, relax everything else
RelaxConstraintSelection(eq = false)

# relax only the first inequality constraint
RelaxConstraintSelection(eq = false, ineq = [1], sd = false)
```

When `AugLagAlg()` is used without a sub-solver, kept (non-relaxed)
equality/inequality constraints are folded into the subproblem objective
as a smooth quadratic penalty with weight `hard_rho` and removed from the
sub-model so the box-only quasi-Newton solver accepts it; relaxed
semidefinite constraints still require a sub-solver that supports
semidefinite constraints. With an external sub-solver the kept constraints
are passed to it natively.
