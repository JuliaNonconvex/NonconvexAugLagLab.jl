## Semidefinite constraints

With `NonconvexSemidefinite` loaded, `AugLagAlg` additionally supports
semidefinite constraints through a projected augmented Lagrangian: the
constraint violation is computed through the PSD projection
(`project_psd`) and the multiplier update uses the projected multiplier
update of the PSD cone. A problem with a matrix-valued constraint is
modeled with `add_sd_constraint!`:

```julia
using NonconvexAugLagLab, NonconvexSemidefinite, LinearAlgebra

# min ‖X - A‖²_F s.t. X ⪰ 0 over the lower-triangular entries of X
A = [2.0 1.5; 1.5 1.0]
m = Model(x -> sum(abs2, decompress_symmetric(x[1:1], x[2:3]) .- A))
addvar!(m, fill(-5.0, 3), fill(5.0, 3); init=fill(1.0, 3)) # 1 lower + 2 diagonal entries
add_sd_constraint!(m, x -> decompress_symmetric(x[1:1], x[2:3]))
r = optimize(m, AugLagAlg(), fill(1.0, 3))
X = decompress_symmetric(r.minimizer[1:1], r.minimizer[2:3])
X  # ≈ the PSD projection of A
```

The semidefinite relaxation is controlled like the other constraints
through [`RelaxConstraintSelection`](@ref): `sd = false` keeps the
semidefinite constraints hard for the sub-solver, `sd = true` (default
when relaxing) folds them into the augmented Lagrangian. In the classical
quadratic mode the projection residual, cone complementarity and
stationarity enter the KKT residual snapshot (and the `:kkt_converged`
gate); the experimental `:logdet` / `:mixed_logdet` penalty modes use the
smooth log-det interior barrier (with its derivative-implied dual) on the
semidefinite blocks instead. See
[Theory](theory.md) for the derivation.

[`AugLagAlg`](@ref)`()` uses the built-in `QuasiNewtonAlg`, which relaxes
the constraints into the subproblem objective; kept (non-relaxed)
equality/inequality constraints are folded into the subproblem objective
as the smooth `hard_rho` penalty, while kept semidefinite constraints
require a sub-solver that supports them:

```julia
using NonconvexAugLagLab, NonconvexIpopt

alg = AugLagAlg(IpoptAlg())                       # Ipopt solves the subproblems
options = AugLagOptions(
    sub_options = IpoptOptions(max_iter = 100),   # sub-solver options
    relaxed = RelaxConstraintSelection(eq = false), # keep equalities hard
)
r = optimize(m, alg, [0.0, 0.0], options = options)
```


`SQSDPResult` carries the termination `status` and a `convstate`
(`ConvergenceState`) snapshot alongside `minimizer`/`minimum`; `keep_all =
true` stores the iteration trajectory.

## Function-in-set constraints

NonconvexCore 2.3 defines every constraint through the function-in-set
framework: `add_set_constraint!(model, f, set)` declares a (possibly
vector-valued) function `f` constrained to a set — `LessThan`,
`Nonnegatives`, a `SetProduct` of several sets, or a `PSDCone`. A single
bundle evaluation can feed a product of scalar bounds and semidefinite
blocks, which is the natural formulation for buckling-constrained
problems:

```julia
using NonconvexAugLagLab, NonconvexCore

# P(x) = K(x) + λ̄·Kσ(x) must stay positive semidefinite while the volume
# stays under the budget — one evaluation, one constraint, two components.
model = Model(x -> compliance(x))
addvar!(model, fill(xmin, m), fill(1.0, m))
add_set_constraint!(
    model,
    x -> ((sum(x) - V̄ * m) / (V̄ * m), K(x) + λ̄ * Kσ(x)),
    SetProduct(LessThan(0.0), PSDCone(n)),
)
```

The augmented Lagrangian handles the components of a set constraint as one
group: a single multiplier vector per constraint, one penalty evaluation
per bundle, and per-component scales. For the `PSDCone` components the
penalty runs on the **raw matrices** (the projected augmented Lagrangian
is scale-adaptive — its projection absorbs the matrix scale), while the
scalar components follow the same `scale_mode` scheme as the classical
constraints. The per-group `weights` cover the set groups after the
equality and inequality groups; `anderson_ineq`/`anderson_depth` accelerate
the set multipliers as well, and the KKT-complete stopping
(`stop_kkt = true`) includes the set-constraint stationarity and
complementarity terms.
