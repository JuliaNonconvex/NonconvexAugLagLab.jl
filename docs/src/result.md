## Result

`optimize` returns an [`AugLagResult`](@ref) with the usual
`GenericResult`-style fields `minimizer` and `minimum`, plus `status` and
a `convstate` (`ConvergenceState`) snapshot. With
`AugLagOptions(keep_all = true)` the full outer-loop trajectory — one
`(x, objective, violation)` tuple per outer iteration — is available as
`r.trajectory`.

```julia
options = AugLagOptions(keep_all = true)
r = optimize(m, AugLagAlg(), [0.0, 0.0], options = options)
r.trajectory  # vector of (x, f(x), ‖v(x)‖∞) per outer iteration
```

### Status

`r.status` is the explicit termination reason as a `Symbol`:

| Status | Meaning |
|---|---|
| `:kkt_converged` | The full KKT residuals of the original model (feasibility, stationarity, complementarity, cone residuals) passed the tolerance gate. |
| `:feasibility_completed` | The violation passed `ctol` in feasibility-only mode (`stop_kkt = false`), or KKT stationarity is unverifiable (logdet cone barriers, kept-hard constraints without multipliers, elastic mode). |
| `:infeasible_stationary` | The iterate is a bound-projected stationary point of the violation measure at the capped penalty — a first-order condition, *not* a feasibility certificate for nonconvex constraints. |
| `:iteration_limit` | `max_iter` outer iterations were exhausted. |
| `:max_time` | The wall-clock budget `max_time` was exhausted. |
| `:inner_failure` | The final outer iteration's subproblem failed or was rejected (a blow-up revert with no restoration). |
| `:user_stopped` | The `on_iteration` callback requested termination. |
| `:numerical_error` | The reported point or its residuals are non-finite. |
| `:unknown` | The constructor default before a solve (backwards compatible). |

### Residual snapshot

The final residual snapshot — feasibility, stationarity, scalar and cone
complementarity in both the solver's internal scaled units and the model's
original units, plus the kept-hard residuals — is stored on the workspace:

```julia
vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
ws = Workspace(vm, AugLagAlg(), x0; options = AugLagOptions())
r = NonconvexCore.optimize!(ws)
ws.state.residuals   # NamedTuple: feas_scaled, feas_raw, stat_scaled, ...
ws.state.status      # the same symbol as r.status
ws.state.ρ_history   # the penalty value per outer iteration
```
