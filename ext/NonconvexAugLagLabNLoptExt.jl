# Adaptive subproblem tolerance for the NLopt sub-solvers: the augmented
# Lagrangian's sub_tol_schedule sets the absolute tolerances each outer
# iteration, so the inner solves follow the outer loop's accuracy needs.
# The relative tolerances are zeroed so a loose/default relative stopping
# criterion cannot stop the subproblem before the scheduled absolute
# tolerance is met (NLopt stops when ANY criterion is satisfied).
module NonconvexAugLagLabNLoptExt

using NonconvexAugLagLab
using NonconvexNLopt: NLoptAlg, NLoptOptions

function NonconvexAugLagLab._set_sub_tol(alg, o::NLoptOptions, tol)
    return NLoptOptions((; o.nt..., ftol_abs=tol, xtol_abs=tol, ftol_rel=0.0, xtol_rel=0.0))
end
function NonconvexAugLagLab._set_sub_tol(::NLoptAlg, ::Nothing, tol)
    return NLoptOptions(; ftol_abs=tol, xtol_abs=tol, ftol_rel=0.0, xtol_rel=0.0)
end

end
