# Adaptive subproblem tolerance for the MMA sub-solvers: the augmented
# Lagrangian's sub_tol_schedule sets the `Tolerance` each outer iteration,
# so the inner solves follow the outer loop's accuracy needs.
module NonconvexAugLagLabMMAExt

using NonconvexAugLagLab
using NonconvexMMA: MMAOptions, MMA87, MMA02

function _mma_tol(tol)
    return NonconvexAugLagLab.Tolerance(; x=tol, fabs=tol, frel=0.0, kkt=tol, infeas=tol)
end

# Reconstruct the options by copying every field of the installed version
# with `tol` replaced: robust across the 1.x option-layout changes (no
# hard-coded field list).
function NonconvexAugLagLab._set_sub_tol(alg, o::MMAOptions, tol)
    names = fieldnames(MMAOptions)
    vals = map(n -> n === :tol ? _mma_tol(tol) : getfield(o, n), names)
    return MMAOptions(; NamedTuple{names}(vals)...)
end
function NonconvexAugLagLab._set_sub_tol(::Union{MMA87,MMA02}, ::Nothing, tol)
    return MMAOptions(; tol=_mma_tol(tol))
end

end
