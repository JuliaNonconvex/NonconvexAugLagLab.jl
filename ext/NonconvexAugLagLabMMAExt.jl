# Adaptive subproblem tolerance for the MMA sub-solvers: the augmented
# Lagrangian's sub_tol_schedule sets the `Tolerance` each outer iteration,
# so the inner solves follow the outer loop's accuracy needs.
module NonconvexAugLagLabMMAExt

using NonconvexAugLagLab
using NonconvexMMA: MMAOptions, MMA87, MMA02

function _mma_tol(tol)
    return NonconvexAugLagLab.Tolerance(; x=tol, fabs=tol, frel=0.0, kkt=tol, infeas=tol)
end

# Copy the mutable options and replace only `tol`: type-stable for the
# concrete options type and robust across the 1.x option-layout changes
# (no hard-coded field list, and the user's options object is not mutated).
function NonconvexAugLagLab._set_sub_tol(alg, o::MMAOptions, tol)
    o2 = deepcopy(o)
    newtol = _mma_tol(tol)
    if newtol isa typeof(o.tol)
        setfield!(o2, :tol, newtol)
        return o2
    end
    # Fallback for a user-supplied Tolerance with a different concrete field
    # parameterization: rebuild the options via the field list.
    names = fieldnames(MMAOptions)
    vals = map(n -> n === :tol ? newtol : getfield(o, n), names)
    return MMAOptions(; NamedTuple{names}(vals)...)
end
function NonconvexAugLagLab._set_sub_tol(::Union{MMA87,MMA02}, ::Nothing, tol)
    return MMAOptions(; tol=_mma_tol(tol))
end

end
