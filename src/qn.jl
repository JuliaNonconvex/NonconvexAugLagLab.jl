# Built-in quasi-Newton subproblem solver for the augmented Lagrangian
# meta-algorithm (also usable standalone). Supports:
#   - L-BFGS with an optional preconditioner,
#   - dense BFGS (inverse Hessian by default, direct Hessian on request),
#   - structured BFGS on a user-defined Hessian container (sparse with a
#     pattern, or any custom matrix type via the extension API),
#   - Newton trust region with an exact AD Hessian.
#
# Extension API (documented): define a custom type `MyApprox <:
# AbstractHessianApprox` and implement
#     init!(H, n, x0)     allocate/initialize
#     apply!(Hv, H, v)    matrix-vector product with the Hessian model
#     update!(H, s, y)    accumulate the secant pair s = x⁺ - x, y = g⁺ - g
#     solve!(d, H, g)     solve the Newton system with the approximation
#     NonconvexAugLagLab.reset!(H)   drop accumulated curvature (optional)
# Default implementations are provided for dense matrices, sparse matrices
# (pattern-based) and diagonal scaling.

"""
    AbstractHessianApprox

A quasi-Newton Hessian approximation with a possibly custom structure and
custom linear solves. See the module documentation for the extension API.
"""
abstract type AbstractHessianApprox end

# ------------------------------------------------------------------
# Exact curvature terms for composite Hessian models
# ------------------------------------------------------------------
"""
    AbstractCurvatureTerm

An exact Hessian term of the (augmented Lagrangian) objective with a
matrix-vector product `apply_term!(Hv, term, v)`. Terms are position
dependent and are rebuilt at each subproblem iterate through the
composite's `build_terms` hook.
"""
abstract type AbstractCurvatureTerm end

"""
    GaussNewtonTerm(c, w, x[, act])

The Gauss-Newton term `w · J(x)ᵀ(J(x) v)` of one (scaled) constraint
group, computed matrix-free: `Jv` by a forward finite difference from
the cached value `c(x)` (one constraint evaluation) and `Jᵀu` by one
reverse pass. For inequality groups, only the rows violated at the
rebound point `x` contribute (`act`, the frozen active set).
"""
struct GaussNewtonTerm{F,X}
    c::F
    w::Float64
    x::X
    c0::Vector{Float64}
    act::Union{Nothing,BitVector}
end
function GaussNewtonTerm(c, w, x, act=nothing)
    # copy the cached value: the constraint may return a reused buffer
    return GaussNewtonTerm(c, w, x, copy(_vecval(c(x))), act)
end

function apply_term!(Hv, t::GaussNewtonTerm, v)
    nv = max(norm(v), 1e-12)
    ε = sqrt(eps(Float64)) * (1 + norm(t.x)) / nv
    cp = _vecval(t.c(t.x .+ ε .* v))
    Jv = (cp .- t.c0) ./ ε
    t.act === nothing || (Jv[.!t.act] .= 0.0)
    g = NonconvexCore.value_gradient(z -> dot(_vecval(t.c(z)), Jv), t.x)[2]
    g === nothing && return Hv
    Hv .+= t.w .* g
    return Hv
end

"""
    JumpGaussNewtonTerm(je, rows, w, x[, act])

The Gauss-Newton term `w · J(x)ᵀ(J(x) v)` of a JuMP-converted constraint
block: the exact sparse Jacobian of the MathOptInterface evaluator is
materialized once per rebound point and each matvec is two sparse
products — no finite differences and no reverse passes, so the
per-CG-iteration cost is negligible (the Jacobian evaluation dominates,
once per subproblem iterate).
"""
mutable struct JumpGaussNewtonTerm{J,X}
    je::J
    rows::UnitRange{Int}
    w::Float64
    x::X
    act::Union{Nothing,BitVector}
    J::SparseMatrixCSC{Float64,Int}
    Jv::Vector{Float64}
end
function JumpGaussNewtonTerm(je, rows, w, x, act=nothing)
    J = NonconvexCore.jump_jacobian(je, x)[rows, :]
    return JumpGaussNewtonTerm(je, rows, w, x, act, J, zeros(length(rows)))
end

function apply_term!(Hv, t::JumpGaussNewtonTerm, v)
    mul!(t.Jv, t.J, v)
    t.act === nothing || (t.Jv[.!t.act] .= 0.0)
    mul!(Hv, t.J', t.Jv, t.w, 1.0)
    return Hv
end

"""
    JumpLagrangianTerm(je, μ, x)

The exact multiplier-weighted constraint-curvature term `Σ μᵢ ∇²cᵢ` of a
JuMP-converted model: the MathOptInterface evaluator's Lagrangian
Hessian is assembled once per rebound point from its sparse triplets
(σ = 0, so only the constraint part contributes) and each matvec is one
sparse product. `μ` is the full evaluator-length multiplier vector in
its row order (inequalities first, then equalities), zero outside the
selected block.
"""
struct JumpLagrangianTerm{J,X}
    je::J
    H::SparseMatrixCSC{Float64,Int}
    x::X
end
function JumpLagrangianTerm(je, μ, x)
    sv = zeros(length(je.hess_rows))
    NonconvexCore.jump_hessian_lagrangian!(je, sv, x, 0.0, μ)
    n = length(x)
    H = sparse(je.hess_rows, je.hess_cols, sv, n, n)
    return JumpLagrangianTerm(je, H, x)
end

function apply_term!(Hv, t::JumpLagrangianTerm, v)
    mul!(Hv, t.H, v, 1.0, 1.0)
    return Hv
end

"""
    CompositeHessianApprox(qn, build_terms)

A Hessian model summing a quasi-Newton approximation `qn` (of the
remainder) and a tuple of exact curvature terms rebuilt at every
subproblem iterate via `build_terms(x)` (the Gauss-Newton penalty terms
of the AL objective, or the label-selected exact terms). `solve!` is the
quasi-Newton inverse (the CG preconditioner role).
"""
# Reusable scratch buffers are kept in a small stack (pool) per
# approximation: normal use reuses one buffer without allocation while a
# reentrant/nested call takes another buffer instead of corrupting the
# active one.
_acquire_scratch!(pool::Vector{Vector{Float64}}) = isempty(pool) ? Float64[] : pop!(pool)
function _release_scratch!(pool::Vector{Vector{Float64}}, buf::Vector{Float64})
    push!(pool, buf)
    return buf
end

mutable struct CompositeHessianApprox{Q<:AbstractHessianApprox,B} <: AbstractHessianApprox
    qn::Q
    build_terms::B
    terms::Base.RefValue{Any}
    # reusable buffers for the exact-term curvature and corrected pair in
    # update! (pool makes nested calls safe)
    scratch::Vector{Vector{Float64}}
end
function CompositeHessianApprox(qn::AbstractHessianApprox, build_terms)
    return CompositeHessianApprox(qn, build_terms, Ref{Any}(()), Vector{Float64}[])
end

init!(H::CompositeHessianApprox, n, x0) = (init!(H.qn, n, x0); H)
reset!(H::CompositeHessianApprox) = (reset!(H.qn); H.terms[]=(); H)
function update!(H::CompositeHessianApprox, s, y)
    # structured secant (Dennis-Gay-Welsch): subtract the exact terms'
    # curvature from the secant pair so the quasi-Newton model covers only
    # the remainder (the terms are those of the iterate the step started
    # from, which is the right linearization point)
    ty = _acquire_scratch!(H.scratch)
    try
        resize!(ty, length(y))
        fill!(ty, 0.0)
        for t in H.terms[]
            apply_term!(ty, t, s)
        end
        # pass a fresh vector: the extension API for update!(qn, s, y) does
        # not require custom curvature models to copy their input
        update!(H.qn, s, y .- ty)
    finally
        _release_scratch!(H.scratch, ty)
    end
    return H
end
solve!(d, H::CompositeHessianApprox, g) = solve!(d, H.qn, g)
function apply!(Bv, H::CompositeHessianApprox, v)
    apply!(Bv, H.qn, v)
    for t in H.terms[]
        apply_term!(Bv, t, v)
    end
    return Bv
end
_initialized(H::CompositeHessianApprox, n::Int) = _initialized(H.qn, n)

"""
    SplitSecantApprox(qn_rem, qn_pen, grad_penalty)

The split-secant model for problems without exact Hessians: the AL
objective splits into the penalty part `φ = ρ/2‖c‖² + ρ/2‖g⁺‖²` and the
remainder `ψ = f + yᵀc + λᵀg⁺`, each modeled by its own quasi-Newton
history. The penalty model receives the secant pair
`(s, ∇φ(x⁺) − ∇φ(x))` — the exact directional second derivative of the
dominant penalty curvature from gradient differences alone (two reverse
passes of the scalar penalty function per accepted step, no
Hessian-vector products) — and the remainder model receives the
structured-secant corrected pair `(s, y − Δ∇φ)` (Dennis-Gay-Welsch in
gradient-difference form). The CG model is the sum of the two two-loop
recursions, and the penalty model's inverse is the Steihaug
preconditioner (the secant inverse of the dominant term — the correct
scaling, as opposed to the remainder inverse measured harmful on
case5).
"""
mutable struct SplitSecantApprox{Q1<:AbstractHessianApprox,Q2<:AbstractHessianApprox,F} <:
               AbstractHessianApprox
    qn_rem::Q1
    qn_pen::Q2
    grad_penalty::F
    # reusable buffers for the penalty-model matvec in apply! (pool makes
    # nested/reentrant calls safe)
    scratch::Vector{Vector{Float64}}
end
function SplitSecantApprox(
    qn_rem::AbstractHessianApprox, qn_pen::AbstractHessianApprox, grad_penalty
)
    return SplitSecantApprox(qn_rem, qn_pen, grad_penalty, Vector{Float64}[])
end

function init!(H::SplitSecantApprox, n, x0)
    init!(H.qn_rem, n, x0)
    init!(H.qn_pen, n, x0)
    return H
end
function reset!(H::SplitSecantApprox)
    reset!(H.qn_rem)
    reset!(H.qn_pen)
    return H
end
solve!(d, H::SplitSecantApprox, g) = solve!(d, H.qn_pen, g)
function apply!(Bv, H::SplitSecantApprox, v)
    apply!(Bv, H.qn_rem, v)
    Bv2 = _acquire_scratch!(H.scratch)
    try
        resize!(Bv2, length(v))
        apply!(Bv2, H.qn_pen, v)
        Bv .+= Bv2
    finally
        _release_scratch!(H.scratch, Bv2)
    end
    return Bv
end
function _initialized(H::SplitSecantApprox, n::Int)
    return _initialized(H.qn_rem, n) && _initialized(H.qn_pen, n)
end
_steihaug_precond(H::SplitSecantApprox) = H.qn_pen

# The position-aware secant update: receives the step endpoints so the
# penalty gradient difference can be evaluated exactly. The default
# falls back to the classical pair.
update!(H::AbstractHessianApprox, s, y, x, xnew) = update!(H, s, y)
function update!(H::SplitSecantApprox, s, y, x, xnew)
    gφ₊ = H.grad_penalty(xnew)
    gφ₋ = H.grad_penalty(x)
    Δ = gφ₊ .- gφ₋
    update!(H.qn_rem, s, y .- Δ)
    update!(H.qn_pen, s, Δ)
    return H
end

# Rebuild the exact terms at the current iterate (a no-op for models
# without position-dependent terms). The three-argument form also
# receives the current gradient, so the finite-difference Hessian models
# can reuse it (one extra gradient evaluation per product).
_rebind_terms!(H::CompositeHessianApprox, x) = (H.terms[]=H.build_terms(x); H)
_rebind_terms!(H::AbstractHessianApprox, x) = nothing
_rebind_terms!(H::AbstractHessianApprox, x, g) = _rebind_terms!(H, x)
_rebind_terms!(H::CompositeHessianApprox, x, g) = _rebind_terms!(H, x)

"""
    FDGradHessianApprox(gradfun)

Inexact-Newton curvature from a one-sided finite difference of the
(Zygote-computed) gradient: `Hv = (g(x + εv) − g(x)) / ε` — the
directional derivative of the gradient, reusing the driver's current
gradient so each Hessian-vector product costs a single extra gradient
evaluation (Zygote cannot be nested, and ForwardDiff cannot cross its
tape). Intended with a small CG budget (`cg_maxiter`).
"""
mutable struct FDGradHessianApprox <: AbstractHessianApprox
    gradfun::Function
    x::Vector{Float64}
    g0::Vector{Float64}
    FDGradHessianApprox(gradfun::Function) = new(gradfun, Float64[], Float64[])
end

init!(H::FDGradHessianApprox, n, x0) = (H.x=copy(x0); H.g0=similar(x0); H)
reset!(H::FDGradHessianApprox) = H
update!(H::FDGradHessianApprox, s, y, x, xnew) = H
function _rebind_terms!(H::FDGradHessianApprox, x, g)
    H.x .= x
    H.g0 .= g
    return H
end
_is_newton(::FDGradHessianApprox) = true

function apply!(Hv, H::FDGradHessianApprox, v)
    nv = max(norm(v), 1e-12)
    ε = sqrt(eps(Float64)) * (1 + norm(H.x)) / nv
    gp = H.gradfun(H.x .+ ε .* v)
    Hv .= (gp .- H.g0) ./ ε
    return Hv
end
solve!(d, H::FDGradHessianApprox, g) = copyto!(d, g)

# ------------------------------------------------------------------
# Preconditioners / H0 operators
# ------------------------------------------------------------------
"""
    IdentityPreconditioner()

Identity Hessian scaling: `apply!`/`solve!` copy their argument.
"""
struct IdentityPreconditioner end
apply!(Pv, ::IdentityPreconditioner, v) = copyto!(Pv, v)
solve!(d, ::IdentityPreconditioner, g) = copyto!(d, g)

"""
    DiagonalPreconditioner(d)

Diagonal Hessian scaling with entries `d` (all positive and finite).
`solve!` divides by the scaling, `apply!` multiplies by it.
"""
struct DiagonalPreconditioner{V<:AbstractVector}
    d::V
    function DiagonalPreconditioner(d::AbstractVector)
        all(x -> isfinite(x) && x > 0, d) || throw(
            ArgumentError("DiagonalPreconditioner entries must be positive and finite.")
        )
        return new{typeof(d)}(d)
    end
end
apply!(Pv, P::DiagonalPreconditioner, v) = Pv .= P.d .* v
solve!(d, P::DiagonalPreconditioner, g) = d .= g ./ P.d

const AbstractPreconditioner = Union{IdentityPreconditioner,DiagonalPreconditioner}

# ------------------------------------------------------------------
# L-BFGS
# ------------------------------------------------------------------
"""
    LBFGSApprox(memory; H0 = IdentityPreconditioner())

Limited-memory BFGS. Stores the last `memory` secant pairs and applies the
approximation (and its inverse) with the two-loop recursion; `H0` is the base
operator used at the bottom of the recursion and serves as the preconditioner.
"""
mutable struct LBFGSApprox{P<:AbstractPreconditioner} <: AbstractHessianApprox
    memory::Int
    H0::P
    s::Vector{Vector{Float64}}
    y::Vector{Vector{Float64}}
    ρ::Vector{Float64}
    α::Vector{Float64}
    # compact-representation cache for apply! (invalidated on update!/reset!)
    cache_m::Int
    cache_h0::Vector{Float64}
    cache_B0S::Vector{Vector{Float64}}
    cache_lu::Any
    # pooled workspaces for solve!/apply! (reentrant and allocation-free
    # after warm-up)
    buf_pool::Vector{Vector{Float64}}
end
function LBFGSApprox(memory::Int=10; H0=IdentityPreconditioner())
    return LBFGSApprox(
        memory,
        H0,
        Vector{Vector{Float64}}(),
        Vector{Vector{Float64}}(),
        Float64[],
        Float64[],
        -1,
        Float64[],
        Vector{Vector{Float64}}(),
        nothing,
        Vector{Float64}[],
    )
end

_precond_diag(::IdentityPreconditioner) = Float64[]
_precond_diag(P::DiagonalPreconditioner) = P.d

init!(H::LBFGSApprox, n::Int, x0) = reset!(H)
function reset!(H::LBFGSApprox)
    empty!(H.s)
    empty!(H.y)
    empty!(H.ρ)
    H.cache_m = -1
    H.cache_lu = nothing
    return H
end

# Apply the inverse approximation: d = B⁻¹ g (two-loop recursion).
function solve!(d, H::LBFGSApprox, g)
    m = length(H.s)
    resize!(H.α, m)
    q = _acquire_scratch!(H.buf_pool)
    try
        resize!(q, length(g))
        q .= g
        for i in m:-1:1
            H.α[i] = H.ρ[i] * dot(H.s[i], q)
            q .-= H.α[i] .* H.y[i]
        end
        solve!(d, H.H0, q)
        for i in 1:m
            β = H.ρ[i] * dot(H.y[i], d)
            d .+= (H.α[i] - β) .* H.s[i]
        end
    finally
        _release_scratch!(H.buf_pool, q)
    end
    return d
end

# Apply the direct approximation: the Hessian matvec B v via the N&W (7.24)
# compact representation. With S = [s₁ … sₘ], Y = [y₁ … yₘ] and SᵀY = L + D
# (L strictly lower triangular, D = diag(sᵢᵀyᵢ)):
#   B v = B0 v − [B0 S  Y] M⁻¹ [Sᵀ B0 v; Yᵀ v],  M = [SᵀB0S  L; Lᵀ  −D].
# (The inverse approximation is `solve!`; `apply!` must give the direct
# product or trust-region/damping quantities come out wrong.)
function apply!(Bv, H::LBFGSApprox, v)
    m = length(H.s)
    m == 0 && return apply!(Bv, H.H0, v)
    B0v = _acquire_scratch!(H.buf_pool)
    rhs = _acquire_scratch!(H.buf_pool)
    w = _acquire_scratch!(H.buf_pool)
    try
        resize!(B0v, length(v))
        apply!(B0v, H.H0, v)
        # the compact representation (B0S, M and its factorization) depends
        # only on the secant history and the base operator: build it once per
        # history
        h0_d = _precond_diag(H.H0)
        if H.cache_m != m || H.cache_h0 != h0_d
            B0S = [apply!(similar(v, Float64), H.H0, s) for s in H.s]
            M = Matrix{Float64}(undef, 2m, 2m)
            for j in 1:m, i in 1:m
                M[i, j] = dot(H.s[i], B0S[j])
                M[i, m + j] = i > j ? dot(H.s[i], H.y[j]) : 0.0
                M[m + i, j] = j > i ? dot(H.s[j], H.y[i]) : 0.0
                M[m + i, m + j] = i == j ? -dot(H.s[i], H.y[i]) : 0.0
            end
            H.cache_B0S = B0S
            H.cache_lu = lu(M)
            H.cache_m = m
            H.cache_h0 = copy(h0_d)
        end
        # rhs = [Sᵀ B0 v; Yᵀ v]
        resize!(rhs, 2m)
        for i in 1:m
            rhs[i] = dot(H.s[i], B0v)
            rhs[m + i] = dot(H.y[i], v)
        end
        resize!(w, 2m)
        copyto!(w, rhs)
        ldiv!(H.cache_lu, w)
        Bv .= B0v
        for i in 1:m
            Bv .-= w[i] .* H.cache_B0S[i]
            Bv .-= w[m + i] .* H.y[i]
        end
    finally
        _release_scratch!(H.buf_pool, B0v)
        _release_scratch!(H.buf_pool, rhs)
        _release_scratch!(H.buf_pool, w)
    end
    return Bv
end

function update!(H::LBFGSApprox, s, y)
    sy = dot(s, y)
    sy > 0 || return H
    push!(H.s, copy(s))
    push!(H.y, copy(y))
    push!(H.ρ, inv(sy))
    if length(H.s) > H.memory
        popfirst!(H.s)
        popfirst!(H.y)
        popfirst!(H.ρ)
    end
    H.cache_m = -1
    H.cache_lu = nothing
    return H
end

# ------------------------------------------------------------------
# Limited-memory SR1 (the classic trust-region pairing: SR1 captures
# indefiniteness, which BFGS cannot on nonconvex objectives)
# ------------------------------------------------------------------
"""
    LimitedMemorySR1Approx(memory; H0 = IdentityPreconditioner())

Limited-memory symmetric rank-one. Stores the last `memory` pairs and
applies the additive fixed-base form
`B v = B0 v + Σ_k u_k (u_k'v)/(u_k's_k)` with `u_k = y_k − B0 s_k`;
pairs failing the safeguard `|s'u| > 1e-8 ‖s‖‖u‖` (including a zero
update vector) are rejected. This fixed-base form is a bounded rank-`m`
correction of the base operator, not a sequential L-SR1 compact model: for
`memory > 1` the pairs beyond the most recent one are not exactly satisfied
as secants — use a single pair or a dense exact model when exact secant
interpolation is required. Intended for `globalization = :trustregion`
subproblems, where an indefinite Hessian model is desirable.
"""
mutable struct LimitedMemorySR1Approx{P<:AbstractPreconditioner} <: AbstractHessianApprox
    memory::Int
    B0::P
    s::Vector{Vector{Float64}}
    u::Vector{Vector{Float64}}
    α::Vector{Float64}
end
function LimitedMemorySR1Approx(memory::Int=10; H0=IdentityPreconditioner())
    return LimitedMemorySR1Approx(
        memory, H0, Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Float64[]
    )
end

init!(H::LimitedMemorySR1Approx, n::Int, x0) = reset!(H)
function reset!(H::LimitedMemorySR1Approx)
    empty!(H.s)
    empty!(H.u)
    empty!(H.α)
    return H
end

function apply!(Bv, H::LimitedMemorySR1Approx, v)
    apply!(Bv, H.B0, v)
    for k in eachindex(H.s)
        Bv .+= H.α[k] .* dot(H.u[k], v) .* H.u[k]
    end
    return Bv
end

# SR1 has no cheap inverse recursion; solve! falls back to the base operator
# (the trust-region paths only need apply!).
function solve!(d, H::LimitedMemorySR1Approx, g)
    solve!(d, H.B0, g)
    return d
end

function update!(H::LimitedMemorySR1Approx, s, y)
    B0s = similar(s, Float64)
    apply!(B0s, H.B0, s)
    u = y .- B0s
    ns = norm(s)
    nu = norm(u)
    su = dot(s, u)
    # safeguard (Nocedal-Wright 6.26): reject near-degenerate denominators,
    # including a zero update vector (u = 0 would give α = Inf and NaN
    # products in apply!)
    (ns > 0 && nu > 0 && abs(su) > 1e-8 * ns * nu) || return H
    push!(H.s, copy(s))
    push!(H.u, u)
    push!(H.α, inv(su))
    if length(H.s) > H.memory
        popfirst!(H.s)
        popfirst!(H.u)
        popfirst!(H.α)
    end
    return H
end

_initialized(H::LimitedMemorySR1Approx, n::Int) = !isempty(H.s) && length(H.s[1]) == n

# ------------------------------------------------------------------
# Dense BFGS (inverse by default)
# ------------------------------------------------------------------
"""
    DenseBFGSApprox(form = :inverse)

Dense BFGS. With `form = :inverse` (default) the *inverse* Hessian
approximation is stored and updated, so `solve!` is a plain matrix-vector
product; with `form = :hessian` the direct Hessian is stored and `solve!`
factorizes it.
"""
mutable struct DenseBFGSApprox{T<:AbstractMatrix} <: AbstractHessianApprox
    H::T
    form::Symbol
    cache::Any
end
function DenseBFGSApprox(H::AbstractMatrix, form::Symbol=:inverse)
    form in (:inverse, :hessian) || throw(
        ArgumentError("DenseBFGSApprox form must be :inverse or :hessian, got :$form")
    )
    return DenseBFGSApprox{typeof(H)}(H, form, nothing)
end
DenseBFGSApprox(; form::Symbol=:inverse) = DenseBFGSApprox(zeros(0, 0), form)

function init!(H::DenseBFGSApprox, n::Int, x0)
    H.H = Matrix{Float64}(I, n, n)
    H.cache = nothing
    return H
end
function reset!(H::DenseBFGSApprox)
    H.H = Matrix{Float64}(I, size(H.H, 1), size(H.H, 1))
    H.cache = nothing
    return H
end

function update!(H::DenseBFGSApprox, s, y)
    B = H.H
    sy = dot(s, y)
    sy > 0 || return H
    if H.form === :inverse
        # inverse BFGS update
        ρ = inv(sy)
        H.H .= (I - ρ .* s .* y') * B * (I - ρ .* y .* s') .+ ρ .* s .* s'
    else
        Bs = B * s
        sBs = dot(s, Bs)
        sBs > 0 || return H
        H.H .= B .+ (y .* y') ./ sy .- (Bs .* Bs') ./ sBs
    end
    H.cache = nothing
    return H
end

# Return a cached factorization of `H.H` that is guaranteed to match the
# current matrix contents. The cache stores `(factorization, copy(matrix))`
# so a user mutating `H.H` directly (bypassing update!/reset!) invalidates
# the stale factorization instead of returning results for the old matrix.
function _dense_factorization!(H::DenseBFGSApprox; kind::Symbol=:lu)
    snap = H.cache
    if snap === nothing || !(snap[2] == H.H)
        F = kind === :lu ? lu(H.H) : cholesky(Symmetric(H.H); check=false)
        H.cache = (F, copy(H.H))
        return F
    end
    return snap[1]
end

function apply!(Bv, H::DenseBFGSApprox, v)
    if H.form === :inverse
        # the stored matrix is B⁻¹, so the direct matvec must solve with it
        # (the LU factorization is cached between updates, validated against
        # the current matrix contents)
        F = _dense_factorization!(H; kind=:lu)
        copyto!(Bv, v)
        return ldiv!(F, Bv)
    else
        return mul!(Bv, H.H, v)
    end
end

function solve!(d, H::DenseBFGSApprox, g)
    if H.form === :inverse
        return mul!(d, H.H, g)
    else
        # Cholesky of the SPD approximation (updates are skipped on
        # nonpositive curvature, so H stays positive definite). A failed
        # factorization (e.g. a user-mutated indefinite H) falls back to the
        # steepest-descent direction instead of returning garbage.
        F = _dense_factorization!(H; kind=:cholesky)
        if issuccess(F)
            return copyto!(d, F \ g)
        else
            return copyto!(d, g)
        end
    end
end

# ------------------------------------------------------------------
# Structured (sparse) BFGS with a user-defined container
# ------------------------------------------------------------------
"""
    StructuredBFGSApprox(B; form = :hessian)

BFGS with secants accumulated in a user-defined Hessian container `B`. The
built-in update is the structure-preserving sparse BFGS (Fletcher) for
`SparseMatrixCSC`: the dense BFGS update is restricted to the stored
sparsity pattern of `B`, so the structure and the user's
`solve!`/`apply!` implementations keep working. For a dense `Matrix` the
full dense BFGS update is applied. Custom matrix types should overload
`init!`/`update!`/`solve!`/`apply!` directly.
"""
mutable struct StructuredBFGSApprox{T<:AbstractMatrix} <: AbstractHessianApprox
    B::T
    form::Symbol
    cache::Any
end
function StructuredBFGSApprox(B::AbstractMatrix, form::Symbol)
    form === :hessian || throw(
        ArgumentError("StructuredBFGSApprox supports form = :hessian only, got :$form")
    )
    return StructuredBFGSApprox{typeof(B)}(B, form, nothing)
end
function StructuredBFGSApprox(B::AbstractMatrix; form::Symbol=:hessian)
    return StructuredBFGSApprox(B, form)
end

function init!(H::StructuredBFGSApprox, n::Int, x0)
    B = H.B
    fill!(B, 0)
    for i in 1:min(n, size(B, 1))
        B[i, i] = 1.0
    end
    H.cache = nothing
    return H
end
reset!(H::StructuredBFGSApprox) = init!(H, size(H.B, 1), nothing)

function update!(H::StructuredBFGSApprox, s, y)
    B = H.B
    sy = dot(s, y)
    sy > 0 || return H
    Bs = B * s
    sBs = dot(s, Bs)
    sBs > 0 || return H
    if H.form === :hessian
        # structure-preserving direct BFGS: restrict the dense update to the
        # structural nonzeros of B
        _structural_update!(B, s, y, Bs, sy, sBs)
        H.cache = nothing
    else
        throw(ArgumentError("StructuredBFGSApprox supports form = :hessian only."))
    end
    return H
end

function _structural_update!(B::SparseMatrixCSC, s, y, Bs, sy, sBs)
    vals = nonzeros(B)
    rows = rowvals(B)
    for j in 1:size(B, 2)
        for k in nzrange(B, j)
            i = rows[k]
            vals[k] += y[i] * y[j] / sy - Bs[i] * Bs[j] / sBs
        end
    end
    return B
end
function _structural_update!(B::AbstractMatrix, s, y, Bs, sy, sBs)
    # dense/unknown-structure containers have no stored sparsity pattern:
    # apply the full dense BFGS update (sparse structure is honored only by
    # the SparseMatrixCSC method; custom sparse containers should overload
    # update! directly)
    for j in axes(B, 2), i in axes(B, 1)
        B[i, j] += y[i] * y[j] / sy - Bs[i] * Bs[j] / sBs
    end
    return B
end

apply!(Bv, H::StructuredBFGSApprox, v) = mul!(Bv, H.B, v)
function solve!(d, H::StructuredBFGSApprox, g)
    # the dense Cholesky factorization is cached between updates, validated
    # against the current B contents so direct user mutations are noticed
    snap = H.cache
    if snap === nothing || !(snap[2] == H.B)
        F = cholesky(Symmetric(Matrix(H.B)); check=false)
        H.cache = (F, copy(H.B))
    else
        F = snap[1]
    end
    if issuccess(F)
        return copyto!(d, F \ g)
    else
        return copyto!(d, g)
    end
end

# ------------------------------------------------------------------
# Newton trust region (exact Hessian via AD)
# ------------------------------------------------------------------
"""
    NewtonTRApprox()

Exact Hessian of the (augmented Lagrangian) objective at every iterate,
differentiated through `NonconvexCore.value_gradient`. Used together with
`QuasiNewtonAlg(; globalization = :trustregion)` for the Newton trust-region
method (Steihaug–Toint CG).
"""
mutable struct NewtonTRApprox <: AbstractHessianApprox
    hessfun::Function
    n::Int
    H::Matrix{Float64}
    NewtonTRApprox() = new((x) -> nothing, 0, zeros(0, 0))
end

function init!(H::NewtonTRApprox, n::Int, x0)
    H.n = n
    H.H = zeros(n, n)
    return H
end
reset!(H::NewtonTRApprox) = H
update!(H::NewtonTRApprox, s, y) = H   # no secants; exact Hessian
function apply!(Hv, H::NewtonTRApprox, v)
    return mul!(Hv, H.H, v)
end
solve!(d, H::NewtonTRApprox, g) = copyto!(d, g)

# Newton-type approximations evaluate the Hessian exactly at every iterate
# through `hessfun` (AD-based NewtonTRApprox, or the JuMP-evaluator-based
# JumpNewtonTRApprox); no secant updates apply to them.
_is_newton(::NewtonTRApprox) = true
_is_newton(::Any) = false

# The Steihaug preconditioner of an approximation, when it carries one.
# The composite deliberately does NOT expose its quasi-Newton inverse as
# the CG preconditioner (measured harmful on case5). The plain L-BFGS can
# serve as its own preconditioner (the two-loop inverse) - opt-in via
# QuasiNewtonAlg(precond = true), since it changes the steps.
_steihaug_precond(a) = hasproperty(a, :precond) ? a.precond : nothing
_steihaug_precond(H::LBFGSApprox) = H

# The two-loop recursion as a left-division: lets any Hessian
# approximation serve as the Steihaug CG preconditioner.
LinearAlgebra.ldiv!(z, H::AbstractHessianApprox, r) = solve!(z, H, r)

# ------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------
"""
    QuasiNewtonAlg(approx = LBFGSApprox(10); globalization = :backtracking,
                   max_iter = 200, tol = 1e-6, damping = true, delta0 = 1.0)

A smooth box-constrained quasi-Newton optimizer: `approx` is any
[`AbstractHessianApprox`](@ref) (L-BFGS with an optional preconditioner, dense
or structured BFGS, or the exact-Hessian Newton trust region). `globalization` is
`:backtracking` (Armijo), `:wolfe` (strong Wolfe), `:trustregion`
(Steihaug–Toint with a projected step) or `:tron` (the reference
Lin–Moré TRON structure mirroring JSOSolvers: a safeguarded
projected-Cauchy starting point with the search parameter carried across
iterations, projected CG on the free set with a reduced-gradient exit,
a projected line search on the free face, and the TRONTrustRegion radius
rules; `cg_maxiter` caps the face iterations and `cg_tol` (default `0.1`)
the reduced-CG accuracy; works with every curvature model, first-order
and exact-Hessian alike). `damping` enables Powell damping of the
secant pairs for nonconvex objectives. `projected_stop` (default `true`)
terminates on the box-projected gradient norm (the correct stationarity
measure when the optimum sits on a bound, where the raw gradient does not
vanish) instead of the raw gradient norm, and reports that projected norm as
the KKT residual. `delta0` is the initial radius for `=:trustregion`; the
reference `=:tron` globalization uses its own projected-gradient
initial-radius rule `min(max(1, ‖g‖∞/10), 100)` (as in JSOSolvers) rather
than `delta0`. Measured on the TopOpt local-stress single-level solve:
bit-for-bit identical trajectory at 7.2% less wall-clock (303.1 vs 326.7 s);
the reference TRON there does not complete within 13 min vs the 4.5 min
`:trustregion` default (its per-step Cauchy/line-search matvecs dominate
on FEA-heavy constraints), so `:tron` stays opt-in.
"""
struct QuasiNewtonAlg{A<:AbstractHessianApprox} <: AbstractOptimizer
    approx::A
    globalization::Symbol
    max_iter::Int
    tol::Real
    damping::Bool
    delta0::Real
    reset::Bool
    nonmonotone::Bool
    soc::Bool
    levenberg::Bool
    projected_stop::Bool
    cg_tol::Union{Nothing,Real}
    cg_maxiter::Union{Nothing,Int}
    precond::Bool
end
# The quasi-Newton driver solves smooth box-constrained (possibly unbounded)
# problems; it handles no other constraint kinds.
function NonconvexCore.solver_capabilities(::QuasiNewtonAlg)
    return ConstraintCapabilities(;
        linear_eq=false,
        nonlinear_eq=false,
        linear_ineq=false,
        nonlinear_ineq=false,
        linear_sd=false,
        nonlinear_sd=false,
        box=true,
        continuous=true,
        binary=false,
        integer=false,
        infinite_bounds=true,
    )
end

function QuasiNewtonAlg(
    approx::AbstractHessianApprox=LBFGSApprox(10);
    globalization::Symbol=:backtracking,
    max_iter::Int=200,
    tol::Real=1e-6,
    damping::Bool=true,
    delta0::Real=1.0,
    reset::Bool=true,
    nonmonotone::Bool=false,
    soc::Bool=false,
    levenberg::Bool=true,
    projected_stop::Bool=true,
    cg_tol=nothing,
    cg_maxiter=nothing,
    precond::Bool=false,
)
    globalization in (:backtracking, :wolfe, :trustregion, :tron) || throw(
        ArgumentError("globalization must be :backtracking, :wolfe, :trustregion or :tron"),
    )
    (cg_tol === nothing || cg_tol > 0) ||
        throw(ArgumentError("cg_tol must be positive or nothing"))
    (cg_maxiter === nothing || cg_maxiter >= 1) ||
        throw(ArgumentError("cg_maxiter must be >= 1 or nothing"))
    max_iter >= 0 || throw(ArgumentError("max_iter must be >= 0"))
    (isfinite(tol) && tol >= 0) ||
        throw(ArgumentError("tol must be non-negative and finite"))
    (isfinite(delta0) && delta0 > 0) ||
        throw(ArgumentError("delta0 must be positive and finite"))
    return QuasiNewtonAlg(
        approx,
        globalization,
        max_iter,
        tol,
        damping,
        delta0,
        reset,
        nonmonotone,
        soc,
        levenberg,
        projected_stop,
        cg_tol,
        cg_maxiter,
        precond,
    )
end

mutable struct QuasiNewtonWorkspace{
    M<:VecModel,
    A<:AbstractHessianApprox,
    X<:AbstractVector,
    O<:QuasiNewtonAlg,
    R<:Base.RefValue{Int},
} <: Workspace
    model::M
    approx::A
    x0::X
    optimizer::O
    counter::R
end

function Workspace(
    model::VecModel, optimizer::QuasiNewtonAlg, x0::AbstractVector; kwargs...
)
    return QuasiNewtonWorkspace(model, optimizer.approx, copy(x0), optimizer, Ref(0))
end

# Powell damping: blend y towards Bs so the updated approximation stays
# positive definite when the secant condition sᵀy > 0 fails.
function _damped_secant(y, s, Bs; η=0.2)
    sy = dot(s, y)
    sBs = dot(s, Bs)
    if sBs > 0 && sy >= η * sBs
        return y
    end
    if sBs <= 0
        return y
    end
    θ = (1 - η) * sBs / (sBs - sy)
    return θ .* y .+ (1 - θ) .* Bs
end

# Armijo backtracking line search along the projected feasible direction
function _backtracking_linesearch(f, x, d, fx, gx, α₀=1.0; c1=1e-4)
    α = α₀
    dg = dot(gx, d)
    dg < 0 || return 0.0, fx
    for _ in 1:30
        xt = x .+ α .* d
        fxt = f(xt)
        if isfinite(fxt) && fxt <= fx + c1 * α * dg
            return α, fxt
        end
        α *= 0.5
    end
    return 0.0, fx
end

# Bisection zoom of the strong Wolfe line search (Nocedal & Wright
# Algorithm 3.6): narrows the bracket [αlo, αhi] until the Armijo condition
# f(x+αd) ≤ f(x) + c1·α·g'd and the strong curvature condition
# |g(x+αd)'d| ≤ c2·|g'd| both hold, or the bracket collapses.
function _wolfe_zoom(f, gradf, x, d, fx, dg, αlo, αhi, flo; c1=1e-4, c2=0.9, max_iters=30)
    for _ in 1:max_iters
        α = 0.5 * (αlo + αhi)
        xt = x .+ α .* d
        ft = f(xt)
        if !isfinite(ft) || ft > fx + c1 * α * dg || ft >= flo
            αhi = α
        else
            gt = gradf(xt)
            dgt = dot(gt, d)
            if isfinite(dgt) && abs(dgt) <= -c2 * dg
                return α, ft, copy(gt)
            end
            if !isfinite(dgt) || dgt * (αhi - αlo) >= 0
                αhi = αlo
            end
            αlo, flo = α, ft
        end
        abs(αhi - αlo) <= 1e-13 * max(1.0, abs(αlo)) && break
    end
    return αlo, flo, nothing
end

# Strong Wolfe line search (Nocedal & Wright Algorithms 3.5–3.6): expansion
# bracket followed by the zoom, satisfying the Armijo condition and the
# strong curvature condition |g(x+αd)'d| ≤ c2·|g'd|. Returns
# (α, f_new, g_new) with g_new a fresh gradient at the accepted point
# (nothing when the zoom ended at the bracket endpoint or the expansion
# budget fell back to Armijo), or (0.0, fx, nothing) when no step exists.
function _wolfe_linesearch(f, gradf, x, d, fx, gx; c1=1e-4, c2=0.9, max_evals=20)
    dg = dot(gx, d)
    dg < 0 || return 0.0, fx, nothing
    α = 1.0
    αprev = 0.0
    fprev = fx
    for _ in 1:max_evals
        xt = x .+ α .* d
        ft = f(xt)
        if !isfinite(ft) || ft > fx + c1 * α * dg || (αprev > 0 && ft >= fprev)
            return _wolfe_zoom(f, gradf, x, d, fx, dg, αprev, α, fprev; c1=c1, c2=c2)
        end
        gt = gradf(xt)
        dgt = dot(gt, d)
        if !isfinite(dgt)
            return _wolfe_zoom(f, gradf, x, d, fx, dg, αprev, α, fprev; c1=c1, c2=c2)
        end
        if abs(dgt) <= -c2 * dg
            return α, ft, copy(gt)
        end
        if dgt >= 0
            return _wolfe_zoom(f, gradf, x, d, fx, dg, α, αprev, ft; c1=c1, c2=c2)
        end
        αprev, fprev = α, ft
        α *= 2.0
    end
    αb, fxb = _backtracking_linesearch(f, x, d, fx, gx)
    return αb, fxb, nothing
end

function _project(x, d, lb, ub)
    p = similar(d)
    for i in eachindex(x)
        p[i] = clamp(x[i] + d[i], lb[i], ub[i]) - x[i]
    end
    return p
end

# Box-projected gradient infinity norm: the correct first-order stationarity
# measure for box-constrained problems. Gradient components pointing out of
# an active bound (within a small relative tolerance, matching the TRON
# active-set test) are zeroed before the norm is taken, so the test vanishes
# at a bound-constrained optimum (where the raw gradient does not).
function _projected_gnorm(g, x, lb, ub; tol=1e-10)
    s = 0.0
    @inbounds for i in eachindex(x)
        gi = g[i]
        tol_i = tol * max(1.0, abs(x[i]))
        (x[i] <= lb[i] + tol_i && gi > 0) && continue
        (x[i] >= ub[i] - tol_i && gi < 0) && continue
        s = max(s, abs(gi))
    end
    return s
end

# Build the GenericResult convergence snapshot from the final KKT
# stationarity and the last accepted step's displacement/objective change.
function _qn_convstate(stationarity, Δx, Δf, fx, tol, f_increased::Bool=false)
    cs = ConvergenceState{Float64}()
    cs.Δx = Δx
    cs.Δf = Δf
    cs.relΔf = Δf / (abs(fx) + max(tol, eps(Float64)))
    cs.kkt_residual = stationarity
    cs.ipopt_residual = stationarity
    cs.infeas = 0.0
    cs.x_converged = Δx < max(tol, eps(Float64))
    cs.fabs_converged = Δf < tol
    cs.frel_converged = cs.relΔf < tol
    cs.kkt_converged = stationarity < tol
    cs.ipopt_converged = cs.kkt_converged
    cs.infeas_converged = true
    cs.f_increased = f_increased
    cs.converged = cs.kkt_converged
    return cs
end

function optimize!(workspace::QuasiNewtonWorkspace)
    model = workspace.model
    approx = workspace.approx
    x = copy(workspace.x0)
    optimizer = workspace.optimizer
    counter = workspace.counter
    counter[] = 0
    lb, ub = model.box_min, model.box_max
    n = length(x)
    if optimizer.reset || !_initialized(approx, n)
        init!(approx, n, x)
    end
    if approx isa Union{NewtonTRApprox,JumpNewtonTRApprox,FDGradHessianApprox}
        optimizer.globalization in (:trustregion, :tron) || throw(
            ArgumentError(
                "the $(typeof(approx)) curvature model has no inverse-Hessian solve and " *
                "requires globalization = :trustregion or :tron",
            ),
        )
    end
    if approx isa Union{CompositeHessianApprox,SplitSecantApprox}
        optimizer.globalization in (:trustregion, :tron) || throw(
            ArgumentError(
                "the $(typeof(approx)) curvature model is built for trust-region solves " *
                "(its solve! is only the preconditioner role); use globalization = :trustregion or :tron",
            ),
        )
    end
    # objective and gradient closure (function may be an Objective or plain function)
    obj = model.objective
    obj === nothing && throw(ArgumentError("The model has no objective."))
    # count objective evaluations for the result; the gradient/Hessian paths
    # differentiate the raw objective (never the counting wrapper)
    # fcalls counts objective/gradient/Hessian evaluations requested by the
    # driver (the raw objective is not wrapped into the derivative paths, so
    # count them here explicitly)
    nfev = 0
    fobj = y -> (nfev += 1; obj(y))
    gradfun = y -> begin
        nfev += 1
        _, gg = NonconvexCore.value_gradient(obj, y)
        return gg
    end
    if approx isa NewtonTRApprox
        approx.hessfun = y -> begin
            nfev += 1
            h = NonconvexCore.value_hessian(obj, y)
            return h isa Tuple ? h[1] : h
        end
    end
    # keep the start inside the box
    for i in eachindex(x)
        x[i] = clamp(x[i], lb[i], ub[i])
    end
    fx = fobj(x)
    # Core value_gradient may reuse its output buffer across calls: copy it
    # out immediately, never hold a reference across another gradient call.
    g = copy(gradfun(x))
    stationarity0 = if optimizer.projected_stop
        _projected_gnorm(g, x, lb, ub)
    else
        norm(g, Inf)
    end
    tol_obj = Tolerance(;
        x=optimizer.tol,
        fabs=optimizer.tol,
        frel=optimizer.tol,
        kkt=optimizer.tol,
        infeas=0.0,
    )
    if stationarity0 < optimizer.tol || optimizer.max_iter == 0
        cs0 = _qn_convstate(stationarity0, Inf, Inf, fx, optimizer.tol)
        return GenericResult(
            optimizer,
            copy(workspace.x0),
            x,
            fx,
            counter[],
            optimizer.max_iter == 0 && stationarity0 >= optimizer.tol,
            tol_obj,
            cs0,
            nfev,
        )
    end
    # reference TRON starts its trust region from the projected gradient
    # (min(max(1, ‖g‖∞/10), max_radius)); the other globalizations use the
    # configured initial radius delta0.
    max_radius = min(1 / sqrt(2 * eps(Float64)), 100.0)
    Δ = if optimizer.globalization === :tron
        min(max(1.0, stationarity0 / 10), max_radius)
    else
        optimizer.delta0
    end
    τ = optimizer.levenberg ? 1e-8 : 0.0
    merits = Float64[]
    M = 5
    # reference-TRON state: the Cauchy search parameter warm-started across
    # iterations, the success counter for the first-success radius rule,
    # and the reduced-CG tolerance (the reference default when no cg_tol)
    αC = 1.0
    num_success = 0
    cgtol = optimizer.cg_tol === nothing ? 0.1 : optimizer.cg_tol
    # last accepted step's displacement/objective change (for convstate)
    last_dx = Inf
    last_df = Inf
    f_increased = false
    tron_status = :unknown
    tron_invalid_trials = 0
    for iter in 1:optimizer.max_iter
        counter[] += 1
        d = similar(x)
        # rebuild the position-dependent exact terms (no-op for plain
        # quasi-Newton models); the current gradient accompanies it for the
        # finite-difference Hessian models
        _rebind_terms!(approx, x, g)
        if optimizer.globalization === :tron
            # Reference TRON (Lin-Moré, the JSOSolvers structure): the
            # safeguarded projected-Cauchy starting point (α carried across
            # iterations), projected CG on the free set with a
            # reduced-gradient exit, a projected line search on the free
            # face, and the TRONTrustRegion radius rules. Works with every
            # curvature model (first-order quasi-Newton and exact-Hessian);
            # exact-Hessian models refresh their Hessian at the iterate.
            if approx isa NewtonTRApprox || approx isa JumpNewtonTRApprox
                approx.H .= approx.hessfun(x)
            end
            # single reusable Hessian-vector buffer for every TRON model
            # product (no length-n allocation per CG/Cauchy/line-search call)
            Hvbuf = zeros(n)
            Hv = v -> begin
                _hessmatvec!(Hvbuf, approx, v)
                Hvbuf .+= τ .* v
                return Hvbuf
            end
            cstatus = Ref(:success)
            αC, sC = _tron_cauchy(x, g, Hv, Δ, αC, lb, ub; status=cstatus)
            if cstatus[] !== :success
                tron_status = cstatus[]
                break
            end
            d, _ = _tron_pcg(
                x, g, Hv, Δ, cgtol, sC, lb, ub; max_cgiter=optimizer.cg_maxiter
            )
            d = _project(x, d, lb, ub)
            if !(all(isfinite, d) && isfinite(norm(d)))
                tron_status = :numerical_error
                break
            end
            if norm(d) < 1e-12
                tron_status = :small_step
                break
            end
            xnew = x .+ d
            fnew = fobj(xnew)
            if !isfinite(fnew)
                # non-finite trial (domain boundary/blow-up): reject the
                # step, shrink the trust region and keep the iterate; stop
                # after repeated invalid trials instead of burning the budget
                tron_invalid_trials += 1
                if tron_invalid_trials >= 10
                    tron_status = :numerical_error
                    break
                end
                Δ = max(Δ / 2, 1e-10)
                τ = optimizer.levenberg ? min(τ * 2, 1e4) : 0.0
                continue
            end
            ared = fx - fnew
            slope = dot(g, d)
            # predicted reduction of the regularized model actually solved
            # (Hv includes the Levenberg τI term)
            pred = -(slope + dot(d, Hv(d)) / 2)
            if !isfinite(pred)
                # non-finite model curvature: treat like a rejected step and
                # shrink the region instead of letting NaN poison the update
                tron_invalid_trials += 1
                if tron_invalid_trials >= 10
                    tron_status = :numerical_error
                    break
                end
                Δ = max(Δ / 2, 1e-10)
                τ = optimizer.levenberg ? min(τ * 2, 1e4) : 0.0
                continue
            end
            tron_invalid_trials = 0
            # a nonpositive model decrease means the model offers no descent
            # (stationary or degenerate model): exit instead of spinning
            if pred <= 0
                tron_status = :neg_pred
                break
            end
            push!(merits, fx)
            length(merits) > M && popfirst!(merits)
            fref = maximum(merits)
            ratio = ared / pred
            if !isfinite(ratio)
                # numerical blow-up in the ratio: reject and shrink
                Δ = max(Δ / 2, 1e-10)
                τ = optimizer.levenberg ? min(τ * 2, 1e4) : 0.0
                continue
            end
            s_norm = norm(d)
            # first successful step: shrink the radius to the step norm
            # (the reference's first-success rule), then the four-case
            # Lin-Moré update on every iteration
            num_success == 0 && ratio >= 1e-4 && (Δ = min(Δ, s_norm))
            γ = fnew - fx - slope
            αq = if isfinite(γ) && γ > 0
                aq = -slope / (2γ)
                isfinite(aq) ? max(0.25, aq) : 4.0
            else
                4.0
            end
            Δ = _tron_radius(Δ, ratio, s_norm, αq)
            isfinite(Δ) || (Δ = max(s_norm, 1e-10))
            if pred > 0 &&
                (ratio >= 1e-4 || (optimizer.nonmonotone && fnew < fref - 1e-2 * pred))
                s = d
                y = copy(gradfun(xnew)) .- g
                update!(approx, s, y, x, xnew)
                last_dx = maximum(abs.(xnew .- x))
                last_df = abs(fnew - fx)
                f_increased = fnew > fx
                x .= xnew
                fx = fnew
                g .= gradfun(x)
                num_success += 1
                stopnorm = if optimizer.projected_stop
                    _projected_gnorm(g, x, lb, ub)
                else
                    norm(g, Inf)
                end
                stopnorm < optimizer.tol && break
                τ = optimizer.levenberg ? max(τ / 2, 1e-10) : 0.0
            else
                τ = optimizer.levenberg ? min(τ * 2, 1e4) : 0.0
            end
            continue
        end
        if optimizer.globalization === :trustregion
            # Steihaug-Toint CG with the current Hessian model
            if approx isa NewtonTRApprox || approx isa JumpNewtonTRApprox
                Hmat = approx.hessfun(x)
                approx.H .= Hmat
            end
            d, negcurv = _steihaug(
                approx,
                g,
                Δ,
                τ,
                optimizer.precond ? _steihaug_precond(approx) : nothing,
                optimizer.cg_tol,
                optimizer.cg_maxiter,
            )
            d = _project(x, d, lb, ub)
            norm(d) < 1e-12 && break
            xnew = x .+ d
            fnew = fobj(xnew)
            ared = fx - fnew
            # predicted reduction of the regularized model actually solved
            # (the Levenberg τI belongs to the quadratic model)
            pred = -(dot(g, d) + (dot(d, _hessmatvec(approx, d)) + τ * dot(d, d)) / 2)
            # Optional nonmonotone acceptance (Grippo-Lampariello-Lucidi):
            # accept if the reduction beats the best of the last M merits,
            # which lets the iterate escape flat local traps of nonconvex
            # subproblems. Off by default: it changed the outer trajectories
            # on AC-OPF-style problems.
            push!(merits, fx)
            length(merits) > M && popfirst!(merits)
            fref = maximum(merits)
            if pred > 0 &&
                (ared / pred > 0.1 || (optimizer.nonmonotone && fnew < fref - 1e-2 * pred))
                s = d
                y = copy(gradfun(xnew)) .- g
                update!(approx, s, y, x, xnew)
                last_dx = maximum(abs.(xnew .- x))
                last_df = abs(fnew - fx)
                f_increased = fnew > fx
                x .= xnew
                fx = fnew
                g .= gradfun(x)
                stopnorm = if optimizer.projected_stop
                    _projected_gnorm(g, x, lb, ub)
                else
                    norm(g, Inf)
                end
                stopnorm < optimizer.tol && break
                Δ = min(10Δ, optimizer.delta0 * 10)
                τ = optimizer.levenberg ? max(τ / 2, 1e-10) : 0.0
            elseif optimizer.soc
                # Second-order correction (Ipopt-style, opt-in): the trial
                # x + d is rejected, so build the local model at that trial
                # from its true gradient gsoc = ∇f(x + d) and take a
                # correction step from the trial point; accept against the
                # predicted reduction of the ORIGINAL model over the total
                # displacement s_tot = xnsoc - x.
                gsoc = copy(gradfun(xnew))
                dsoc, _ = _steihaug(
                    approx,
                    gsoc,
                    Δ,
                    τ,
                    optimizer.precond ? _steihaug_precond(approx) : nothing,
                    optimizer.cg_tol,
                    optimizer.cg_maxiter,
                )
                dsoc = _project(xnew, dsoc, lb, ub)
                xnsoc = xnew .+ dsoc
                fnsoc = fobj(xnsoc)
                s_tot = xnsoc .- x
                pred_soc = -(
                    dot(g, s_tot) +
                    (dot(s_tot, _hessmatvec(approx, s_tot)) + τ * dot(s_tot, s_tot)) / 2
                )
                ared_soc = fx - fnsoc
                if pred_soc > 0 && ared_soc / pred_soc > 0.1
                    s = s_tot
                    y = copy(gradfun(xnsoc)) .- g
                    update!(approx, s, y, x, xnsoc)
                    last_dx = maximum(abs.(xnsoc .- x))
                    last_df = abs(fnsoc - fx)
                    f_increased = fnsoc > fx
                    x .= xnsoc
                    fx = fnsoc
                    g .= gradfun(x)
                    stopnorm = if optimizer.projected_stop
                        _projected_gnorm(g, x, lb, ub)
                    else
                        norm(g, Inf)
                    end
                    stopnorm < optimizer.tol && break
                    Δ = min(10Δ, optimizer.delta0 * 10)
                    τ = optimizer.levenberg ? max(τ / 2, 1e-10) : 0.0
                else
                    Δ = max(Δ / 2, 1e-10)
                    τ = optimizer.levenberg ? min(τ * 2, 1e4) : 0.0
                end
            else
                Δ = max(Δ / 2, 1e-10)
                # inertia-driven regularization: grow τ faster when the CG
                # step came from a negative-curvature boundary hit
                τ = if optimizer.levenberg
                    negcurv ? min(τ * 4, 1e4) : min(τ * 2, 1e4)
                else
                    0.0
                end
            end
            continue
        end
        solve!(d, approx, g)
        d .= .-d
        d = _project(x, d, lb, ub)
        norm(d) < 1e-12 && break
        α, fxnew, gnew = if optimizer.globalization === :wolfe
            _wolfe_linesearch(fobj, gradfun, x, d, fx, g)
        else
            αb, fxb = _backtracking_linesearch(fobj, x, d, fx, g)
            αb, fxb, nothing
        end
        α <= 0 && break
        xnew = x .+ α .* d
        s = xnew .- x
        gxnew = gnew === nothing ? copy(gradfun(xnew)) : gnew
        y = gxnew .- g
        if optimizer.damping && !_is_newton(approx)
            Bs = similar(y)
            apply!(Bs, approx, s)
            y = _damped_secant(y, s, Bs)
        end
        update!(approx, s, y, x, xnew)
        last_dx = maximum(abs.(xnew .- x))
        last_df = abs(fxnew - fx)
        f_increased = fxnew > fx
        x .= xnew
        fx = fxnew
        g .= gxnew
        stopnorm = if optimizer.projected_stop
            _projected_gnorm(g, x, lb, ub)
        else
            norm(g, Inf)
        end
        stopnorm < optimizer.tol && break
    end
    stationarity = if optimizer.projected_stop
        _projected_gnorm(g, x, lb, ub)
    else
        norm(g, Inf)
    end
    if optimizer.globalization === :tron && tron_status === :small_step
        last_dx = 0.0
    end
    maxiter_reached = counter[] >= optimizer.max_iter && stationarity >= optimizer.tol
    cs = _qn_convstate(stationarity, last_dx, last_df, fx, optimizer.tol, f_increased)
    if optimizer.globalization === :tron && tron_status === :small_step
        cs.x_converged = true
        cs.converged = true
    end
    return GenericResult(
        optimizer, copy(workspace.x0), x, fx, counter[], maxiter_reached, tol_obj, cs, nfev
    )
end

# ------------------------------------------------------------------
# Reference TRON (Lin & Moré 1999), mirroring the JSOSolvers
# implementation: a safeguarded projected-Cauchy starting point (with the
# search parameter α carried across iterations), projected CG on the free
# set with a reduced-gradient exit, a projected line search on the free
# face, and the TRONTrustRegion radius rules.
# ------------------------------------------------------------------

function _project_step!(s, x, d, lb, ub, α)
    @inbounds for i in eachindex(x)
        s[i] = clamp(x[i] + α * d[i], lb[i], ub[i]) - x[i]
    end
    return s
end

# (brkmin, brkmax) of the breakpoints of x + αd against the bounds.
function _breakpoints(x, d, lb, ub)
    brkmin = Inf
    brkmax = 0.0
    @inbounds for i in eachindex(x)
        step = if d[i] > 0 && x[i] < ub[i]
            (ub[i] - x[i]) / d[i]
        elseif d[i] < 0 && x[i] > lb[i]
            (lb[i] - x[i]) / d[i]
        else
            continue
        end
        brkmin = min(brkmin, step)
        brkmax = max(brkmax, step)
    end
    return brkmin, brkmax
end

# Model value and slope of the trust-region quadratic at the step s:
# q(s) = g's + s'Hs/2; returns (q, slope), computing Hs via Hv.
function _quad_model!(Hs, Hv, g, s)
    Hs .= Hv(s)
    slope = dot(g, s)
    q = slope + dot(s, Hs) / 2
    return q, slope
end

# Projected Cauchy point of the bounded trust-region subproblem (Lin-Moré):
# s = P(x - αg) - x with the sufficient-decrease test q(s) ≤ μ₀ s'g and
# ‖s‖ ≤ μ₁Δ, via interpolation/extrapolation of α (carried across
# iterations as a warm start).
function _tron_cauchy(x, g, Hv, Δ, α, lb, ub; μ0=1e-2, μ1=1.0, σ=10.0, status=nothing)
    s = zeros(length(x))
    Hs = similar(s)
    _, brkmax = _breakpoints(x, .-g, lb, ub)
    _project_step!(s, x, .-g, lb, ub, α)
    # interpolate or extrapolate
    s_norm = norm(s)
    s_norm == 0.0 && return α, s   # bound-projected stationary point
    interp = if s_norm > μ1 * Δ
        true
    else
        qs, slope = _quad_model!(Hs, Hv, g, s)
        qs >= μ0 * slope
    end
    if interp
        while true
            α /= σ
            _project_step!(s, x, .-g, lb, ub, α)
            s_norm = norm(s)
            if s_norm <= μ1 * Δ
                qs, slope = _quad_model!(Hs, Hv, g, s)
                slope == 0.0 && break
                qs < μ0 * slope && break
            end
            if α < sqrt(nextfloat(0.0))
                status === nothing || (status[] = :small_step)
                break
            end
        end
    else
        αs = α
        while α <= brkmax
            α *= σ
            _project_step!(s, x, .-g, lb, ub, α)
            s_norm = norm(s)
            if s_norm <= μ1 * Δ
                qs, slope = _quad_model!(Hs, Hv, g, s)
                qs <= μ0 * slope && (αs = α)
            else
                break
            end
        end
        α = αs
        _project_step!(s, x, .-g, lb, ub, α)
    end
    return α, s
end

# Reduced conjugate gradients on the free set:
#   min ½w'(Z'HZ)w + g_free'w  s.t. ‖s0 + Zw‖ ≤ Δ
# (total displacement from the iterate; s0 defaults to zero), with the
# boundary / negative-curvature / rtol exits; returns (w, status).
function _reduced_cg(free, Hv, gfree, Δ, cgtol; s0=nothing)
    m = length(gfree)
    w = zeros(m)
    r = .-gfree
    p = copy(r)
    rr = dot(r, r)
    gf0 = sqrt(rr)
    gf0 < 1e-14 && return w, :optimal
    n = length(free)
    # The reduced-CG step w adds to the current total step s0 (the Cauchy
    # point), so the trust-region constraint is ‖s0 + Z w‖ ≤ Δ, not ‖w‖ ≤ Δ.
    # Split s0 into the free and fixed (active) parts so the quadratic
    # boundary step checks the norm of the full displacement without
    # allocating full-length vectors per CG iteration.
    s0free = zeros(m)
    fixed_norm2 = 0.0
    if s0 !== nothing
        k = 1
        @inbounds for i in 1:n
            if free[i]
                s0free[k] = s0[i]
                k += 1
            else
                fixed_norm2 += s0[i]^2
            end
        end
    end
    z = zeros(n)
    function _norm2_total(wv)
        acc = fixed_norm2
        @inbounds for i in eachindex(wv)
            t = s0free[i] + wv[i]
            acc += t * t
        end
        return acc
    end
    for _ in 1:m
        k = 1
        @inbounds for i in 1:n
            if free[i]
                z[i] = p[k]
                k += 1
            else
                z[i] = 0.0
            end
        end
        Hfull = Hv(z)
        pHp = 0.0
        k = 1
        @inbounds for i in 1:n
            if free[i]
                pHp += p[k] * Hfull[i]
                k += 1
            end
        end
        a = dot(p, p)
        wp = dot(s0free, p) + dot(w, p)
        b = 2 * wp
        c = _norm2_total(w) - Δ^2
        if pHp <= 0
            # negative curvature: ride to the trust-region boundary
            disc = max(b^2 - 4a * c, 0.0)
            τ = (-b + sqrt(disc)) / (2a)
            w .+= τ .* p
            return w, :boundary
        end
        α = rr / pHp
        if _norm2_total(w) + 2 * α * wp + α^2 * a >= Δ^2
            disc = max(b^2 - 4a * c, 0.0)
            τ = (-b + sqrt(disc)) / (2a)
            w .+= τ .* p
            return w, :boundary
        end
        w .+= α .* p
        k = 1
        @inbounds for i in 1:n
            if free[i]
                r[k] -= α * Hfull[i]
                k += 1
            end
        end
        rrnew = dot(r, r)
        sqrt(rrnew) <= cgtol * gf0 && return w, :optimal
        p .= .-r .+ (rrnew / rr) .* p
        rr = rrnew
    end
    return w, :maxit
end

# Projected line search along the CG direction on the free face: backtrack
# from α = 1 with the sufficient-decrease test q(s) ≤ μ₀ s'g, bounded by
# the face's breakpoints.
function _tron_linesearch(xw, Hv, g, w, free, lb, ub; μ0=1e-2)
    d = zeros(length(xw))
    d[free] .= w
    brkmin, _ = _breakpoints(xw, d, lb, ub)
    α = 1.0
    s = zeros(length(xw))
    Hs = zeros(length(xw))
    while α > brkmin
        _project_step!(s, xw, d, lb, ub, α)
        qs, slope = _quad_model!(Hs, Hv, g, s)
        qs <= μ0 * slope && break
        α /= 2
    end
    if α < 1 && α < brkmin
        α = brkmin
    end
    # the step is always taken (the reference's unconditional final
    # projection; the sufficient-decrease search only engages when the
    # face breaks within (0, 1))
    _project_step!(s, xw, d, lb, ub, α)
    return s[free]
end

# Projected Newton (CG) on the free set of the bounded trust-region
# subproblem, starting from the Cauchy step s: identify the active set,
# run the reduced CG, take a projected line-search step on the face, and
# exit on the reduced-gradient criterion ‖g_free‖ ≤ cgtol·‖g_free⁰‖.
function _tron_pcg(x, g, Hv, Δ, cgtol, s, lb, ub; max_cgiter=nothing)
    n = length(x)
    maxit = max_cgiter === nothing ? n : min(n, max_cgiter)
    Hs = similar(s)
    Hs .= Hv(s)
    exit_optimal = false
    exit_pcg = false
    exit_itmax = false
    iters = 0
    xw = similar(s, Float64)
    @. xw = clamp(x + s, lb, ub)
    free = Vector{Bool}(undef, n)
    gxw = similar(s, Float64)
    gfree = Float64[]
    while !(exit_optimal || exit_pcg || exit_itmax)
        # active-set identification (the reference's tolerance-based test)
        nfree = 0
        @inbounds for i in 1:n
            δ = if -Inf < lb[i] < ub[i] < Inf
                min(sqrt(eps(Float64)) * (ub[i] - lb[i]), sqrt(eps(Float64)))
            else
                sqrt(eps(Float64))
            end
            fi = !(
                (lb[i] == xw[i] == ub[i]) || (xw[i] <= lb[i] + δ) || (xw[i] >= ub[i] - δ)
            )
            free[i] = fi
            nfree += fi
        end
        nfree > 0 || (exit_optimal=true; break)
        # model gradient at the current point xw: g + Hs
        @inbounds for i in 1:n
            gxw[i] = Hs[i] + g[i]
        end
        resize!(gfree, nfree)
        k = 1
        @inbounds for i in 1:n
            if free[i]
                gfree[k] = gxw[i]
                k += 1
            end
        end
        gfnorm = norm(gfree)
        w, cgstatus = _reduced_cg(free, Hv, gfree, Δ, cgtol; s0=s)
        w = _tron_linesearch(xw, Hv, gxw, w, free, lb, ub)
        k = 1
        @inbounds for i in 1:n
            if free[i]
                s[i] += w[k]
                k += 1
            end
        end
        Hs .= Hv(s)
        @inbounds for i in 1:n
            xw[i] = clamp(x[i] + s[i], lb[i], ub[i])
        end
        gfnorm2_sq = 0.0
        @inbounds for i in 1:n
            if free[i]
                gi = Hs[i] + g[i]
                gfnorm2_sq += gi * gi
            end
        end
        iters += 1
        if sqrt(gfnorm2_sq) <= cgtol * gfnorm
            exit_optimal = true
        elseif cgstatus == :boundary
            exit_pcg = true
        elseif iters >= maxit
            exit_itmax = true
        end
    end
    status = if exit_optimal
        "stationary point found"
    elseif exit_itmax
        "maximum number of iterations"
    else
        "on trust-region boundary"
    end
    return s, status
end

# Lin-Moré trust-region radius update (the TRONTrustRegion four-case
# formula with the model-quadratic-based factor αq and the reference
# thresholds/factors).
function _tron_radius(
    Δ,
    ratio,
    s_norm,
    αq,
    σ1=0.25,
    σ2=0.5,
    σ3=4.0,
    max_radius=min(1 / sqrt(2 * eps(Float64)), 100.0),
)
    return if ratio < 1e-4
        min(max(αq, σ1) * s_norm, σ2 * Δ)
    elseif ratio < 0.25
        max(σ1 * Δ, min(αq * s_norm, σ2 * Δ))
    elseif ratio < 0.75
        min(max_radius, max(σ1 * Δ, min(αq * s_norm, σ3 * Δ)))
    else
        min(max_radius, max(Δ, min(αq * s_norm, σ3 * Δ)))
    end
end

# Whether the approximation already holds usable curvature for dimension `n`
# (warm-starting across augmented Lagrangian subproblems).
_initialized(::AbstractHessianApprox, n::Int) = false
_initialized(H::LBFGSApprox, n::Int) = !isempty(H.s) && length(H.s[1]) == n
function _initialized(H::DenseBFGSApprox, n::Int)
    return size(H.H, 1) == n && size(H.H, 2) == n && n > 0
end
function _initialized(H::StructuredBFGSApprox, n::Int)
    return size(H.B, 1) == n && size(H.B, 2) == n && n > 0
end

function _hessmatvec!(Hv, approx::AbstractHessianApprox, v)
    apply!(Hv, approx, v)
    return Hv
end
function _hessmatvec(approx::AbstractHessianApprox, v)
    Hv = similar(v, Float64)
    _hessmatvec!(Hv, approx, v)
    return Hv
end

# Steihaug–Toint CG for the trust-region subproblem
# min ⟨g,d⟩ + ½ dᵀ(B + τI)d, ‖d‖ ≤ Δ (Levenberg dual regularization)
function _steihaug(approx, g, Δ, τ=0.0, M=nothing, cg_tol=nothing, cg_maxiter=nothing)
    n = length(g)
    maxit = cg_maxiter === nothing ? n : min(n, cg_maxiter)
    d = zeros(n)
    r = copy(g)
    # preconditioned CG: z = M⁻¹r; unpreconditioned z = r. `zr = z'r` is the
    # PCG inner product: the step length is α = zr / (p'Bp) and the
    # direction update β = zr_new / zr. An indefinite/singular preconditioner
    # (zr ≤ 0 or non-finite) falls back to the unpreconditioned residual.
    zi = M === nothing ? nothing : zeros(n)
    z = if M === nothing
        copy(g)
    else
        ldiv!(zi, M, r)
        copy(zi)
    end
    zr = dot(z, r)
    rnorm2 = dot(r, r)
    rnorm2 <= 0 && return d, false
    if !(isfinite(zr) && zr > 0)
        z .= r
        zr = rnorm2
    end
    p = .-z
    rnorm2_0 = rnorm2
    # relative residual floor (the subproblem gradient can be arbitrarily
    # small on scaled objectives; an absolute 1e-14 floor on ‖r‖² returned
    # a zero step whenever ‖g‖ < 1e-7 regardless of the requested tolerance)
    rtol2 = eps(Float64)^2 * rnorm2_0
    Bp = similar(g)
    for _ in 1:maxit
        apply!(Bp, approx, p)
        Bp .+= τ .* p
        pBp = dot(p, Bp)
        a = dot(p, p)
        dp = dot(d, p)
        d2 = dot(d, d)
        if pBp <= 0
            # negative curvature: hit the boundary along p
            b = 2 * dp
            c = d2 - Δ^2
            αb = _root_of_quadratic(a, b, c)
            return d .+ αb .* p, true
        end
        α = zr / pBp
        if d2 + 2 * α * dp + α^2 * a >= Δ^2
            b = 2 * dp
            c = d2 - Δ^2
            αb = _root_of_quadratic(a, b, c)
            return d .+ αb .* p, false
        end
        d .+= α .* p
        r .+= α .* Bp
        rnorm2new = dot(r, r)
        rnorm2new <= rtol2 && break
        # inexact CG (Dembo-Eisenstat-Steihaug): stop once the relative
        # residual reaches the requested tolerance
        cg_tol !== nothing && rnorm2new <= cg_tol^2 * rnorm2_0 && break
        if M === nothing
            z .= r
        else
            ldiv!(zi, M, r)
            z .= zi
        end
        zrnew = dot(z, r)
        if !(isfinite(zrnew) && zrnew > 0)
            z .= r
            zrnew = rnorm2new
        end
        β = zrnew / zr
        p .= .-z .+ β .* p
        zr = zrnew
        rnorm2 = rnorm2new
    end
    return d, false
end

function _root_of_quadratic(a, b, c)
    disc = b^2 - 4a * c
    disc = max(disc, 0.0)
    τ1 = (-b + sqrt(disc)) / (2a)
    τ2 = (-b - sqrt(disc)) / (2a)
    return max(τ1, τ2) > 0 ? max(τ1, τ2) : 0.0
end
