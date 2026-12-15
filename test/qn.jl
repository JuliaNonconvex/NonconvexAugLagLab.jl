using NonconvexAugLagLab, Test, LinearAlgebra, SparseArrays

@testitem "QuasiNewtonAlg: L-BFGS on the Rosenbrock function" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    r = optimize(m, QuasiNewtonAlg(), [-1.2, 1.0])
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-3
    @test abs(r.minimum) < 1e-6
end

@testitem "QuasiNewtonAlg: L-BFGS with a diagonal preconditioner" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    alg = QuasiNewtonAlg(LBFGSApprox(10; H0=DiagonalPreconditioner([1.0, 100.0])))
    r = optimize(m, alg, [-1.2, 1.0])
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-3
end

@testitem "QuasiNewtonAlg: dense BFGS inverse (default) and Hessian form" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    for form in (:inverse, :hessian)
        m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
        addvar!(m, [-5.0, -5.0], [5.0, 5.0])
        r = optimize(m, QuasiNewtonAlg(DenseBFGSApprox(form=form)), [-1.2, 1.0])
        @test norm(r.minimizer - [1.0, 1.0]) < 1e-3
    end
end

@testitem "QuasiNewtonAlg: structured sparse BFGS" begin
    using NonconvexAugLagLab, Test, LinearAlgebra, SparseArrays
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    # diagonal sparsity pattern: only the diagonal of the Hessian model is kept
    B = spdiagm(ones(2))
    r = optimize(
        m,
        QuasiNewtonAlg(StructuredBFGSApprox(B); max_iter=5000),
        [-1.2, 1.0];
        options=nothing,
    )
    @test norm(r.minimizer - [1.0, 1.0]) < 5e-2
end

@testitem "QuasiNewtonAlg: Newton trust region" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    r = optimize(
        m, QuasiNewtonAlg(NewtonTRApprox(); globalization=:trustregion), [-1.2, 1.0]
    )
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-3
end

@testitem "QuasiNewtonAlg: user-defined Hessian approximation" begin
    using NonconvexAugLagLab, Test, LinearAlgebra

    # A custom Hessian approximation through the extension API: a fixed diagonal
    # scaling that accumulates nothing.
    struct FixedDiagonalApprox <: AbstractHessianApprox
        d::Vector{Float64}
    end
    function NonconvexAugLagLab.init!(H::FixedDiagonalApprox, n, x0)
        return H
    end
    function NonconvexAugLagLab.apply!(Hv, H::FixedDiagonalApprox, v)
        Hv .= H.d .* v
        return Hv
    end
    function NonconvexAugLagLab.update!(H::FixedDiagonalApprox, s, y)
        return H
    end
    function NonconvexAugLagLab.solve!(d, H::FixedDiagonalApprox, g)
        d .= g ./ H.d
        return d
    end

    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    r = optimize(m, QuasiNewtonAlg(FixedDiagonalApprox([1.0, 1.0])), [3.0, 4.0])
    @test norm(r.minimizer) < 1e-3
end

@testitem "QuasiNewtonAlg: L-BFGS apply! is the direct Hessian matvec" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # Fixed SPD quadratic Hessian. With A-conjugate secant pairs (y = A s,
    # s₁ᵀAs₂ = 0) BFGS reproduces A exactly after the two updates, so the
    # L-BFGS compact direct form, the dense :hessian matvec and A * v must
    # all agree.
    A = [2.0 0.5; 0.5 1.0]
    s1 = [1.0, 0.0]
    s2 = [1.0, -4.0]   # s2ᵀ * A * s1 = 0
    @test dot(s2, A * s1) == 0.0
    pairs = [(s1, A * s1), (s2, A * s2)]
    dense = DenseBFGSApprox(form=:hessian)
    NonconvexAugLagLab.init!(dense, 2, nothing)
    lb = LBFGSApprox(5)
    NonconvexAugLagLab.init!(lb, 2, nothing)
    v = [0.7, -1.1]
    Bv_dense = similar(v)
    Bv_lb = similar(v)
    for (s, y) in pairs
        NonconvexAugLagLab.update!(dense, s, y)
        NonconvexAugLagLab.update!(lb, s, y)
        NonconvexAugLagLab.apply!(Bv_dense, dense, v)
        NonconvexAugLagLab.apply!(Bv_lb, lb, v)
        @test Bv_lb ≈ Bv_dense   # matches the dense BFGS :hessian matvec
    end
    @test Bv_lb ≈ A * v          # and the true Hessian product
    # with the identity H0 the direct product differs from the inverse solve
    d = similar(v)
    NonconvexAugLagLab.solve!(d, lb, v)
    @test !(d ≈ Bv_lb)
    @test d ≈ A \ v
    # apply! and solve! are exact inverses: apply! ∘ solve! is the identity
    # (the old code duplicated the inverse two-loop, making it the B⁻² map)
    w = similar(v)
    NonconvexAugLagLab.apply!(w, lb, d)
    @test w ≈ v
    # DenseBFGS form=:inverse stores B⁻¹: apply! must solve with it, so the
    # direct matvec still equals A v
    dinv = DenseBFGSApprox(form=:inverse)
    NonconvexAugLagLab.init!(dinv, 2, nothing)
    for (s, y) in pairs
        NonconvexAugLagLab.update!(dinv, s, y)
    end
    Binv_v = similar(v)
    NonconvexAugLagLab.apply!(Binv_v, dinv, v)
    @test Binv_v ≈ A * v
end

@testitem "QuasiNewtonAlg: dense BFGS skips updates with nonpositive sᵀBs" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    H = DenseBFGSApprox(form=:hessian)
    NonconvexAugLagLab.init!(H, 2, nothing)
    # an indefinite B: sy > 0 but sBs < 0 -> the direct BFGS update divides
    # by sBs and must be skipped (like StructuredBFGS), not applied
    H.H = [-1.0 0.0; 0.0 1.0]
    s = [1.0, 0.2]
    y = [0.5, 0.5]
    @test dot(s, y) > 0
    @test dot(s, H.H * s) < 0
    Bbefore = copy(H.H)
    NonconvexAugLagLab.update!(H, s, y)
    @test H.H == Bbefore
    # a positive-definite B still takes the update
    H.H = Matrix{Float64}(I, 2, 2)
    NonconvexAugLagLab.update!(H, s, y)
    @test H.H != Matrix{Float64}(I, 2, 2)
end

@testitem "QuasiNewtonAlg: trust region and TRON stop at gradient convergence" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # A fixed 2I Hessian model (the exact Hessian of sum(x.^2)): the first
    # step from [0.5, 0.5] lands exactly on the optimum and the gradient
    # vanishes. The gradient check must stop the solver after that single
    # accepted step (without it the next iteration only stops on the
    # zero-step guard).
    struct TwiceIdentityApprox <: AbstractHessianApprox end
    NonconvexAugLagLab.init!(::TwiceIdentityApprox, n, x0) = TwiceIdentityApprox()
    NonconvexAugLagLab.update!(H::TwiceIdentityApprox, s, y) = H
    NonconvexAugLagLab.apply!(Hv, ::TwiceIdentityApprox, v) = (Hv.=2 .* v; Hv)
    NonconvexAugLagLab.solve!(d, ::TwiceIdentityApprox, g) = (d.=g ./ 2; d)
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    rtr = optimize(
        m, QuasiNewtonAlg(TwiceIdentityApprox(); globalization=:trustregion), [0.5, 0.5]
    )
    @test norm(rtr.minimizer) < 1e-8
    @test rtr.iter == 1
    rtron = optimize(
        m, QuasiNewtonAlg(TwiceIdentityApprox(); globalization=:tron), [0.5, 0.5]
    )
    @test norm(rtron.minimizer) < 1e-8
    @test rtron.iter == 1
end

@testitem "QuasiNewtonAlg: TRON projected trust region" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # Box-constrained quadratic with the optimum on a bound.
    m = Model(x -> (x[1] - 1)^2 + 2 * (x[2] - 2)^2)
    addvar!(m, [0.0, 0.0], [1.0, Inf])
    r = optimize(m, QuasiNewtonAlg(; globalization=:tron, max_iter=500), [0.1, 0.1])
    @test norm(r.minimizer - [1.0, 2.0]) < 1e-4
    # Nonconvex objective with a saddle at the origin.
    m2 = Model(x -> x[1]^4 - 2 * x[1]^2)
    addvar!(m2, [-2.0], [2.0])
    r2 = optimize(m2, QuasiNewtonAlg(; globalization=:tron, max_iter=500), [0.1])
    @test abs(abs(r2.minimizer[1]) - 1.0) < 1e-3
    @test abs(r2.minimum + 1.0) < 1e-4
    # The AL wrapper accepts :tron through sub_options.
    m3 = Model(x -> sum(x .^ 2))
    addvar!(m3, [-5.0, -5.0], [5.0, 5.0])
    add_ineq_constraint!(m3, x -> 2 - x[1] - x[2])
    r3 = optimize(
        m3,
        AugLagAlg(),
        [1.5, 1.5];
        options=AugLagOptions(sub_options=(; max_iter=200, tol=1e-6, globalization=:tron)),
    )
    @test norm(r3.minimizer - [1.0, 1.0]) < 1e-3
end

@testitem "QuasiNewtonAlg: coverage branches" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra, SparseArrays
    const NC = NonconvexCore
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 2)^2)
    addvar!(m, [-10.0, -10.0], [10.0, 10.0])
    # DenseBFGSApprox form=:hessian with Powell damping off on a nonconvex
    # objective: the secant matrix turns indefinite and solve! falls back to
    # steepest descent.
    mnc = Model(x -> x[1]^4 - 2 * x[1]^2)
    addvar!(mnc, [-2.0], [2.0])
    rnc = optimize(
        mnc,
        QuasiNewtonAlg(DenseBFGSApprox(form=:hessian); damping=false, max_iter=500),
        [0.1],
    )
    @test abs(abs(rnc.minimizer[1]) - 1.0) < 1e-2
    # StructuredBFGSApprox direct-Hessian update (sparse pattern).
    r = optimize(
        m, QuasiNewtonAlg(StructuredBFGSApprox(spdiagm(ones(2))); max_iter=500), [0.0, 0.0]
    )
    @test norm(r.minimizer - [1.0, 2.0]) < 1e-2
    # StructuredBFGSApprox rejects form=:inverse at construction.
    @test_throws ArgumentError StructuredBFGSApprox(spdiagm([1.0, 1.0]); form=:inverse)
    # a dense Matrix container applies the full dense BFGS update (no
    # sparsity pattern is assumed from its zero entries)
    Hdense = StructuredBFGSApprox(zeros(2, 2))
    NonconvexAugLagLab.init!(Hdense, 2, nothing)
    NonconvexAugLagLab.update!(Hdense, [1.0, 0.0], [2.0, 0.5])
    @test Hdense.B[1, 2] != 0.0
    # DenseBFGSApprox with a factorized direct Hessian.
    r = optimize(
        m, QuasiNewtonAlg(DenseBFGSApprox(form=:hessian); max_iter=500), [0.0, 0.0]
    )
    @test norm(r.minimizer - [1.0, 2.0]) < 1e-2
    # Backtracking exhaustion returns (0, fx): every halving lands in the
    # barrier region (f = Inf below 1), so Armijo never holds.
    res = NonconvexAugLagLab._backtracking_linesearch(
        x -> x[1] < 1 ? Inf : x[1]^2, [1.0], [-0.9], 1.0, [2.0]
    )
    @test res == (0.0, 1.0)
    # reference TRON: the box-constrained quadratic converges from a
    # corner-ish start (the Cauchy + projected CG path).
    m3 = Model(x -> (x[1] - 1)^2 + 2 * (x[2] - 2)^2)
    addvar!(m3, [0.0, 0.0], [1.0, Inf])
    r3 = optimize(m3, QuasiNewtonAlg(; globalization=:tron, max_iter=500), [0.1, 0.1])
    @test norm(r3.minimizer - [1.0, 2.0]) < 1e-4
    # Second-order corrections (rejected step, soc rescue).
    m4 = Model(x -> x[1]^4 - 2 * x[1]^2)
    addvar!(m4, [-2.0], [2.0])
    r4 = optimize(
        m4,
        QuasiNewtonAlg(
            NewtonTRApprox();
            globalization=:trustregion,
            soc=true,
            delta0=10.0,
            max_iter=500,
        ),
        [0.1],
    )
    @test abs(abs(r4.minimizer[1]) - 1.0) < 1e-2
    # Negative curvature in TRON: exact (Newton) Hessian is indefinite near 0.
    r5 = optimize(
        m4, QuasiNewtonAlg(NewtonTRApprox(); globalization=:tron, max_iter=500), [0.1]
    )
    @test abs(abs(r5.minimizer[1]) - 1.0) < 1e-2
    # Steihaug CG runs >= 2 sweeps on an ill-conditioned quadratic.
    m6 = Model(x -> x[1]^2 + 100 * x[2]^2)
    addvar!(m6, [-10.0, -10.0], [10.0, 10.0])
    r6 = optimize(
        m6,
        QuasiNewtonAlg(; globalization=:trustregion, tol=1e-10, max_iter=500),
        [1.0, 1.0],
    )
    @test norm(r6.minimizer) < 1e-3
end

@testitem "QuasiNewtonAlg: remaining internal branches" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra, SparseArrays
    const NC = NonconvexCore
    # StructuredBFGSApprox solve! with a non-SPD structural matrix falls
    # back to the steepest-descent direction.
    d = zeros(2)
    Hbad = StructuredBFGSApprox(spdiagm([-1.0, 1.0]))
    NonconvexAugLagLab.solve!(d, Hbad, [1.0, 1.0])
    @test d == [1.0, 1.0]
    # damped secant: nonpositive sᵀBs returns y unchanged.
    @test NonconvexAugLagLab._damped_secant([1.0], [1.0], [-1.0]) == [1.0]
    # reference TRON negative curvature: a negative-definite model rides
    # to the trust-region boundary in the reduced CG
    wneg, negstatus = NonconvexAugLagLab._reduced_cg([true], v -> -v, [1.0], 10.0, 0.1)
    @test negstatus == :boundary
    @test norm(wneg) ≈ 10.0
end

@testitem "QuasiNewtonAlg: preconditioned Steihaug CG under the trust region" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    alg = QuasiNewtonAlg(
        LBFGSApprox(10; H0=DiagonalPreconditioner([1.0, 100.0]));
        globalization=:trustregion,
        max_iter=500,
    )
    r = optimize(m, alg, [-1.2, 1.0])
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-3
end

@testitem "QuasiNewtonAlg: projected-gradient stopping at bound-constrained optima" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # Unconstrained minimum [1.5, 1.5] lies outside the box: the solution is
    # [1.0, 1.0] where the RAW gradient is [-1, -1] (nonzero) but the
    # box-PROJECTED gradient is zero. Without projected stopping the
    # raw-gradient test can never fire and the driver burns the budget.
    for globalization in (:backtracking, :trustregion)
        m = Model(x -> sum((x .- [1.5, 1.5]) .^ 2))
        addvar!(m, [0.0, 0.0], [1.0, 1.0])
        r = optimize(
            m,
            QuasiNewtonAlg(;
                max_iter=50, tol=1e-8, globalization=globalization, projected_stop=true
            ),
            [0.5, 0.5],
        )
        @test r.minimizer ≈ [1.0, 1.0] atol = 1e-6
        # the reported KKT residual is the projected-gradient norm and the
        # result carries a populated convergence snapshot
        @test r.tol.kkt == 1e-8
        @test r.convstate !== nothing
        @test r.convstate.kkt_residual < 1e-6
        @test r.convstate.kkt_converged
        # iterations left on the table: the solver stopped before the budget
        @test r.iter < 50
    end
end

@testitem "QuasiNewtonAlg: hybrid curvature Gauss-Newton terms" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # the GN matvec matches the explicit w*J'J product
    c = x -> [x[1] + 2x[2], x[2] - x[1]]
    x = [0.3, -0.7]
    w = 3.0
    t = NAL.GaussNewtonTerm(c, w, copy(x))
    v = [0.2, -0.4]
    Hv = zeros(2)
    NAL.apply_term!(Hv, t, v)
    J = [1.0 2.0; -1.0 1.0]
    @test Hv ≈ w * J' * (J * v) atol = 1e-6
    # the active-set mask restricts the rows exactly
    c2 = x -> [x[1], x[2]]
    t2 = NAL.GaussNewtonTerm(c2, 2.0, copy(x), BitVector([true, false]))
    Hv2 = zeros(2)
    NAL.apply_term!(Hv2, t2, v)
    J2 = [1.0 0.0; 0.0 1.0]
    D = [1.0 0.0; 0.0 0.0]
    @test Hv2 ≈ 2.0 * J2' * D * (J2 * v) atol = 1e-6
    # end-to-end with the hybrid curvature
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=200, curvature=:hybrid)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
end

@testitem "QuasiNewtonAlg: hybrid curvature JuMP exact-Jacobian terms" begin
    using NonconvexAugLagLab, Test, LinearAlgebra, JuMP, NonconvexCore
    # a JuMP-converted model with a NONLINEAR (quadratic) constraint
    # converges under the hybrid curvature: the exact sparse Jacobian
    # matvecs (JumpGaussNewtonTerm) engage, and with the second-order
    # labels the exact mu-weighted curvature (JumpLagrangianTerm) does too.
    jm = JuMP.Model()
    JuMP.@variable(jm, -5 <= x[1:2] <= 5)
    JuMP.@objective(jm, Min, sum(x .^ 2))
    JuMP.@NLconstraint(jm, x[1]^2 + x[2] == 1)
    JuMP.@constraint(jm, x[1] <= 0.9)
    dm = NonconvexCore.DictModel(jm)
    x0 = NonconvexCore.getinit(dm)
    r = optimize(
        dm,
        AugLagAlg(),
        x0;
        options=AugLagOptions(;
            max_iter=200, curvature=:hybrid, second_order=SecondOrderSelection()
        ),
    )
    xv = r.minimizer[:x]
    @test abs(xv[1]^2 + xv[2] - 1) < 1e-3
    @test xv[1] <= 0.9 + 1e-6
end

@testitem "QuasiNewtonAlg: hybrid JumpLagrangianTerm exact mu-weighted curvature" begin
    using NonconvexAugLagLab, Test, LinearAlgebra, JuMP, NonconvexCore
    # on the quadratic constraint x1^2 + x2^2 <= 10 the mu-weighted
    # curvature is mu * 2I; the term's matvec must match mu*2*v
    jm = JuMP.Model()
    JuMP.@variable(jm, -5 <= x[1:2] <= 5)
    JuMP.@objective(jm, Min, 0.0)
    JuMP.@constraint(jm, x[1]^2 + x[2]^2 <= 10)
    dm = NonconvexCore.DictModel(jm)
    je = NonconvexAugLagLab._jump_evaluator(dm.objective)
    @test je !== nothing
    x = [1.0, 2.0]
    μ = [1.5]
    t = NonconvexAugLagLab.JumpLagrangianTerm(je, μ, x)
    v = [0.3, -0.2]
    Hv = zeros(2)
    NonconvexAugLagLab.apply_term!(Hv, t, v)
    @test Hv ≈ 1.5 * 2.0 .* v atol = 1e-8
end

@testitem "QuasiNewtonAlg: inexact Steihaug CG tolerance" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # a loose relative CG tolerance still returns a valid (descent) step
    H = NAL.LBFGSApprox(5)
    NAL.init!(H, 2, zeros(2))
    g = [1.0, 0.5]
    d1, _ = NAL._steihaug(H, g, 10.0, 0.0, nothing, 1e-2)
    d2, _ = NAL._steihaug(H, g, 10.0, 0.0, nothing, nothing)
    @test norm(d1) > 0
    @test norm(d2) > 0
    # both are descent directions for a positive-definite model
    @test dot(g, d1) < 0
    @test dot(g, d2) < 0
    # validation
    @test_throws ArgumentError NAL.QuasiNewtonAlg(; cg_tol=0.0)
end

@testitem "QuasiNewtonAlg: hybrid structured secant and CG preconditioning" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    qn = NAL.LBFGSApprox(5)
    comp = NAL.CompositeHessianApprox(qn, x -> ())
    # the composite deliberately exposes no CG preconditioner (measured
    # harmful on case5: the remainder-only inverse badly scales the
    # exact-term-dominated system)
    @test NAL._steihaug_precond(comp) === nothing
    # the structured-secant update subtracts the exact terms' curvature
    # from the secant pair: with a single unit Gauss-Newton term, the QN
    # receives y - w*J'J*s
    gn = NAL.GaussNewtonTerm(x -> [x[1]], 2.0, [1.0])
    comp2 = NAL.CompositeHessianApprox(NAL.LBFGSApprox(2), x -> (gn,))
    NAL.init!(comp2, 1, [1.0])
    comp2.terms[] = (gn,)
    s = [0.5]
    y = [1.7]
    y_qn = copy(y)
    ty = zeros(1)
    NAL.apply_term!(ty, gn, s)
    y_qn .-= ty
    # the QN model's history receives the corrected pair: reproduce via a
    # fresh L-BFGS and compare the stored secants
    qn_ref = NAL.LBFGSApprox(2)
    NAL.init!(qn_ref, 1, [1.0])
    NAL.update!(qn_ref, s, y_qn)
    NAL.update!(comp2, s, y)
    @test comp2.qn.s[1] == qn_ref.s[1]
    @test comp2.qn.y[1] ≈ qn_ref.y[1]
    # the two-loop recursion serves as ldiv!
    qn2 = NAL.LBFGSApprox(5)
    NAL.init!(qn2, 2, zeros(2))
    r = [1.0, -0.5]
    z = zeros(2)
    NAL.LinearAlgebra.ldiv!(z, qn2, r)
    @test z == r  # identity base operator, empty history
end

@testitem "QuasiNewtonAlg: split-secant structured update" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # phi = 2*x1^2 with grad phi = [4x1, 0]
    φgrad = x -> [4x[1], 0.0]
    rem = NAL.LBFGSApprox(5)
    pen = NAL.LBFGSApprox(5)
    H = NAL.SplitSecantApprox(rem, pen, φgrad)
    NAL.init!(H, 2, zeros(2))
    x = [1.0, 1.0]
    xnew = [1.5, 1.2]
    s = xnew .- x
    y = [3.0, 1.0]
    NAL.update!(H, s, y, x, xnew)
    Δ = φgrad(xnew) .- φgrad(x)
    @test H.qn_pen.s[1] == s
    @test H.qn_pen.y[1] ≈ Δ
    @test H.qn_rem.y[1] ≈ y .- Δ
    # the penalty model's inverse is the CG preconditioner
    @test NAL._steihaug_precond(H) === pen
end

@testitem "QuasiNewtonAlg: reference TRON routines" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    Hv = v -> 2.0 .* v
    x = [1.0, 1.0]
    g = [1.0, 0.5]
    lb = [-10.0, -10.0]
    ub = [10.0, 10.0]
    # Cauchy step: satisfies q(s) <= μ0 s'g and ||s|| <= μ1 Δ
    α, s = NAL._tron_cauchy(x, g, Hv, 10.0, 1.0, lb, ub)
    @test norm(s) <= 10.0 + 1e-12
    qs = dot(g, s) + dot(s, Hv(s)) / 2
    @test qs <= 1e-2 * dot(g, s)
    @test dot(g, s) < 0
    # negative curvature rides to the trust-region boundary
    w, status = NAL._reduced_cg([true, true], v -> -v, [1.0, 0.0], 10.0, 0.1)
    @test status == :boundary
    @test norm(w) ≈ 10.0 atol = 1e-8
    # the projected CG returns a descent step from the Cauchy point
    d, st = NAL._tron_pcg(x, g, Hv, 10.0, 0.1, zeros(2), lb, ub)
    @test norm(d) > 0
    @test dot(g, d) < 0
    # the Lin-Moré radius update is positive and monotone in the ratio
    for r in (0.0, 0.1, 0.5, 0.9)
        @test NAL._tron_radius(1.0, r, 0.5, 4.0) > 0
    end
    @test NAL._tron_radius(1.0, 0.0, 0.5, 4.0) <= 1.0
    @test NAL._tron_radius(1.0, 0.9, 0.5, 4.0) >= 1.0
end

@testitem "QuasiNewtonAlg: composite/split/fdgrad internals" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # CompositeHessianApprox: reset! and the QN inverse as solve!
    qn = NAL.LBFGSApprox(5)
    comp = NAL.CompositeHessianApprox(qn, x -> ())
    NAL.init!(comp, 2, zeros(2))
    d = zeros(2)
    NAL.solve!(d, comp, [1.0, -0.5])
    @test d == [1.0, -0.5]  # identity base operator
    NAL.reset!(comp)
    @test isempty(comp.qn.s)
    # SplitSecantApprox: solve!/apply!/reset! routing
    rem = NAL.LBFGSApprox(2)
    pen = NAL.LBFGSApprox(2)
    φgrad = x -> [2x[1], 0.0]
    split = NAL.SplitSecantApprox(rem, pen, φgrad)
    NAL.init!(split, 2, zeros(2))
    NAL.update!(split, [0.5, 0.0], [1.0, 0.0], [0.0, 0.0], [0.5, 0.0])
    # the penalty model carries phi's exact secant pair
    @test split.qn_pen.y[1] ≈ [1.0, 0.0]
    # solve! delegates to the penalty model (the preconditioner)
    dd = zeros(2)
    NAL.solve!(dd, split, [2.0, 0.0])
    @test dd == [1.0, 0.0]  # two-loop with the pair: H0=I, one pair
    # apply! sums the two models
    Bv = zeros(2)
    NAL.apply!(Bv, split, [1.0, 1.0])
    @test length(Bv) == 2
    NAL.reset!(split)
    @test isempty(split.qn_rem.s) && isempty(split.qn_pen.s)
    # FDGradHessianApprox: one-sided finite difference of the gradient
    f = x -> (x[1] - 1)^2 + 2 * x[2]^2
    grad = x -> [2(x[1] - 1), 4x[2]]
    H = NAL.FDGradHessianApprox(grad)
    NAL.init!(H, 2, [0.3, -0.2])
    NAL._rebind_terms!(H, [0.3, -0.2], grad([0.3, -0.2]))
    Hv = zeros(2)
    NAL.apply!(Hv, H, [1.0, 0.5])
    @test Hv ≈ [2.0, 2.0] atol = 1e-5  # H = diag(2, 4)
    @test NAL._is_newton(H)
    NAL.reset!(H)
    @test isempty(H.x) == false  # reset keeps the allocation
    dd = zeros(2)
    NAL.solve!(dd, H, [1.0, 2.0])
    @test dd == [1.0, 2.0]  # solve! copies the gradient (steepest descent)
    # the generic _initialized fallback serves approximation types without
    # their own warm-start state
    struct _BareApprox <: NAL.AbstractHessianApprox end
    @test NAL._initialized(_BareApprox(), 2) == false
    # the L-BFGS two-loop serves as the Steihaug preconditioner
    P = NAL.LBFGSApprox(3)
    NAL.init!(P, 2, zeros(2))
    z = zeros(2)
    NAL.LinearAlgebra.ldiv!(z, P, [1.0, -0.5])
    @test z == [1.0, -0.5]
    dpre, _ = NAL._steihaug(P, [1.0, -0.5], 10.0, 0.0, P)
    @test dot([1.0, -0.5], dpre) < 0
end

@testitem "QuasiNewtonAlg: reference TRON line search and iteration-cap exits" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # 1D line-search branches: with B = 2I the full step satisfies the
    # sufficient-decrease test and breaks immediately
    wfull = NAL._tron_linesearch([0.5], v -> 2.0 .* v, [1.0], [-1.0], [true], [0.0], [10.0])
    @test wfull == [-0.5]
    # with B = 10I the decrease fails until the backtrack crosses the
    # breakpoint (brkmin = 0.3): the fallback clamps the step to it
    wbrk = NAL._tron_linesearch([0.5], v -> 10.0 .* v, [1.0], [-1.0], [true], [0.2], [10.0])
    @test wbrk ≈ [-0.3] atol = 1e-12
    # the PCG with a tiny iteration cap and an unconverged CG takes the
    # exit_itmax path (nonlinear matvecs keep the reduced CG from
    # converging in its sweep)
    Hvnl = v -> [v[1] + 0.01 * v[2]^2, v[2] + 0.01 * v[1]^2]
    s, status = NAL._tron_pcg(
        [0.0, 0.0],
        [1.0, 1.0],
        Hvnl,
        10.0,
        0.0,
        zeros(2),
        [-10.0, -10.0],
        [10.0, 10.0];
        max_cgiter=0,
    )
    @test status == "maximum number of iterations"
    # and an unconstrained quadratic exits with the stationary status
    s2, status2 = NAL._tron_pcg(
        [1.0, 1.0],
        [1.0, 0.5],
        v -> 2.0 .* v,
        10.0,
        0.1,
        zeros(2),
        [-10.0, -10.0],
        [10.0, 10.0],
    )
    @test status2 == "stationary point found"
    @test dot([1.0, 0.5], s2) < 0
end

@testitem "QuasiNewtonAlg: preconditioned Steihaug step length" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # a diagonal preconditioner M = 2I as an AbstractHessianApprox with
    # solve! = M⁻¹ g: with B = I the preconditioned CG must take the exact
    # step d = -g in one iteration (α = (z'r)/(p'Bp) = zr/pBp, not r'r/pBp)
    struct HalfApprox <: AbstractHessianApprox end
    NAL.solve!(d, ::HalfApprox, g) = (d.=g ./ 2; d)
    H = NAL.LBFGSApprox(5)
    NAL.init!(H, 2, zeros(2))
    d, _ = NAL._steihaug(H, [1.0, 2.0], 100.0, 0.0, HalfApprox(), nothing, nothing)
    @test d ≈ [-1.0, -2.0]
end

@testitem "QuasiNewtonAlg: L-SR1 zero update and dense BFGS failed Cholesky" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    S = LimitedMemorySR1Approx(5)
    NAL.init!(S, 2, zeros(2))
    NAL.update!(S, [1.0, 0.0], [1.0, 0.0])   # u = y - B0 s = 0 → rejected
    @test isempty(S.α)
    Hv = zeros(2)
    NAL.apply!(Hv, S, [1.0, 0.0])
    @test all(isfinite, Hv)
    # a valid pair still updates
    NAL.update!(S, [1.0, 0.0], [2.0, 0.0])
    @test length(S.α) == 1
    @test NAL.apply!(zeros(2), S, [1.0, 0.0]) ≈ [2.0, 0.0]
    # DenseBFGS form=:hessian: an indefinite matrix falls back to the
    # gradient direction instead of garbage from a failed Cholesky
    D = DenseBFGSApprox(form=:hessian)
    NAL.init!(D, 2, zeros(2))
    D.H = [-2.0 0.0; 0.0 1.0]
    d = zeros(2)
    NAL.solve!(d, D, [1.0, 1.0])
    @test d == [1.0, 1.0]
    # unknown forms are rejected at construction
    @test_throws ArgumentError DenseBFGSApprox(form=:bogus)
end

@testitem "QuasiNewtonAlg: TRON refreshes exact-Hessian models" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    approx = NewtonTRApprox()
    r = optimize(m, QuasiNewtonAlg(approx; globalization=:tron, max_iter=5), [0.5, 0.5])
    @test norm(r.minimizer) < 1e-8
    @test r.iter == 1
    @test approx.H ≈ [2.0 0.0; 0.0 2.0]
end

@testitem "QuasiNewtonAlg: strong Wolfe line search" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    f = x -> x[1]^4
    g = x -> [4 * x[1]^3]
    x = [1.0]
    d = [-2.0]
    fx = f(x)
    gx = g(x)
    dg = dot(gx, d)
    α, fnew, gnew = NAL._wolfe_linesearch(f, g, x, d, fx, gx)
    @test 0 < α
    @test fnew <= fx + 1e-4 * α * dg          # Armijo condition
    gxnew = gnew === nothing ? g(x .+ α .* d) : gnew
    @test abs(dot(gxnew, d)) <= 0.9 * abs(dg)  # strong curvature condition
    # end-to-end :wolfe globalization converges on Rosenbrock
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    rw = optimize(m, QuasiNewtonAlg(; globalization=:wolfe, max_iter=200), [-1.2, 1.0])
    @test norm(rw.minimizer - [1.0, 1.0]) < 1e-3
    # :wolfe and :backtracking are distinct algorithms (different paths on
    # a problem where the greedy Armijo step overshoots the Wolfe bracket)
    rb = optimize(
        m, QuasiNewtonAlg(; globalization=:backtracking, max_iter=200), [-1.2, 1.0]
    )
    @test rw.iter != rb.iter || rw.minimizer != rb.minimizer
end

@testitem "QuasiNewtonAlg: result fields track convergence and evaluations" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    r_cut = optimize(m, QuasiNewtonAlg(; max_iter=2, tol=1e-30), [-1.2, 1.0])
    @test r_cut.maxiter_reached
    @test r_cut.fcalls > 0
    r_ok = optimize(m, QuasiNewtonAlg(; max_iter=500), [-1.2, 1.0])
    @test !r_ok.maxiter_reached
    @test r_ok.fcalls > r_ok.iter   # fcalls counts objective evaluations
end

@testitem "QuasiNewtonAlg: driver validation and curvature/globalization guards" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra, SparseArrays
    const NAL = NonconvexAugLagLab
    @test_throws ArgumentError QuasiNewtonAlg(; delta0=0.0)
    @test_throws ArgumentError QuasiNewtonAlg(; max_iter=-1)
    @test_throws ArgumentError QuasiNewtonAlg(; tol=-1.0)
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    # curvature models without a usable inverse solve require a trust region
    @test_throws ArgumentError optimize(
        m, QuasiNewtonAlg(NewtonTRApprox(); globalization=:backtracking), [1.0, 1.0]
    )
    @test_throws ArgumentError optimize(
        m, QuasiNewtonAlg(NAL.FDGradHessianApprox(x -> zeros(2)); max_iter=1), [1.0, 1.0]
    )
    comp = NAL.CompositeHessianApprox(LBFGSApprox(5), x -> ())
    @test_throws ArgumentError optimize(
        m, QuasiNewtonAlg(comp; globalization=:backtracking), [1.0, 1.0]
    )
    # warm-start initialization checks for the dense/structured models
    d = DenseBFGSApprox(form=:inverse)
    @test !NAL._initialized(d, 2)
    NAL.init!(d, 2, nothing)
    @test NAL._initialized(d, 2)
    @test !NAL._initialized(d, 3)
    sB = StructuredBFGSApprox(spdiagm(ones(2)))
    NAL.init!(sB, 2, nothing)
    @test NAL._initialized(sB, 2)
    # a bound-projected stationary point returns the zero Cauchy step
    # without any Hessian-vector product
    calls = Ref(0)
    Hv = v -> (calls[] += 1; copy(v))
    αc, sc = NAL._tron_cauchy([0.0], [1.0], Hv, 10.0, 1.0, [0.0], [1.0])
    @test sc == [0.0]
    @test calls[] == 0
    # an already stationary start exits immediately (iter = 0)
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    r0 = optimize(m2, QuasiNewtonAlg(; max_iter=10), [0.0, 0.0])
    @test r0.iter == 0
    @test r0.tol.kkt == 1e-6
    @test r0.convstate !== nothing
    @test r0.convstate.kkt_residual < 1e-8
    @test r0.convstate.kkt_converged
    # an out-of-box start is projected into the box
    m3 = Model(x -> (x[1] - 1.0)^2)
    addvar!(m3, [0.0], [0.5])
    r3 = optimize(m3, QuasiNewtonAlg(; max_iter=50), [-3.0])
    @test r3.minimizer ≈ [0.5] atol = 1e-5
end

@testitem "QuasiNewtonAlg: small-gradient trust-region steps are not truncated" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # A scale-small objective has a gradient below 1e-7: the Steihaug CG must
    # not treat that as a zero residual (the old absolute 1e-14 floor on
    # ‖r‖² returned a zero step regardless of the requested tolerance)
    m = Model(x -> 1e-8 * sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    r = optimize(
        m, QuasiNewtonAlg(; tol=1e-12, max_iter=100, globalization=:trustregion), [1.0, 1.0]
    )
    @test norm(r.minimizer) < 1e-3
    @test r.tol.kkt == 1e-12
    @test r.convstate.kkt_residual < 1e-11
    # large objective offsets are handled by the trust-region subproblem too
    m2 = Model(x -> -1e6 + (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    r2 = optimize(m2, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=200))
    @test r2.status == :kkt_converged
    @test norm(r2.minimizer - [0.0, 1.0]) < 1e-3
end

@testitem "QuasiNewtonAlg: cache validation, TRON radius/status and convstate" begin
    using NonconvexAugLagLab, Test, LinearAlgebra, SparseArrays
    const NAL = NonconvexAugLagLab
    # Direct user mutation of the dense BFGS matrix invalidates the cached
    # factorization (no stale solves).
    Hinv = DenseBFGSApprox(form=:inverse)
    NAL.init!(Hinv, 2, zeros(2))
    bv = zeros(2)
    NAL.apply!(bv, Hinv, [1.0, 1.0])
    @test bv ≈ [1.0, 1.0]
    Hinv.H .= 2.0 .* Matrix(I, 2, 2)
    NAL.apply!(bv, Hinv, [1.0, 1.0])
    @test bv ≈ [0.5, 0.5]
    Hh = DenseBFGSApprox(form=:hessian)
    NAL.init!(Hh, 2, zeros(2))
    dh = zeros(2)
    NAL.solve!(dh, Hh, [1.0, 2.0])
    Hh.H .= 2.0 .* Matrix(I, 2, 2)
    NAL.solve!(dh, Hh, [1.0, 2.0])
    @test dh ≈ [0.5, 1.0]
    # Structured BFGS cache validation too
    B = spdiagm(ones(2))
    Hs = StructuredBFGSApprox(B)
    NAL.init!(Hs, 2, zeros(2))
    NAL.solve!(dh, Hs, [1.0, 2.0])
    Hs.B .= 2.0 .* spdiagm(ones(2))
    NAL.solve!(dh, Hs, [1.0, 2.0])
    @test dh ≈ [0.5, 1.0]
    # Reduced CG accounts for the existing Cauchy step: with s0 = 0.8 and
    # Δ = 1 the boundary step is w = 0.2 (‖s0 + w‖ = 1), not w = 1.
    w, st = NAL._reduced_cg([true], v -> v, [-1.0], 1.0, 0.1; s0=[0.8])
    @test st == :boundary
    @test w ≈ [0.2] atol = 1e-12
    # Cauchy small-step status is reported through the status keyword
    cstat = Ref(:success)
    NAL._tron_cauchy([0.0], [1.0], v -> v, 0.0, 1.0, [-10.0], [10.0]; status=cstat)
    @test cstat[] == :small_step
    # GenericResult carries the convergence state and tol is a Tolerance
    m = Model(x -> (x[1] - 1.0)^2)
    addvar!(m, [-5.0], [5.0])
    r = optimize(m, QuasiNewtonAlg(; tol=1e-7), [0.0])
    @test r.convstate !== nothing
    @test r.convstate.kkt_converged
    @test r.convstate.kkt_residual < 1e-7
    @test r.tol.kkt == 1e-7
end

@testitem "QuasiNewtonAlg: TRON rejects non-finite trials" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # The objective is NaN beyond x = 0.5; the first TRON trial can land
    # outside the finite domain. The solver must reject/shrink instead of
    # poisoning the trust-region radius with NaNs.
    m = Model(x -> x[1] >= 0.5 ? NaN : (x[1] - 1.0)^2)
    addvar!(m, [-5.0], [5.0])
    r = optimize(
        m, QuasiNewtonAlg(NewtonTRApprox(); globalization=:tron, max_iter=100), [0.0]
    )
    @test all(isfinite, r.minimizer)
    @test isfinite(r.minimum)
    @test r.convstate !== nothing
    @test isfinite(r.convstate.kkt_residual)
    # A curvature model producing NaN must not produce a NaN iterate/result
    struct NaNCurvatureApprox <: AbstractHessianApprox end
    NonconvexAugLagLab.init!(H::NaNCurvatureApprox, n, x0) = H
    NonconvexAugLagLab.apply!(Hv, ::NaNCurvatureApprox, v) = fill!(Hv, NaN)
    NonconvexAugLagLab.solve!(d, ::NaNCurvatureApprox, g) = fill!(d, NaN)
    NonconvexAugLagLab.update!(::NaNCurvatureApprox, s, y) = nothing
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    r2 = optimize(
        m2,
        QuasiNewtonAlg(NaNCurvatureApprox(); globalization=:tron, max_iter=5),
        [1.0, 1.0],
    )
    @test all(isfinite, r2.minimizer)
    @test isfinite(r2.minimum)
end
