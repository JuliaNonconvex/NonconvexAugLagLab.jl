using NonconvexAugLagLab, NonconvexIpopt, NonconvexSemidefinite, Test, LinearAlgebra

@testitem "AugLagAlg: semidefinite constraint (projected ALM)" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra
    # min x² s.t. x ≥ 2 via a 1x1 PSD constraint x - 2 ≥ 0 → x = 2.
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    r = optimize(m, AugLagAlg(), [0.0])
    @test abs(r.minimizer[1] - 2.0) < 1e-4
    @test abs(r.minimum - 4.0) < 1e-4
    @test r.status == :kkt_converged
end

@testitem "AugLagAlg: scalar vs 1x1 PSD formulation equivalence" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra
    # the same constraint g = 2 - x ≤ 0 as a scalar inequality and as a
    # 1x1 PSD constraint x - 2 ⪰ 0: both formulations converge to the same
    # KKT point x = 2 (μ = 4), and both report complete KKT convergence
    ms = Model(x -> x[1]^2)
    addvar!(ms, [-5.0], [5.0])
    add_ineq_constraint!(ms, x -> [2.0 - x[1]], [0.0])
    rs = optimize(ms, AugLagAlg(), [0.0])
    @test rs.status == :kkt_converged
    mp = Model(x -> x[1]^2)
    addvar!(mp, [-5.0], [5.0])
    add_sd_constraint!(mp, x -> [x[1] - 2.0;;])
    rp = optimize(mp, AugLagAlg(), [0.0])
    @test rp.status == :kkt_converged
    @test abs(rp.minimizer[1] - rs.minimizer[1]) < 1e-4
    @test abs(rp.minimum - rs.minimum) < 1e-4
end

@testitem "AugLagAlg: two-level semi-proximal inner loop" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    r = optimize(m, AugLagAlg(), [0.0]; options=AugLagOptions(two_level=true))
    @test abs(r.minimizer[1] - 2.0) < 1e-3
    # guards: requires relaxed sd constraints, positive parameters
    m2 = Model(x -> x[1]^2)
    addvar!(m2, [-5.0], [5.0])
    @test_throws ArgumentError optimize(
        m2, AugLagAlg(), [0.0]; options=AugLagOptions(two_level=true)
    )
    @test_throws ArgumentError AugLagOptions(two_level_iters=0)
    @test_throws ArgumentError AugLagOptions(two_level_tau=0.0)
end

@testitem "AugLagAlg: logdet nonlinear-rescaling kernels" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    for penalty in (:logdet, :mixed_logdet)
        r = optimize(m, AugLagAlg(), [0.0]; options=AugLagOptions(penalty=penalty))
        @test abs(r.minimizer[1] - 2.0) < 1e-3
        @test abs(r.minimum - 4.0) < 1e-3
    end
end

@testitem "AugLagAlg: SQSDP sequential quadratic semidefinite programming" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, NonconvexIpopt, Test, LinearAlgebra
    # min x² s.t. x ≥ 2 via a 1x1 LMI x - 2 ≥ 0 → x = 2.
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    opts = SQSDPOptions(
        max_iter=30,
        sub_solver=BarrierAlg(IpoptAlg()),
        sub_options=BarrierOptions(sub_options=IpoptOptions()),
    )
    r = optimize(m, SQSDPAlg(), [3.0]; options=opts)
    @test abs(r.minimizer[1] - 2.0) < 1e-3
    @test abs(r.minimum - 4.0) < 1e-3
    # the sub-solver is required
    @test_throws ArgumentError optimize(m, SQSDPAlg(), [3.0])
end

@testitem "AugLagAlg: sd kept hard requires the sub-solver to support it" begin
    using NonconvexAugLagLab, NonconvexIpopt, NonconvexSemidefinite, Test, LinearAlgebra
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    options = AugLagOptions(
        relaxed=RelaxConstraintSelection(sd=false), sub_options=IpoptOptions(max_iter=10)
    )
    # Ipopt does not support sd constraints; the strict capability check errors.
    @test_throws ArgumentError optimize(m, AugLagAlg(IpoptAlg()), [0.0]; options=options)
end

@testitem "AugLagAlg: sd warm continuation with nonzero objective scale" begin
    using NonconvexAugLagLab, NonconvexCore, NonconvexSemidefinite, Test, LinearAlgebra
    # A warm restart whose start point has |f| > 1 rescales the objective
    # (fscale = |f(x0)| = 4) while the sd terms stay unscaled: the cone
    # stationarity lifts by fscale and both solves must still converge to
    # the same KKT point with the PSD multipliers warm-continued.
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0])
    ws = Workspace(vm, AugLagAlg(), x0; options=AugLagOptions(warm_continue=true))
    r1 = NonconvexCore.optimize!(ws)
    @test r1.status == :kkt_converged
    @test abs(r1.minimizer[1] - 2.0) < 1e-4
    Y1 = copy(ws.state.Y[1])
    r2 = NonconvexCore.optimize!(ws)
    @test r2.status == :kkt_converged
    @test abs(r2.minimizer[1] - 2.0) < 1e-4
    # the PSD multiplier was warm-continued (the first solve's converged
    # dual is 4; the second solve's fscale = 4 rescales the subproblem dual
    # to 1, and the original-unit effective dual fscale·Z = 4 is reported
    # through the residual snapshot)
    @test norm(ws.state.Y[1] - Y1) > 0.5
    # the combined stationarity vanishes (∇f = 4 cancels the lifted cone
    # contribution fscale·DP(x)·Z = 4·1); raw units are fscale = 4 larger
    @test ws.state.residuals.stat_scaled < 1e-6
    @test ws.state.residuals.stat_raw < 1e-5
end

@testitem "AugLagAlg: chordal-decomposed sd constraint (block evaluation)" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra, SparseArrays

    # min (x₁ - 1)² + (x₂ - 1)² s.t. tridiag(x₁, x₂) ⪰ 0, chordally decomposed.
    P(x) = [x[1] 0.25 0.0 0.0; 0.25 x[2] 0.25 0.0; 0.0 0.25 x[1] 0.25; 0.0 0.0 0.25 x[2]]
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [0.0, 0.0], [5.0, 5.0])
    add_sd_constraint!(m, P)
    vm = NonconvexCore.tovecmodel(m)[1]
    dm = chordal_decompose(vm, sparse(P(vm.init) .!= 0))
    @test length(dm.sd_constraints.fs) == 1
    @test dm.sd_constraints.fs[1] isa NonconvexSemidefinite.BlockSDConstraint

    r = NonconvexCore.optimize(
        dm, AugLagAlg(), [2.0, 2.0]; options=AugLagOptions(rho_init=100.0)
    )
    @test abs(r.minimizer[1] - 1.0) < 5e-2
    @test abs(r.minimizer[2] - 1.0) < 5e-2
    @test minimum(eigvals(Symmetric(P(r.minimizer)))) >= -1e-5
end
