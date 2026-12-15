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
    ext = Base.get_extension(NonconvexAugLagLab, :NonconvexAugLagLabSDPExt)
    @test ext !== nothing
    δ = ext._LOGDET_DELTA
    # the smooth barrier is finite and continuous across the cone boundary
    # (a spectral C² extension below λ = δ; no isposdef jump)
    for λ in (-1.0, 0.0, δ / 2, δ, 10.0)
        @test isfinite(ext._logdet_barrier_value([λ;;]))
    end
    vplus = ext._logdet_barrier_value([1e-12;;])
    vminus = ext._logdet_barrier_value([-1e-12;;])
    @test abs(vplus - vminus) < 1e-4
    # in the barrier region λ ≥ δ it matches -logdet
    @test ext._logdet_barrier_value([3.0;;]) ≈ -log(3.0)
    # the logdet implied dual is finite and PSD even at the boundary
    U = ext._logdet_dual([0.0;;], 10.0)
    @test all(isfinite, U)
    @test minimum(eigvals(Symmetric(U))) >= -1e-12
    # end-to-end: the smooth kernel reaches the constraint boundary (the
    # modified-barrier fixed point carries the documented O(δ) bias, so the
    # tolerance is loose)
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    for penalty in (:logdet, :mixed_logdet)
        r = optimize(m, AugLagAlg(), [0.0]; options=AugLagOptions(penalty=penalty))
        @test abs(r.minimizer[1] - 2.0) < 5e-2
        @test abs(r.minimum - 4.0) < 2e-1
        @test r.status == :feasibility_completed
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
    # the PSD multiplier was warm-continued AND rescaled by the objective
    # scale: the first solve's converged dual is 4 (fscale = 1); the second
    # solve's fscale = 4 rescales the carried dual to 1 (the exact scaled
    # subproblem dual), and the original-unit effective dual fscale·Z = 4 is
    # reported through the residual snapshot
    @test abs(ws.state.fscale - 4.0) < 1e-6
    @test abs(ws.state.Y[1][1] - 1.0) < 1e-4
    @test norm(ws.state.Y[1] - Y1) > 0.5
    # the combined stationarity vanishes (∇f = 4 cancels the lifted cone
    # contribution fscale·DP(x)·Z = 4·1); raw units are fscale = 4 larger
    @test ws.state.residuals.stat_scaled < 1e-6
    @test ws.state.residuals.stat_raw < 1e-5
end

@testitem "AugLagAlg: chordal-decomposed sd constraint (block evaluation)" begin
    using NonconvexAugLagLab, NonconvexSemidefinite, Test, LinearAlgebra, SparseArrays

    if !isdefined(NonconvexSemidefinite, :chordal_decompose)
        # The registered 0.4.x has no chordal machinery (0.5, PR #37).
        @test_skip "chordal decomposition requires NonconvexSemidefinite 0.5"
    else
        # min (x₁ - 1)² + (x₂ - 1)² s.t. tridiag(x₁, x₂) ⪰ 0, chordally decomposed.
        P(x) =
            [x[1] 0.25 0.0 0.0; 0.25 x[2] 0.25 0.0; 0.0 0.25 x[1] 0.25; 0.0 0.0 0.25 x[2]]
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
end

@testitem "AugLagAlg: sd cone residuals, raw violation and infeasibility scope" begin
    using NonconvexAugLagLab, NonconvexCore, NonconvexSemidefinite, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0])
    sel = RelaxConstraintSelection(sd=true, eq=false, ineq=false)
    eq_rel, ineq_rel, sd_rel, _, _ = NAL._subproblem(vm, sel, nothing)
    # the raw (unscaled) violation metric includes the relaxed sd blocks
    @test NAL._raw_violation(vm, eq_rel, ineq_rel, sd_rel, [0.0]) ≈ 2.0
    @test NAL._raw_violation(vm, eq_rel, ineq_rel, sd_rel, [2.0]) ≈ 0.0
    # the compatibility wrapper sees the sd selection too
    @test NAL._raw_violation(vm, sel, [0.0]) ≈ 2.0
    # an infeasible model whose relaxed eq is satisfied at the iterate must
    # not be reported :infeasible_stationary (the violation-measure
    # stationarity test cannot see the sd constraint)
    mi = Model(x -> x[1]^2)
    addvar!(mi, [-5.0], [5.0])
    add_eq_constraint!(mi, x -> x[1] - 0.0)          # x1 = 0
    add_sd_constraint!(mi, x -> [-1.0 - x[1];;])     # needs x1 ≤ -1: infeasible
    ri = optimize(mi, AugLagAlg(), [0.0]; options=AugLagOptions(; max_iter=30))
    @test ri.status != :infeasible_stationary
    # the logdet kernel reports KKT residuals with its own implied dual
    # Z = Π(P⁻¹/ρ): at P = 2, ρ = 0.5, Y = [[1;;]] = P⁻¹/ρ the fixed point
    # residual vanishes; the projected-quadratic dual is Π(Y − ρP) = 0
    mlog = Model(x -> x[1]^2)
    addvar!(mlog, [0.5], [5.0])
    add_sd_constraint!(mlog, x -> [x[1];;])
    vml, _, _ = NonconvexCore.tovecmodel(mlog, [1.0])
    eq_l, ineq_l, sd_l, _, _ = NAL._subproblem(
        vml, RelaxConstraintSelection(sd=true, eq=false, ineq=false), nothing
    )
    ρ = 0.5
    Y = [[1.0;;]]
    fl, pl, cl, gl = NAL._sd_kkt(vml, sd_l, [2.0], Y, ρ; penalty=:logdet)
    @test fl < 1e-10
    @test pl < 1e-10
    @test cl ≈ 2.0
    fq, pq, cq, gq = NAL._sd_kkt(vml, sd_l, [2.0], Y, ρ; penalty=:quadratic)
    @test cq ≈ 0.0
    @test pq ≈ 1.0
    @test fq < 1e-10
end

@testitem "SQSDP: options validation, box constraints, status and chordal blocks" begin
    using NonconvexAugLagLab,
        NonconvexCore,
        NonconvexSemidefinite,
        NonconvexIpopt,
        Test,
        LinearAlgebra,
        SparseArrays
    sub = BarrierAlg(IpoptAlg())
    so = BarrierOptions(sub_options=IpoptOptions(print_level=0))
    @test_throws ArgumentError SQSDPOptions(max_iter=-1)
    @test_throws ArgumentError SQSDPOptions(ρ=0.0)
    @test_throws ArgumentError SQSDPOptions(Δ0=0.0)
    @test_throws ArgumentError SQSDPOptions(Δ0=2.0, Δmax=1.0)
    @test_throws ArgumentError SQSDPOptions(η=1.5)
    @test_throws ArgumentError SQSDPOptions(ctol=0.0)
    @test_throws ArgumentError SQSDPOptions(memory=0)
    @test_throws ArgumentError SQSDPOptions(kkt_tol=0.0)
    # the result carries a status; the stationarity least-squares dual
    # recovery certifies the KKT point by default (stop_kkt = true)
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    opts = SQSDPOptions(; max_iter=30, sub_solver=sub, sub_options=so)
    vm3, x03, _ = NonconvexCore.tovecmodel(m, [3.0])
    ws3 = Workspace(vm3, SQSDPAlg(), x03; options=opts)
    r = NonconvexCore.optimize!(ws3)
    @test abs(r.minimizer[1] - 2.0) < 1e-3
    @test r.status == :kkt_converged
    # the recovered PSD multiplier matches the KKT multiplier ∇f = DP·Y = 4
    @test ws3.state.Y[1][1] ≈ 4.0 atol = 1e-4
    @test ws3.state.residuals.stat_scaled < 1e-5
    # feasibility-only mode reports completion at the feasible iterate
    r_feas = optimize(
        m,
        SQSDPAlg(),
        [3.0];
        options=SQSDPOptions(; max_iter=30, sub_solver=sub, sub_options=so, stop_kkt=false),
    )
    @test r_feas.status == :feasibility_completed
    @test SQSDPResult([0.0], 0.0, nothing, nothing).status == :unknown
    # original box constraints are respected and enforced in the violation
    mb = Model(x -> x[1]^2)
    addvar!(mb, [0.5], [1.0])
    add_sd_constraint!(mb, x -> [x[1];;])
    vmb = NonconvexCore.tovecmodel(mb)[1]
    @test NonconvexAugLagLab._sqsdp_violation(vmb, [-1.0]) ≈ 1.5
    @test NonconvexAugLagLab._sqsdp_violation(vmb, [0.5]) ≈ 0.0
    rb = optimize(mb, SQSDPAlg(), [0.75]; options=opts)
    @test 0.5 - 1e-6 <= rb.minimizer[1] <= 1.0 + 1e-6
    @test abs(rb.minimizer[1] - 0.5) < 1e-3
    # chordal-decomposed (block) semidefinite constraint is supported
    P(x) = [x[1] 0.25 0.0 0.0; 0.25 x[2] 0.25 0.0; 0.0 0.25 x[1] 0.25; 0.0 0.0 0.25 x[2]]
    mc = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(mc, [0.0, 0.0], [5.0, 5.0])
    add_sd_constraint!(mc, P)
    vm = NonconvexCore.tovecmodel(mc)[1]
    dm = chordal_decompose(vm, sparse(P(vm.init) .!= 0))
    rc = optimize(dm, SQSDPAlg(), [2.0, 2.0]; options=opts)
    @test rc.minimizer ≈ [1.0, 1.0] atol = 1e-2
    @test minimum(eigvals(Symmetric(P(rc.minimizer)))) >= -1e-5
end

@testitem "SQSDP: scalar constraints, dual recovery and feasibility-only mode" begin
    using NonconvexAugLagLab, NonconvexCore, NonconvexIpopt, Test, LinearAlgebra
    # min (x1-1)^2 + (x2-3)^2 s.t. x1 + x2 = 1: optimum (-0.5, 1.5),
    # multiplier y = 3
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 3)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.2], [0.0])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.5, 0.5])
    ws = Workspace(
        vm,
        SQSDPAlg(),
        x0;
        options=SQSDPOptions(;
            max_iter=30, sub_solver=IpoptAlg(), sub_options=IpoptOptions(print_level=0)
        ),
    )
    r = NonconvexCore.optimize!(ws)
    @test r.status == :kkt_converged
    @test norm(r.minimizer - [-0.5, 1.5]) < 1e-4
    @test ws.state.y[1][1] ≈ 3.0 atol = 1e-4
    @test ws.state.λ[1][1] ≈ 0.0 atol = 1e-4
    # the feasibility-only mode stops at the feasible iterate with the
    # completion status
    r_f = optimize(
        m,
        SQSDPAlg(),
        [0.5, 0.5];
        options=SQSDPOptions(;
            max_iter=30,
            stop_kkt=false,
            sub_solver=IpoptAlg(),
            sub_options=IpoptOptions(print_level=0),
        ),
    )
    @test r_f.status == :feasibility_completed
end

@testitem "SQSDP: JuMP-converted scalar constraint blocks" begin
    using NonconvexAugLagLab, NonconvexCore, NonconvexIpopt, Test, LinearAlgebra, JuMP
    jm = JuMP.Model()
    JuMP.@variable(jm, -5 <= x[1:2] <= 5, start=0.0)
    JuMP.@objective(jm, Min, (x[1] - 1)^2 + (x[2] - 3)^2)
    JuMP.@constraint(jm, x[1] + x[2] == 1)
    JuMP.@constraint(jm, x[1] >= -0.2)
    dm = DictModel(jm)
    x0 = NonconvexCore.getinit(dm)
    opts = SQSDPOptions(;
        max_iter=40, sub_solver=IpoptAlg(), sub_options=IpoptOptions(print_level=0)
    )
    r = optimize(dm, SQSDPAlg(), x0; options=opts)
    @test r.status == :kkt_converged
    @test norm(r.minimizer[:x] - [-0.2, 1.2]) < 1e-3
end

@testitem "SQSDP: result convergence snapshot" begin
    using NonconvexAugLagLab,
        NonconvexCore, NonconvexIpopt, NonconvexSemidefinite, Test, LinearAlgebra
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_sd_constraint!(m, x -> [x[1] - 2.0;;])
    opts = SQSDPOptions(;
        max_iter=30,
        sub_solver=BarrierAlg(IpoptAlg()),
        sub_options=BarrierOptions(sub_options=IpoptOptions(print_level=0)),
    )
    r = optimize(m, SQSDPAlg(), [3.0]; options=opts)
    @test r.status == :kkt_converged
    @test r.convstate !== nothing
    @test r.convstate.kkt_converged
    @test r.convstate.converged
    @test r.convstate.infeas_converged
end
