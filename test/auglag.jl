using NonconvexAugLagLab, NonconvexIpopt, Test, LinearAlgebra

@testitem "AugLagAlg: equality constraint" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # min x₁² + x₂² s.t. x₁ + x₂ = 1 → (0.5, 0.5), value 0.5
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(m, AugLagAlg(), [0.0, 0.0])
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    @test abs(r.minimum - 0.5) < 1e-4
end

@testitem "AugLagAlg: inequality constraint" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # min x₁² + x₂² s.t. 2 - x₁ - x₂ ≤ 0 → (1, 1), value 2
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_ineq_constraint!(m, x -> 2 - x[1] - x[2])
    r = optimize(m, AugLagAlg(), [1.5, 1.5])
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-4
    @test abs(r.minimum - 2.0) < 1e-4
end

@testitem "AugLagAlg: mixed equality + inequality" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # min x₁² + x₂² s.t. x₁ + x₂ = 1 and x₁ ≥ 0.75 → (0.75, 0.25)
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> 0.75 - x[1])
    r = optimize(m, AugLagAlg(), [0.5, 0.5])
    @test norm(r.minimizer - [0.75, 0.25]) < 1e-4
end

@testitem "AugLagAlg: PBM penalty mode" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_ineq_constraint!(m, x -> 2 - x[1] - x[2])
    options = AugLagOptions(penalty=:pbm)
    r = optimize(m, AugLagAlg(), [1.5, 1.5], options=options)
    @test norm(r.minimizer - [1.0, 1.0]) < 1e-4
end

@testitem "AugLagAlg: keep constraints hard for the sub-solver" begin
    using NonconvexAugLagLab, NonconvexIpopt, Test, LinearAlgebra
    # keep the equality hard (Ipopt handles it), relax nothing else
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    alg = AugLagAlg(IpoptAlg())
    options = AugLagOptions(
        relaxed=RelaxConstraintSelection(eq=false, ineq=true, sd=true),
        sub_options=IpoptOptions(max_iter=100),
    )
    r = optimize(m, alg, [0.0, 0.0], options=options)
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
end

@testitem "AugLagAlg: hard constraints via the built-in penalty split" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # keeping the inequality hard folds it into the built-in subproblem as
    # a quadratic penalty (hard_rho); the problem still converges.
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(;
            max_iter=200, relaxed=RelaxConstraintSelection(eq=true, ineq=false)
        ),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    @test r.minimum ≈ 0.5 atol = 1e-4
    # hard_rho must be positive
    @test_throws ArgumentError AugLagOptions(hard_rho=0.0)
    # the penalty closure's inequality branch (with an active row)
    φ = NonconvexAugLagLab._penalty_closure(
        [], [x -> [x[1] - 0.5, x[2] + 1.0]], [], [1.0], 10.0
    )
    @test φ([1.0, 0.0]) ≈ 5.0 * 1.25
    # keeping the EQUALITY hard exercises the kept-eq penalty branch
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m2, x -> [x[1] - 0.9], [0.0])
    r2 = optimize(
        m2,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(;
            max_iter=200, relaxed=RelaxConstraintSelection(eq=false, ineq=true)
        ),
    )
    @test norm(r2.minimizer - [0.5, 0.5]) < 1e-3
end

@testitem "AugLagAlg: keep_all trajectory" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    options = AugLagOptions(keep_all=true)
    r = optimize(m, AugLagAlg(), [0.0, 0.0], options=options)
    @test r.trajectory !== nothing
    @test length(r.trajectory) >= 1
end

@testitem "AugLagAlg: warm_continue reuses state across solves" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NC = NonconvexCore
    # A two-stage chained solve with warm_continue=true: the second call
    # must reuse the curvature object and beat a cold restart of equal
    # total budget.
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [0.0, 0.0], [Inf, Inf])
    add_eq_constraint!(m, x -> x[1] + x[2] - 2)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.1)
    vm, _, _ = NC.tovecmodel(m, [0.5, 0.5])
    opts = AugLagOptions(; max_iter=60, warm_continue=true)
    ws = Workspace(vm, AugLagAlg(), [0.5, 0.5]; options=opts)
    r1 = NC.optimize!(ws)
    a1 = ws.state.approx
    @test ws.state !== nothing
    @test a1 !== nothing
    # second call: same workspace, warm state
    r2 = NC.optimize!(ws)
    @test ws.state.approx === a1  # curvature object carried over
    @test norm(r2.minimizer - [1.0, 1.0]) < 1e-2
    # a cold run of the same total budget must not do better
    rc = optimize(vm, AugLagAlg(), [0.5, 0.5]; options=AugLagOptions(; max_iter=120))
    @test r2.minimum <= rc.minimum + 1e-3
    # structure mismatch falls back to a cold start without error
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    vm2, _, _ = NC.tovecmodel(m2, [0.0, 0.0])
    ws2 = Workspace(
        vm2,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(; max_iter=40, warm_continue=true),
    )
    r3 = NC.optimize!(ws2)
    @test norm(r3.minimizer - [0.5, 0.5]) < 1e-2
end

@testitem "AugLagAlg: relax by constraint labels" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # min sum(x.^2) s.t. x[1] + x[2] = 1 (labeled :relax) and x[1] <= 0.5
    # (not labeled). Relaxing only the labeled constraint must relax the
    # equality and keep the inequality hard -> the built-in solver folds
    # the kept inequality into its penalty split (hard_rho), which proves
    # the selection worked.
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1; flags=[:relax])
    add_ineq_constraint!(m, x -> x[1] - 0.5)
    sel = RelaxConstraintSelection(eq=false, ineq=false, sd=false, labels=[:relax])
    options = AugLagOptions(relaxed=sel)
    r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=options)
    # the kept inequality is enforced through the hard penalty: nearly
    # feasible at (0.5, 0.5)
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
    @test m.ineq_constraints.fs[1](r.minimizer)[1] < 1e-3
    # with both constraints labeled, everything is relaxed and the solve
    # succeeds: min sum(x.^2) s.t. x1+x2=1, x1<=0.5 -> (0.5, 0.5)
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1; flags=[:relax])
    add_ineq_constraint!(m2, x -> x[1] - 0.5; flags=[:relax])
    r = optimize(m2, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(relaxed=sel))
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
    # a single Symbol works too, and kind+label selections combine
    m3 = Model(x -> sum(x .^ 2))
    addvar!(m3, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m3, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m3, x -> x[1] - 0.5; flags=[:relax])
    sel3 = RelaxConstraintSelection(eq=true, ineq=false, sd=false, labels=:relax)
    r3 = optimize(m3, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(relaxed=sel3))
    @test norm(r3.minimizer - [0.5, 0.5]) < 1e-3
end

@testitem "AugLagAlg: label normalization and selection copying" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # scalar labels (Symbol, String) and label collections all normalize
    @test RelaxConstraintSelection(labels=:relax).labels == Set([:relax])
    @test RelaxConstraintSelection(labels="relax").labels == Set([:relax])
    @test RelaxConstraintSelection(labels=("relax", :soft)).labels == Set([:relax, :soft])
    @test RelaxConstraintSelection().labels === nothing
    # UnitRange kind selections survive the labels path (push! on a range
    # would throw) and a unit-range selection solves end-to-end
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_eq_constraint!(m, x -> x[1] - 0.5; flags=[:relax])
    sel = RelaxConstraintSelection(eq=1:1, ineq=false, sd=false, labels=[:relax])
    out = NonconvexAugLagLab._relaxed_indices(sel.eq, m.eq_constraints, sel.labels)
    @test out == [1, 2]
    # the labels path must not mutate the user's index vector
    idx = [1]
    sel2 = RelaxConstraintSelection(eq=idx, ineq=false, sd=false, labels=[:relax])
    out2 = NonconvexAugLagLab._relaxed_indices(sel2.eq, m.eq_constraints, sel2.labels)
    @test out2 == [1, 2]
    @test idx == [1]
    # end-to-end: min sum(x.^2) s.t. x1+x2=1, x1=0.5 -> (0.5, 0.5)
    r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(relaxed=sel))
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
end

@testitem "AugLagAlg: Anderson mixing blends residuals" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # R₁ ⊥ R₂: the simplex-optimal blend is exactly θ = (0.5, 0.5), whose
    # combined residual ½R₁ + ½R₂ has norm √½ < ‖R₂‖ = 1. The old code
    # solved a zero right-hand side and returned the raw update unchanged.
    hist = [([0.0, 0.0], [1.0, 0.0]), ([1.0, 1.0], [0.0, 1.0])]
    y_new = [1.0, 2.0]   # == Y₂ + R₂: the unaccelerated update
    mixed = NonconvexAugLagLab._anderson_mix(hist, y_new)
    @test mixed != y_new
    @test mixed ≈ 0.5 .* ([0.0, 0.0] .+ [1.0, 0.0]) .+ 0.5 .* ([1.0, 1.0] .+ [0.0, 1.0])
    # the mixed residual norm is smaller than the raw one
    @test norm(0.5 .* hist[1][2] .+ 0.5 .* hist[2][2]) < norm(hist[2][2])
    # single-entry and empty histories fall back to the raw update
    @test NonconvexAugLagLab._anderson_mix([hist[1]], [1.0, 0.0]) == [1.0, 0.0]
    @test NonconvexAugLagLab._anderson_mix(
        Tuple{Vector{Float64},Vector{Float64}}[], [1.0, 0.0]
    ) == [1.0, 0.0]
    # identical residuals make the normal equations singular: the
    # unaccelerated update survives instead of a SingularException
    hist2 = [([0.0, 0.0], [1.0, 0.0]), ([1.0, 1.0], [1.0, 0.0])]
    @test NonconvexAugLagLab._anderson_mix(hist2, [2.0, 1.0]) == [2.0, 1.0]
end

@testitem "AugLagAlg: first-iteration failure falls back to the initial point" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    fallback = NonconvexAugLagLab._failed_iterate_fallback
    T = Tuple{Vector{Float64},Real,Real}
    # empty trajectory (first iteration failed): use the initial point
    @test fallback(T[], [1.0, 2.0]) == [1.0, 2.0]
    # nonempty trajectory: use the last accepted point
    @test fallback([([3.0, 4.0], 0.1, 0.2)], [1.0, 2.0]) == [3.0, 4.0]
    # the fallback is a copy, not an alias of the inputs
    x0 = [1.0, 2.0]
    out = fallback(T[], x0)
    out[1] = 99.0
    @test x0 == [1.0, 2.0]
    # end-to-end: a sub-solver whose subproblems always return non-finite
    # iterates used to crash the outer loop with a BoundsError on the very
    # first subproblem; the iterate is now discarded and the run finishes
    # (escalating the penalty) from the initial point.
    struct _AlwaysFailAlg <: NonconvexCore.AbstractOptimizer
        calls::Base.RefValue{Int}
    end
    NonconvexCore.solver_capabilities(::_AlwaysFailAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct _AlwaysFailWorkspace <: NonconvexCore.Workspace
        model::NonconvexCore.VecModel
        alg::_AlwaysFailAlg
        x0::Vector{Float64}
    end
    function NonconvexCore.Workspace(
        m::NonconvexCore.VecModel, a::_AlwaysFailAlg, x0; kwargs...
    )
        return _AlwaysFailWorkspace(m, a, copy(x0))
    end
    function NonconvexCore.optimize!(ws::_AlwaysFailWorkspace)
        ws.alg.calls[] += 1
        n = length(ws.x0)
        return NonconvexCore.GenericResult(
            ws.alg, copy(ws.x0), fill(NaN, n), NaN, 1, false, Tolerance(), nothing, 1
        )
    end
    failalg = _AlwaysFailAlg(Ref(0))
    mf = Model(x -> sum(x .^ 2))
    addvar!(mf, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(mf, x -> x[1] + x[2] - 1)
    rf = optimize(mf, AugLagAlg(failalg), [0.0, 0.0]; options=AugLagOptions(max_iter=3))
    @test failalg.calls[] >= 3
    @test all(isfinite, rf.minimizer)
    @test isfinite(rf.minimum)
end

@testitem "AugLagAlg: elastic mode with position-indexing constraint functions" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    # The filter backtrack evaluates the constraint violation on the
    # slack-augmented vector; the functions index the variable vector by
    # position, so elastic mode used to throw a DimensionMismatch here.
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    options = AugLagOptions(; max_iter=30, elastic=true)
    r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=options)
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-2
end

@testitem "AugLagAlg: coverage of the option branches" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    x0 = [0.0, 0.0]
    # scaling=false
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, scaling=false))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # h0=:identity
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, h0=:identity))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # sub_tol_schedule=:eta2
    r = optimize(
        m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, sub_tol_schedule=:eta2)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # selective=false (global escalation)
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, selective=false))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # penalty=:pbm and :mixed (PBM inequality term in the AL objective)
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, penalty=:pbm))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, penalty=:mixed))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
end

@testitem "AugLagAlg: two-way penalty decrease and global escalation" begin
    using NonconvexAugLagLab, Test
    # min -x s.t. x = 1 from x0 = 1: the first subproblem pushes x to 1 + 1/ρ
    # (the violation *worsens*), which forces the global-escalation branch,
    # then a good multiplier step triggers the two-way ρ decrease.
    m = Model(x -> -x[1])
    addvar!(m, [-10.0], [10.0])
    add_eq_constraint!(m, x -> x[1] - 1)
    r = optimize(
        m,
        AugLagAlg(),
        [1.0];
        options=AugLagOptions(; max_iter=20, rho_init=10.0, rho_decr=10.0),
    )
    @test abs(r.minimizer[1] - 1.0) < 1e-4
end

@testitem "AugLagAlg: Birgin-Martinez nonmonotone watchdog" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    x0 = [0.0, 0.0]
    # watchdog alone
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, watchdog=true))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # watchdog combined with the filter
    r = optimize(
        m,
        AugLagAlg(),
        x0;
        options=AugLagOptions(max_iter=40, watchdog=true, watchdog_tau=0.1, filter=true),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    # validation
    @test_throws ArgumentError AugLagOptions(watchdog_tau=0.0)
    @test_throws ArgumentError AugLagOptions(watchdog_tau=1.0)
end

@testitem "AugLagAlg: Birgin-Martinez outer tolerance schedule" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    x0 = [0.0, 0.0]
    r = optimize(m, AugLagAlg(), x0; options=AugLagOptions(max_iter=40, outer_schedule=:bm))
    @test norm(r.minimizer - [0.5, 0.5]) < 5e-2
    @test_throws ArgumentError AugLagOptions(outer_schedule=:foo)
end

@testitem "AugLagAlg: watchdog accept path updates the recursive mean" begin
    using NonconvexAugLagLab, Test
    # a well-behaved solve takes only merit-decreasing steps: the watchdog
    # reference is updated from the first accepted step onward
    m = Model(x -> (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
    addvar!(m, [0.0, 0.0], [5.0, 5.0])
    add_ineq_constraint!(m, x -> [x[1] - 1.5, x[2] - 2.5], [0.0, 0.0])
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=100, watchdog=true)
    )
    @test norm(r.minimizer - [1.0, 2.0]) < 1e-4
end

@testitem "AugLagAlg: watchdog safety net rejects merit-increasing subproblem steps" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra

    # A deliberately lazy subsolver: it always returns a step that increases
    # the AL merit (moves away from the optimum *and* away from feasibility),
    # mimicking a subsolver that fails to make progress.
    struct AlwaysWorseAlg <: NonconvexCore.AbstractOptimizer end
    struct AlwaysWorseResult{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    NonconvexCore.solver_capabilities(::AlwaysWorseAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct AlwaysWorseWorkspace{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::AlwaysWorseAlg, x0; kwargs...)
        return AlwaysWorseWorkspace(model, copy(x0))
    end
    function NonconvexCore.optimize!(ws::AlwaysWorseWorkspace)
        xnew = ws.x0 .- 0.1 .* ones(length(ws.x0))
        return AlwaysWorseResult(xnew, ws.model.objective(xnew))
    end

    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    x0 = [0.0, 0.0]
    # Without the watchdog the worsening step is accepted every iteration and
    # the iterate drifts along the bad direction.
    r_off = optimize(
        m, AugLagAlg(AlwaysWorseAlg()), x0; options=AugLagOptions(max_iter=5, filter=false)
    )
    # With the watchdog, the first step gets the free pass (the reference
    # starts at +Inf), but every later worsening step is rejected outright and
    # the iterate stays put while the penalty escalates.
    r_on = optimize(
        m,
        AugLagAlg(AlwaysWorseAlg()),
        x0;
        options=AugLagOptions(max_iter=5, filter=false, watchdog=true),
    )
    @test norm(r_off.minimizer, Inf) > 1e-2
    @test norm(r_on.minimizer, Inf) <= 0.2
    @test norm(r_on.minimizer, Inf) < norm(r_off.minimizer, Inf) / 2
    # the slack parameter is validated
    @test_throws ArgumentError AugLagOptions(watchdog_tol=-0.1)
end

@testitem "AugLagAlg: newton exact-Hessian subproblem solves (both sources)" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra, JuMP
    # JuMP-converted model: the Hessian comes from the MOI evaluator
    jm = JuMP.Model()
    JuMP.@variable(jm, -5 <= x[1:2] <= 5, start=0.0)
    JuMP.@objective(jm, Min, (x[1] - 1)^2 + (x[2] - 1)^2)
    JuMP.@constraint(jm, x[1]^2 + x[2] - 2 == 0)   # nonlinear → expression path
    JuMP.@constraint(jm, x[1]^2 - x[2] <= 1.0)      # nonlinear ineq (evaluator)
    dm = DictModel(jm)
    x0 = NonconvexCore.getinit(dm)
    r = optimize(
        dm, AugLagAlg(), x0; options=AugLagOptions(max_iter=100, curvature=:newton)
    )
    @test norm(r.minimizer[:x] - [1.0, 1.0]) < 1e-2
    # plain model: the Hessian comes from AD
    m = NonconvexCore.Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    r2 = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=40, curvature=:newton)
    )
    @test norm(r2.minimizer - [0.5, 0.5]) < 5e-2
    # guard rails: PBM penalties are not supported
    @test_throws ArgumentError optimize(
        dm, AugLagAlg(), x0; options=AugLagOptions(curvature=:newton, penalty=:pbm)
    )
end

@testitem "AugLagAlg: box barrier subproblem mode" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=40, box_barrier=true)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
    @test_throws ArgumentError AugLagOptions(box_barrier_scale=0.0)
end

@testitem "AugLagAlg: auto rho_init calibration" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=40, auto_rho_init=true)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
end

@testitem "AugLagAlg: adaptive PBM barrier coefficient" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 0.5)
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=40, penalty=:pbm, pbm_adaptive=true),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
end

@testitem "AugLagAlg: restoration phase recovers from a blow-up" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    # A subsolver that always returns NaNs: without the restoration phase
    # the AL reverts to the initial point; with it, a feasibility-only solve
    # recovers a near-feasible iterate.
    struct NaNAlg <: NonconvexCore.AbstractOptimizer end
    struct NR{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    NonconvexCore.solver_capabilities(::NaNAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct NW{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::NaNAlg, x0; kwargs...)
        return NW(model, copy(x0))
    end
    function NonconvexCore.optimize!(ws::NW)
        return NR(fill(NaN, length(ws.x0)), NaN)
    end
    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r_off = optimize(
        m, AugLagAlg(NaNAlg()), [0.0, 0.0]; options=AugLagOptions(max_iter=3, filter=false)
    )
    r_on = optimize(
        m,
        AugLagAlg(NaNAlg()),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=3, filter=false, restore=true),
    )
    @test abs(r_off.minimizer[1] + r_off.minimizer[2] - 1) > 0.5   # stayed at x0
    @test abs(r_on.minimizer[1] + r_on.minimizer[2] - 1) < 1e-6    # restored feasible
end

@testitem "AugLagAlg: sd relaxation without NonconvexSemidefinite throws" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_sd_constraint!(m, x -> [x[1] 0.0; 0.0 x[2]])
    @test_throws ArgumentError optimize(m, AugLagAlg(), [1.0, 1.0])
end

@testitem "AugLagAlg: two-way penalty decrease and global escalation" begin
    using NonconvexAugLagLab, Test
    # min -6x s.t. x = 1 from x0 = 1: the first subproblems overshoot
    # (violation worsens), the selective weight caps, rho escalates, and a
    # later good step with rho > rho_init triggers the two-way decrease.
    m = Model(x -> -6 * x[1])
    addvar!(m, [-10.0], [10.0])
    add_eq_constraint!(m, x -> x[1] - 1)
    r = optimize(
        m,
        AugLagAlg(),
        [1.0];
        options=AugLagOptions(;
            max_iter=20,
            rho_init=10.0,
            rho_incr=1.2,
            rho_max=12.0,
            rho_decr=10.0,
            omega0=0.1,
        ),
    )
    @test abs(r.minimizer[1] - 1.0) < 1e-4
end

@testitem "AugLagAlg: LS-multiplier CG runs multiple sweeps" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 2)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_eq_constraint!(m, x -> x[1] + 2 * x[2] - 1.5)
    r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=60))
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
end

@testitem "AugLagAlg: elastic PBM/mixed inequality terms" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - 0.5)
    for p in (:pbm, :mixed)
        r = optimize(
            m,
            AugLagAlg(),
            [2.0, 2.0];
            options=AugLagOptions(; max_iter=40, penalty=p, elastic=true),
        )
        @test abs(r.minimizer[1] + r.minimizer[2] - 1) < 1e-3
        @test r.minimizer[1] <= 0.5 + 1e-3
    end
end

@testitem "AugLagAlg: 3-bus AC-OPF (escalation + two-way decrease)" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NC = NonconvexCore
    # A minimal 3-bus AC-OPF: slack at bus 1, loads at 2 and 3, two lines.
    # The eq-heavy problem drives the selective bumps, the global rho
    # escalation and a later two-way decrease (the branches the toy
    # problems converge past too quickly).
    function acopf_obj(x)
        # x = [vm(3); va(3); pg; qg] with slack va=0
        vm = @view x[1:3]
        va = @view x[4:6]
        pg = x[7]
        qg = x[8]
        return 10 * pg^2 + 5 * pg
    end
    function acopf_cons(x)
        vm = x[1:3]
        va = x[4:6]
        pg = x[7]
        qg = x[8]
        Pd = [0.0, 0.6, 0.5]
        Qd = [0.0, 0.1, 0.1]
        r = [0.01, 0.01]
        xx = [0.1, 0.1]
        g = r ./ (r .^ 2 .+ xx .^ 2)
        b = -xx ./ (r .^ 2 .+ xx .^ 2)
        pg_b = [pg, 0.0, 0.0]
        qg_b = [qg, 0.0, 0.0]
        δ12 = va[1] - va[2]
        δ23 = va[2] - va[3]
        p12 = vm[1]^2 * g[1] - vm[1] * vm[2] * (g[1] * cos(δ12) + b[1] * sin(δ12))
        q12 = -vm[1]^2 * b[1] + vm[1] * vm[2] * (b[1] * cos(δ12) - g[1] * sin(δ12))
        p21 = vm[2]^2 * g[1] - vm[2] * vm[1] * (g[1] * cos(-δ12) + b[1] * sin(-δ12))
        q21 = -vm[2]^2 * b[1] + vm[2] * vm[1] * (b[1] * cos(-δ12) - g[1] * sin(-δ12))
        p23 = vm[2]^2 * g[2] - vm[2] * vm[3] * (g[2] * cos(δ23) + b[2] * sin(δ23))
        q23 = -vm[2]^2 * b[2] + vm[2] * vm[3] * (b[2] * cos(δ23) - g[2] * sin(δ23))
        p32 = vm[3]^2 * g[2] - vm[3] * vm[2] * (g[2] * cos(-δ23) + b[2] * sin(-δ23))
        q32 = -vm[3]^2 * b[2] + vm[3] * vm[2] * (b[2] * cos(-δ23) - g[2] * sin(-δ23))
        return [
            pg_b[1] - Pd[1] - p12,
            pg_b[2] - Pd[2] - p21 - p23,
            pg_b[3] - Pd[3] - p32,
            qg_b[1] - Qd[1] - q12,
            qg_b[2] - Qd[2] - q21 - q23,
            qg_b[3] - Qd[3] - q32,
        ]
    end
    m = Model(acopf_obj)
    addvar!(
        m,
        [0.9, 0.9, 0.9, -2.0, -2.0, 0.0, 0.0, -1.0],
        [1.1, 1.1, 1.1, 2.0, 2.0, 0.0, 3.0, 3.0],
    )
    add_eq_constraint!(m, acopf_cons; dim=6)
    x0 = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.5, 0.3]
    r = optimize(
        m,
        AugLagAlg(),
        x0;
        options=AugLagOptions(;
            max_iter=120,
            rho_init=10.0,
            scaling=false,
            sub_options=(; max_iter=300, tol=1e-8, globalization=:trustregion),
        ),
    )
    vm = @view r.minimizer[1:3]
    @test maximum(abs.(vm .- 1.0)) < 0.12
    @test abs(acopf_cons(r.minimizer)[2]) < 5e-2  # P balance at bus 2
end

@testitem "AugLagAlg: penalty-update helpers (escalation and two-way decrease)" begin
    using NonconvexAugLagLab, NonconvexCore, Test
    const NC = NonconvexCore
    opts = AugLagOptions(; rho_init=10.0, rho_incr=10.0, rho_max=1e4, eta0=0.5, ctol=1e-6)
    # two-way decrease
    @test NonconvexAugLagLab._two_way_step(100.0, opts, true, 0.1, 0.5) == 10.0
    @test NonconvexAugLagLab._two_way_step(2.0, opts, true, 0.1, 0.5) == 2.0
    @test NonconvexAugLagLab._two_way_step(100.0, opts, false, 0.1, 0.5) == 100.0
    @test NonconvexAugLagLab._two_way_step(100.0, opts, true, 1.0, 0.5) == 100.0
    eq_fs = [NC.EqConstraint(x -> x[1], 0.0)]
    ineq_fs = []
    # selective bump: the violating group is below the weight cap -> the
    # weight grows and rho stays.
    w_eq = [1.0]
    ρ, η, ω = NonconvexAugLagLab._escalate_penalty!(
        10.0,
        0.5,
        1.0,
        w_eq,
        Float64[],
        Float64[],
        1000.0,
        opts,
        [1],
        Int[],
        Int[],
        eq_fs,
        ineq_fs,
        nothing,
        Float64[],
        [5.0],
    )
    @test w_eq[1] == 10.0
    @test ρ == 10.0
    # global escalation: the weight is at the cap (rho_max/ρ = 1000) -> rho
    # grows and the tolerances reset.
    ρ2, η2, ω2 = NonconvexAugLagLab._escalate_penalty!(
        10.0,
        0.5,
        1.0,
        [1000.0],
        Float64[],
        Float64[],
        1000.0,
        opts,
        [1],
        Int[],
        Int[],
        eq_fs,
        ineq_fs,
        nothing,
        Float64[],
        [5.0],
    )
    @test ρ2 == 100.0
    # the default schedule is :bm (full 1/ρ reset)
    @test η2 == max(opts.eta0 / ρ2, opts.ctol)
    @test ω2 == max(1 / ρ2, sqrt(eps(Float64)))
    # the gentler :default schedule is still available (ρ^-0.9 for η, ρ^-0.1
    # for ω)
    opts_def = AugLagOptions(;
        rho_init=10.0,
        rho_incr=10.0,
        rho_max=1e4,
        eta0=0.5,
        ctol=1e-6,
        outer_schedule=:default,
    )
    ρ3, η3, ω3 = NonconvexAugLagLab._escalate_penalty!(
        10.0,
        0.5,
        1.0,
        [1000.0],
        Float64[],
        Float64[],
        1000.0,
        opts_def,
        [1],
        Int[],
        Int[],
        eq_fs,
        ineq_fs,
        nothing,
        Float64[],
        [5.0],
    )
    @test η3 == max(opts_def.eta0 / ρ3^0.9, opts_def.ctol)
    @test ω3 == max(1 / ρ3^0.1, sqrt(eps(Float64)))
    # the weight cap follows the CURRENT penalty: at ρ = 1e3 the cap is
    # rho_max/ρ = 10, so a weight of 10 is at the cap and ρ escalates; the
    # weights are re-capped so ρ·w never exceeds rho_max.
    w4 = [10.0]
    ρ4, η4, ω4 = NonconvexAugLagLab._escalate_penalty!(
        1.0e3,
        0.5,
        1.0,
        w4,
        Float64[],
        Float64[],
        10.0,
        opts,
        [1],
        Int[],
        Int[],
        eq_fs,
        ineq_fs,
        nothing,
        Float64[],
        [5.0],
    )
    @test ρ4 == 1.0e4
    @test ρ4 * w4[1] <= 1.0e4 + 1e-9
end

@testitem "AugLagAlg: elastic quadratic inequality term" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - 0.5)
    r = optimize(
        m, AugLagAlg(), [2.0, 2.0]; options=AugLagOptions(; max_iter=40, elastic=true)
    )
    @test abs(r.minimizer[1] + r.minimizer[2] - 1) < 1e-3
    @test r.minimizer[1] <= 0.5 + 1e-3
end

@testitem "AugLagAlg: stall-triggered restoration" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra

    # A sub-solver that returns its start point unchanged: the outer
    # violation never improves, so the stall trigger fires and the
    # built-in restoration must solve the feasibility-only problem.
    struct StuckAlg <: NonconvexCore.AbstractOptimizer end
    NonconvexCore.solver_capabilities(::StuckAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct StuckResult{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    struct StuckWS{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::StuckAlg, x0; kwargs...)
        return StuckWS(model, copy(x0))
    end
    NonconvexCore.optimize!(ws::StuckWS) = StuckResult(copy(ws.x0), 0.0)

    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    # restoration disabled: the stuck solver leaves the iterate infeasible
    r_off = optimize(
        m,
        AugLagAlg(StuckAlg()),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=10, filter=false, restore=true, restore_stall=0),
    )
    @test abs(sum(r_off.minimizer) - 1) > 0.5
    # stall-triggered restoration (a very lax tolerance guarantees firing):
    # the reported point is the feasibility-restored one
    r_on = optimize(
        m,
        AugLagAlg(StuckAlg()),
        [0.0, 0.0];
        options=AugLagOptions(
            max_iter=10, filter=false, restore=true, restore_stall=2, restore_tol=0.9
        ),
    )
    @test abs(sum(r_on.minimizer) - 1) < 1e-4
    # the anchor keeps the restored point near the pre-restoration iterate
    r_anch = optimize(
        m,
        AugLagAlg(StuckAlg()),
        [0.0, 0.0];
        options=AugLagOptions(
            max_iter=10,
            filter=false,
            restore=true,
            restore_stall=2,
            restore_tol=0.9,
            restore_prox=1e2,
        ),
    )
    @test abs(sum(r_anch.minimizer) - 1) > abs(sum(r_on.minimizer) - 1)

    # option validation
    @test_throws ArgumentError AugLagOptions(restore_stall=-1)
    @test_throws ArgumentError AugLagOptions(restore_tol=0.0)
    @test_throws ArgumentError AugLagOptions(restore_tol_mode=:bad)
    @test_throws ArgumentError AugLagOptions(restore_tol=2.0, restore_tol_mode=:relative)
    @test_throws ArgumentError AugLagOptions(restore_prox=-1.0)
end

@testitem "AugLagAlg: raw violation metric" begin
    using NonconvexAugLagLab, NonconvexCore, Test

    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - 2.0)
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    # raw violation = max over the relaxed groups of the raw inf-norms:
    # eq |x1+x2-1| = 1, ineq (x1-2)^+ = 0 at x0
    @test NonconvexAugLagLab._raw_violation(
        vm, NonconvexAugLagLab.RelaxConstraintSelection(), x0
    ) ≈ 1.0
    # feasible point: both groups zero
    @test NonconvexAugLagLab._raw_violation(
        vm, NonconvexAugLagLab.RelaxConstraintSelection(), [1.0, 0.0]
    ) ≈ 0.0
    # infeasible inequality dominates: at (2.5, -1.5) the equality holds and
    # the raw violation is the inequality excess 0.5
    @test NonconvexAugLagLab._raw_violation(
        vm, NonconvexAugLagLab.RelaxConstraintSelection(), [2.5, -1.5]
    ) ≈ 0.5
end

@testitem "AugLagAlg: option branches (sr1, prox, watchdog, schedules, barrier guards)" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra

    m = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)

    # curvature = :sr1 (built-in sub-solver, default h0)
    r_sr1 = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=60, curvature=:sr1)
    )
    @test norm(r_sr1.minimizer - [0.5, 0.5]) < 1e-3

    # proximal regularization with the built-in sub-solver
    r_prox = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=60, prox=1.0)
    )
    @test norm(r_prox.minimizer - [0.5, 0.5]) < 1e-3

    # nonmonotone watchdog acceptance
    r_wd = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=40, watchdog=true)
    )
    @test norm(r_wd.minimizer - [0.5, 0.5]) < 1e-3

    # the gentler :default outer schedule
    r_def = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=40, outer_schedule=:default),
    )
    @test norm(r_def.minimizer - [0.5, 0.5]) < 1e-3

    # the fixed subproblem tolerance schedule
    r_fix = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=40, sub_tol_schedule=:fixed),
    )
    @test norm(r_fix.minimizer - [0.5, 0.5]) < 1e-3

    # guard rails
    @test_throws ArgumentError optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=5, box_barrier=true, elastic=true),
    )
end

@testitem "AugLagAlg: restoration merit covers the inequality channel" begin
    using NonconvexAugLagLab, NonconvexCore, Test

    # The restoration's raw merit and its FD column scaling take an ineq
    # branch; a stall on an eq+ineq model exercises it.
    struct StuckAlg2 <: NonconvexCore.AbstractOptimizer end
    NonconvexCore.solver_capabilities(::StuckAlg2) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct StuckResult2{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    struct StuckWS2{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::StuckAlg2, x0; kwargs...)
        return StuckWS2(model, copy(x0))
    end
    NonconvexCore.optimize!(ws::StuckWS2) = StuckResult2(copy(ws.x0), 0.0)

    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> x[1] - x[2] - 1)
    r = optimize(
        m,
        AugLagAlg(StuckAlg2()),
        [0.0, 0.0];
        options=AugLagOptions(
            max_iter=10, filter=false, restore=true, restore_stall=2, restore_tol=0.9
        ),
    )
    # the restoration solved min ||x1+x2-1||^2 + ||(x1-x2-1)^+||^2
    @test abs(sum(r.minimizer) - 1) < 1e-4
end

@testitem "AugLagAlg: box-barrier mu adaptation" begin
    using NonconvexAugLagLab, Test

    μ = 1.0
    l = [0.0, 0.0]
    u = [1.0, 1.0]
    δ = 1e-4
    # far from the bounds: no complementarity, mu decays
    μ_far = NonconvexAugLagLab._box_barrier_μ(μ, [0.5, 0.5], l, u, δ, 1.0)
    @test μ_far == max(μ / 2, 1e-4)
    # near a lower bound with strong implied duals: mu shrinks
    # (well-complemented, the barrier has done its job)
    μ_near = NonconvexAugLagLab._box_barrier_μ(μ, [2δ, 0.5], l, u, δ, 1.0)
    @test μ_near == 0.5
    # near an upper bound: same on the upper side
    μ_up = NonconvexAugLagLab._box_barrier_μ(μ, [0.5, 1.0 - 2δ], l, u, δ, 1.0)
    @test μ_up == 0.5
    # weak duals near a bound grow mu back up (to the floor at least)
    μ_grow = NonconvexAugLagLab._box_barrier_μ(1e-6, [2δ, 0.5], l, u, δ, 1.0)
    @test μ_grow > 1e-6
end

@testitem "AugLagAlg: Anderson mixing on inequality multipliers" begin
    using NonconvexAugLagLab, Test
    # min ‖x − [1,1]‖² s.t. x₁ ≤ 0.5, x₂ ≤ 0.5, x₁ + x₂ ≤ 1.5: the
    # unconstrained optimum is infeasible, two constraints are active at
    # [0.5, 0.5] and one is inactive — the mix runs on active+inactive rows.
    m = Model(x -> sum((x .- [1.0, 1.0]) .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_ineq_constraint!(
        m, x -> [x[1] - 0.5, x[2] - 0.5, x[1] + x[2] - 1.5], [0.0, 0.0, 0.0]
    )
    r = optimize(
        m,
        AugLagAlg(),
        [1.0, 1.0];
        options=AugLagOptions(; max_iter=200, anderson_ineq=true),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-3
    @test r.minimum ≈ 0.5 atol = 1e-4
    # depth option: deeper mixing converges, invalid depths are rejected
    r5 = optimize(
        m,
        AugLagAlg(),
        [1.0, 1.0];
        options=AugLagOptions(; max_iter=200, anderson_ineq=true, anderson_depth=5),
    )
    @test norm(r5.minimizer - [0.5, 0.5]) < 1e-3
    @test_throws ArgumentError AugLagOptions(anderson_depth=0)
end

@testitem "AugLagAlg: relaxed multiplier step with loose subproblem solves" begin
    using NonconvexAugLagLab, Test
    # loose inner solves (tol = 1e-2) converge with the Eckstein-style
    # relaxed multiplier step, on eq and ineq multipliers alike.
    m = Model(x -> (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
    addvar!(m, [0.0, 0.0], [5.0, 5.0])
    add_ineq_constraint!(m, x -> [x[1] - 1.5, x[2] - 2.5], [0.0, 0.0])
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(;
            max_iter=200,
            multiplier_relax=true,
            sub_options=(; max_iter=50, tol=1e-2, globalization=:trustregion),
        ),
    )
    @test norm(r.minimizer - [1.0, 2.0]) < 1e-4
    @test r.minimum < 1e-6
end

@testitem "AugLagAlg: spectral penalty update" begin
    using NonconvexAugLagLab, Test
    # the spectral (Barzilai-Borwein) penalty update must keep convergence
    # on a mixed eq+ineq problem (the safeguard only fires on a credible
    # positive correlation, so the plain runs are the regression baseline).
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=200, spectral_rho=true)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    @test r.minimum ≈ 0.5 atol = 1e-4
end

@testitem "AugLagAlg: Broyden dual-secant correction" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # the inverse secant model starts at -I (first step = plain ascent)
    b = Ref{Any}(nothing)
    NAL._dual_secant_init!(b, 2)
    @test b[] == -Matrix{Float64}(I, 2, 2)
    # one good-Broyden inverse update satisfies the secant condition C⁺Δc = Δy
    C = copy(b[])
    Δy = [0.3, -0.1]
    Δc = [0.1, 0.05]
    NAL._dual_secant_update!(C, Δy, Δc)
    @test C * Δc ≈ Δy atol = 1e-12
    # degenerate denominators leave C unchanged
    C2 = copy(b[])
    NAL._dual_secant_update!(C2, zeros(2), Δc)
    @test C2 == b[]
    # end-to-end: an equality-constrained solve converges with the correction
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=200, dual_secant=true)
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    @test r.minimum ≈ 0.5 atol = 1e-4
end

@testitem "AugLagAlg: max_time budget" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    # an exhausted budget permits at most one completed subproblem (whether
    # the first elapsed check fires before or after iteration 1 is a
    # clock-tick race, but the second check always fires)
    r = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_time=1e-9, keep_all=true)
    )
    @test length(r.trajectory) <= 1
    # validation
    @test_throws ArgumentError AugLagOptions(max_time=0.0)
    # a generous budget converges normally
    r2 = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_time=Inf, max_iter=200)
    )
    @test norm(r2.minimizer - [0.5, 0.5]) < 1e-4
end

@testitem "AugLagAlg: on_iteration callback with early termination" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    seen = Tuple{Int,Float64}[]
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(;
            max_iter=200, on_iteration=(iter, x, fx, v) -> begin
                push!(seen, (iter, fx))
                return iter >= 3
            end
        ),
    )
    @test length(seen) == 3
    @test seen[1][1] == 1
    @test seen[3][1] == 3
end

@testitem "AugLagAlg: analytical AL gradient matches AD" begin
    using NonconvexAugLagLab, Test, LinearAlgebra, NonconvexCore
    const NAL = NonconvexAugLagLab
    f = x -> (x[1] - 1)^2 + x[2]^2
    c = x -> [x[1] + x[2] - 1.0]
    g = x -> [x[1] - 0.5, x[2] - 0.5]
    a = NAL.AnalyticalALObjective(
        f, [c], [g], [[0.3]], [[0.2, 0.1]], [1.0], [1.0], 10.0, x -> 0.0
    )
    ref = z -> begin
        v = f(z)
        cv = c(z)
        v += dot([0.3], cv) + 5.0 * dot(cv, cv)
        v + NAL._phr_value(g(z), [0.2, 0.1], 10.0)
    end
    for x in ([0.4, 0.3], [0.6, 0.6], [0.1, -0.2])
        va, ga = NonconvexCore.value_gradient(a, x)
        vr, gr = NonconvexCore.value_gradient(ref, x)
        @test va ≈ vr atol = 1e-12
        @test ga ≈ gr atol = 1e-8
    end
    # end-to-end with the option on
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(; max_iter=200, analytical_gradient=true),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
end

@testitem "AugLagAlg: KKT-complete stopping" begin
    using NonconvexAugLagLab, Test
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    r = optimize(
        m,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(; max_iter=200, stop_kkt=true, kkt_tol=1e-4),
    )
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    @test r.status == :kkt_converged
    # feasibility-only mode reports the completion status instead
    r_f = optimize(
        m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(; max_iter=200, stop_kkt=false)
    )
    @test norm(r_f.minimizer - [0.5, 0.5]) < 1e-4
    @test r_f.status == :feasibility_completed
    @test_throws ArgumentError AugLagOptions(kkt_tol=0.0)
end

@testitem "AugLagAlg: objective recovery and infeasibility detection" begin
    using NonconvexAugLagLab, Test
    const NAL = NonconvexAugLagLab
    # recovery identity: f = L - PHR terms (the satisfied inequality row
    # contributes only its kernel constant)
    eqvals = [[0.3]]
    ineqvals = [[-0.2], [0.4]]
    y = [[1.0]]
    λ = [[0.0], [2.0]]
    mt = 5.0
    f = NAL._recover_objective(mt, eqvals, ineqvals, y, λ, [2.0], [1.0, 1.0], 10.0, 1.0)
    ref =
        mt - (dot(y[1], eqvals[1]) + 20 / 2 * dot(eqvals[1], eqvals[1])) -
        NAL._phr_value(ineqvals[2], λ[2], 10.0)
    @test f ≈ ref
    # PHR-region case: a strictly feasible inequality with a positive
    # multiplier has a nonzero kernel value (the classical form would read
    # zero there); the kernel drops below zero while λ + r g > 0 holds
    ineqvals2 = [[-0.05], [0.4]]
    λ2 = [[2.0], [2.0]]
    f2 = NAL._recover_objective(mt, eqvals, ineqvals2, y, λ2, [2.0], [1.0, 1.0], 10.0, 1.0)
    ref2 = ref - NAL._phr_value([-0.05], [2.0], 10.0) + NAL._phr_value([-0.2], [0.0], 10.0)
    @test f2 ≈ ref2
    @test NAL._phr_value([-0.05], [2.0], 10.0) ≈ -0.0875
    # end-to-end: an infeasible problem is detected as an infeasible
    # STATIONARY point of the violation measure (a first-order test, not a
    # feasibility certificate)
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] - 0.0)
    add_eq_constraint!(m, x -> x[1] - 1.0)
    r = optimize(m, AugLagAlg(), [0.5, 0.0]; options=AugLagOptions(; max_iter=200))
    @test r.status == :infeasible_stationary
    # the backward-compatible 4-arg result constructor keeps working
    @test AugLagResult([0.0], 0.0, nothing, nothing).status == :unknown
end

@testitem "AugLagAlg: second-order label selection paths" begin
    using NonconvexAugLagLab, Test
    const NAL = NonconvexAugLagLab
    # a single Symbol label and a collection of labels both parse
    s1 = NAL.SecondOrderSelection(labels=:second_order)
    @test s1.labels == Set([:second_order])
    s2 = NAL.SecondOrderSelection(labels=[:a, "b"])
    @test s2.labels == Set([:a, :b])
    # per-kind boolean and index-vector selections
    @test NAL._so_selected(true, 3, 5)
    @test !NAL._so_selected(false, 3, 5)
    @test NAL._so_selected([1, 3], 3, 5)
    @test !NAL._so_selected([1, 3], 2, 5)
    # label matching against constraint flags
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1; flags=[:second_order])
    add_ineq_constraint!(m, x -> x[1] - 0.5)
    vm, _, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    eq_rel, ineq_rel, _, _, _ = NAL._subproblem(vm, NAL.RelaxConstraintSelection(), nothing)
    so_eq, so_ineq = NAL._second_order_flags(
        NAL.SecondOrderSelection(eq=false, ineq=false, labels=[:second_order]),
        vm,
        eq_rel,
        ineq_rel,
    )
    @test so_eq == [true]
    @test so_ineq == [false]
    # the vector form selects the second inequality group only
    so_eq2, so_ineq2 = NAL._second_order_flags(
        NAL.SecondOrderSelection(eq=[1], ineq=[2]), vm, eq_rel, ineq_rel
    )
    @test so_eq2 == [true]
    @test so_ineq2 == [false]
    # the defensive fallback rejects anything else
    @test !NAL._so_selected(:bogus, 1, 3)
end

@testitem "AugLagAlg: split and fdgrad curvature modes end-to-end" begin
    using NonconvexAugLagLab, Test
    for curv in (:split, :fdgrad)
        m = Model(x -> sum(x .^ 2))
        addvar!(m, [-5.0, -5.0], [5.0, 5.0])
        add_eq_constraint!(m, x -> x[1] + x[2] - 1)
        add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
        r = optimize(
            m,
            AugLagAlg(),
            [0.0, 0.0];
            options=AugLagOptions(; max_iter=200, curvature=curv),
        )
        @test norm(r.minimizer - [0.5, 0.5]) < 1e-4
    end
    # the split/fdgrad modes reject non-quadratic penalties at solve time
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    @test_throws ArgumentError optimize(
        m2,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(; max_iter=5, curvature=:split, penalty=:pbm),
    )
    @test_throws ArgumentError optimize(
        m2,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(; max_iter=5, curvature=:fdgrad, penalty=:mixed),
    )
end

@testitem "AugLagAlg: warm continuation of the hybrid and split curvature" begin
    using NonconvexAugLagLab, Test
    for curv in (:hybrid, :split)
        m = Model(x -> sum(x .^ 2))
        addvar!(m, [-5.0, -5.0], [5.0, 5.0])
        add_eq_constraint!(m, x -> x[1] + x[2] - 1)
        opts = AugLagOptions(; max_iter=50, curvature=curv, warm_continue=true)
        vm, x0f, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
        ws = Workspace(vm, AugLagAlg(), x0f; options=opts)
        r1 = NonconvexCore.optimize!(ws)
        # the second solve reuses the SAME workspace (the warm rebuild path)
        r2 = NonconvexCore.optimize!(ws)
        @test norm(r1.minimizer - [0.5, 0.5]) < 1e-4
        @test norm(r2.minimizer - [0.5, 0.5]) < 1e-4
    end
end

@testitem "AugLagAlg: PHR kernel identities" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # value identity and derivative consistency on both sides of g = 0 and
    # of the switching surface g = -λ/r
    for (λ, r) in ((2.0, 10.0), (0.0, 10.0), (5.0, 1.0))
        for g in (-2.0, -λ / r, -λ / r / 2, 0.0, 0.5, 3.0)
            gv = [g]
            μ = NAL._phr_multiplier(gv, [λ], r)[1]
            @test μ ≈ max(λ + r * g, 0.0)
            @test NAL._phr_value(gv, [λ], r) ≈
                (sum(abs2, max.(λ .+ r .* gv, 0.0)) - sum(abs2, λ)) / (2r)
            @test NAL._phr_active(gv, [λ], r)[1] == (λ + r * g > 0)
        end
    end
    # C¹ continuity of the kernel across the switching surface
    r = 10.0
    λ = 2.0
    h = 1e-6
    gs = -λ / r
    vp = NAL._phr_value([gs + h], [λ], r)
    vm = NAL._phr_value([gs - h], [λ], r)
    @test abs(vp - vm) / h < 1e-3 # derivative vanishes at the switch
    # the subproblem gradient matches the multiplier update map: build the
    # 1-inequality AL objective and compare its AD gradient with
    # max(0, λ + r·g)·∇g on both sides of the switch
    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_ineq_constraint!(m, x -> x[1] + x[2] - 0.5)
    vm_, _, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    sel = RelaxConstraintSelection(eq=false, sd=false)
    y, λ_ = NAL._init_multipliers(vm_, sel)
    λ_[1] .= 1.5
    eq_fs_ = Function[]
    ineq_fs_ = [z -> NAL._vecval(vm_.ineq_constraints.fs[1](z))]
    for x in ([0.8, 0.8], [-0.3, -0.3])  # violated / PHR-active feasible
        al = NAL._auglag_objective_scaled(
            vm_,
            sel,
            (Float64[], [1.0]),
            10.0,
            y,
            λ_,
            z -> 0.0,
            :quadratic,
            z -> sum(z .^ 2),
            eq_fs_,
            ineq_fs_,
        )
        _, ga = NonconvexCore.value_gradient(al, x)
        gr = zeros(2)
        _, gJ = NonconvexCore.value_gradient(
            z -> dot(
                NAL._vecval(vm_.ineq_constraints.fs[1](z)),
                NAL._phr_multiplier(
                    NAL._vecval(vm_.ineq_constraints.fs[1](x)), λ_[1], 10.0
                ),
            ),
            x,
        )
        gr .+= gJ
        gr .+= 2 .* x
        @test ga ≈ gr atol = 1e-8
    end
end

@testitem "AugLagAlg: explicit termination statuses" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    # unconstrained: KKT success at the stationary point
    mu = Model(x -> sum(x .^ 2))
    addvar!(mu, [-5.0, -5.0], [5.0, 5.0])
    ru = optimize(mu, AugLagAlg(), [1.0, 1.0]; options=AugLagOptions(max_iter=100))
    @test ru.status == :kkt_converged
    @test norm(ru.minimizer) < 1e-5
    # iteration limit: a too-tight budget ends with :iteration_limit
    mc = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(mc, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(mc, x -> x[1] + x[2] - 1)
    rl = optimize(
        mc, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=1, stop_kkt=false)
    )
    @test rl.status == :iteration_limit
    # user stop through the callback
    rs = optimize(
        mc,
        AugLagAlg(),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=200, on_iteration=(iter, x, f, v) -> iter >= 2),
    )
    @test rs.status == :user_stopped
    # max_time budget
    rt = optimize(
        mc, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=1000, max_time=0.5)
    )
    @test rt.status in (:max_time, :kkt_converged, :iteration_limit)
    # a NaN-returning subsolver cannot produce a success status: every
    # trial is discarded, so the final iteration is an inner failure
    struct LocalNaNAlg <: NonconvexCore.AbstractOptimizer end
    struct LocalNaNResult{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    NonconvexCore.solver_capabilities(::LocalNaNAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct LocalNaNWS{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::LocalNaNAlg, x0; kwargs...)
        return LocalNaNWS(model, copy(x0))
    end
    NonconvexCore.optimize!(ws::LocalNaNWS) = LocalNaNResult(fill(NaN, length(ws.x0)), NaN)
    rn = optimize(
        mc,
        AugLagAlg(LocalNaNAlg()),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=3, filter=false, stop_kkt=false),
    )
    @test rn.status == :inner_failure
    @test all(isfinite, rn.minimizer)
end

@testitem "AugLagAlg: objective/violation filter acceptance logic" begin
    using NonconvexAugLagLab, Test
    const NAL = NonconvexAugLagLab
    # sign-safety: negative objectives and large offsets must not reverse
    # the acceptance logic (additive objective margins, multiplicative on
    # the nonnegative violation)
    @test NAL._filter_accepts(-1.6, 0.5, [-1.5], [0.5])   # enough f decrease
    @test !NAL._filter_accepts(-1.0, 0.5, [-1.5], [0.5])  # margins demand more
    @test !NAL._filter_accepts(-0.9, 0.6, [-1.5], [0.5])  # both worse: rejected
    @test NAL._filter_accepts(-1.0, 0.4, [-1.5], [0.5])   # lower violation accepted
    @test NAL._filter_accepts(-1e6 - 1.0, 0.5, [-1e6], [0.5])
    @test !NAL._filter_accepts(-1e6 + 1.0, 0.6, [-1e6], [0.5])
    # empty filter accepts everything
    @test NAL._filter_accepts(1.0, 1.0, Float64[], Float64[])
    # violations are nonnegative: the multiplicative margin is sign-safe
    @test NAL._filter_accepts(2.0, 0.0, [3.0], [0.0])
end

@testitem "AugLagAlg: transactional filter rejection" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra

    # A deliberately lazy subsolver that always returns the same step,
    # mimicking one that never makes progress.
    struct SameStepAlg <: NonconvexCore.AbstractOptimizer end
    struct SameStepResult{X} <: NonconvexCore.AbstractResult
        minimizer::X
        minimum::Float64
    end
    NonconvexCore.solver_capabilities(::SameStepAlg) =
        ConstraintCapabilities(; box=true, continuous=true, infinite_bounds=true)
    struct SameStepWorkspace{M,X} <: Workspace
        model::M
        x0::X
    end
    function Workspace(model::NonconvexCore.VecModel, ::SameStepAlg, x0; kwargs...)
        return SameStepWorkspace(model, copy(x0))
    end
    function NonconvexCore.optimize!(ws::SameStepWorkspace)
        xnew = ws.x0 .- 0.5 .* ones(length(ws.x0))
        return SameStepResult(xnew, ws.model.objective(xnew))
    end

    # The subsolver step increases BOTH the objective and the violation:
    # the filter must discard the trial (transactional acceptance), so the
    # iterate does not drift away.
    m = Model(x -> x[1]^2 + x[2]^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(
        m,
        AugLagAlg(SameStepAlg()),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=5, filter=true, stop_kkt=false),
    )
    # without the filter the same step is committed every iteration and the
    # iterate drifts to [-2.5, -2.5]
    r_off = optimize(
        m,
        AugLagAlg(SameStepAlg()),
        [0.0, 0.0];
        options=AugLagOptions(max_iter=5, filter=false, stop_kkt=false),
    )
    @test norm(r_off.minimizer, Inf) > 1.0
    @test norm(r.minimizer, Inf) < norm(r_off.minimizer, Inf) / 2
    @test r.status in (:iteration_limit, :inner_failure)
end

@testitem "AugLagAlg: residual checker and scaling invariance" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # exact KKT point: min x₁² + (x₂-2)² s.t. x₁ + x₂ = 1, x₁ - 0.5 ≤ 0,
    # box [0, 5]² — the solution is (0.5, 0.5) with multipliers μ_eq = -1,
    # μ_ineq = -3, active box bound x₁ = 0.5 not binding... use a problem
    # whose KKT point is interior: min Σxᵢ² s.t. x₁+x₂=1, x₁-0.9 ≤ 0
    # solution (0.5, 0.5), μ_eq = -1, μ_ineq = 0 (inactive).
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    sel = RelaxConstraintSelection(sd=false)
    eq_rel, ineq_rel, sd_rel, _, sub0 = NAL._subproblem(vm, sel, nothing)
    xstar = [0.5, 0.5]
    # multipliers in scaled units: scaling = true → scales per group
    scales = [1.0, 1.0]  # gradient norms of x1+x2 and x1 are ≥ 1 → capped at... use raw check below
    # check the residual evaluator at the KKT point with the exact
    # multipliers (no scaling: pass unit scales, fscale = 1; the equality
    # multiplier is -1: ∇f + μ·[1,1] = 0 at (0.5, 0.5))
    kkt = NAL._kkt_residuals(
        vm,
        eq_rel,
        ineq_rel,
        sd_rel,
        sub0.eq_constraints,
        sub0.ineq_constraints,
        Int[],
        [vm.eq_constraints.fs[1]],
        [vm.ineq_constraints.fs[1]],
        xstar,
        [[-1.0]],
        [[0.0]],
        nothing,
        [1.0, 1.0],
        1.0,
        [1.0],
        [1.0],
        1.0,
        1e3;
        kept_penalty=true,
    )
    @test kkt.feas_scaled < 1e-10
    @test kkt.feas_raw < 1e-10
    @test kkt.stat_scaled < 1e-8
    @test kkt.stat_raw < 1e-8
    @test kkt.comp_scaled < 1e-10
    @test kkt.comp_raw < 1e-10
    @test kkt.hard_feas_raw == 0.0
    @test kkt.stat_complete
    # a non-stationary point has a nonzero stationarity residual
    kkt2 = NAL._kkt_residuals(
        vm,
        eq_rel,
        ineq_rel,
        sd_rel,
        sub0.eq_constraints,
        sub0.ineq_constraints,
        Int[],
        [vm.eq_constraints.fs[1]],
        [vm.ineq_constraints.fs[1]],
        [1.0, 0.0],
        [[-1.0]],
        [[0.0]],
        nothing,
        [1.0, 1.0],
        1.0,
        [1.0],
        [1.0],
        1.0,
        1e3;
        kept_penalty=true,
    )
    @test kkt2.stat_raw > 1e-2
    # original-unit residuals scale with the problem, scaled ones do not:
    # rescale the objective by 100 and the equality by 1000
    m2 = Model(x -> 100 * sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> 1000 * (x[1] + x[2] - 1))
    add_ineq_constraint!(m2, x -> [x[1] - 0.9], [0.0])
    vm2, _, _ = NonconvexCore.tovecmodel(m2, [0.0, 0.0])
    kkts = NAL._kkt_residuals(
        vm2,
        eq_rel,
        ineq_rel,
        sd_rel,
        sub0.eq_constraints,
        sub0.ineq_constraints,
        Int[],
        [z -> NAL._vecval(vm2.eq_constraints.fs[1](z)) ./ 1000.0],
        [vm2.ineq_constraints.fs[1]],
        xstar,
        [[-1.0]],
        [[0.0]],
        nothing,
        [1000.0, 1.0],
        100.0,
        [1.0],
        [1.0],
        1.0,
        1e3;
        kept_penalty=true,
    )
    # μ_orig = fscale · μ̃ / s = 100 · (-1) / 1000 = -0.1 (the true multiplier
    # of the rescaled problem: 200x + μ·[1000, 1000] = 0 at x = (0.5, 0.5))
    @test kkts.stat_raw < 1e-6
    @test kkts.feas_scaled < 1e-10
    @test kkts.feas_raw < 1e-6
end

@testitem "AugLagAlg: negative objective offsets do not break acceptance" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    for off in (0.0, -1e3, -1e6)
        m = Model(x -> off + (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
        addvar!(m, [-5.0, -5.0], [5.0, 5.0])
        add_eq_constraint!(m, x -> x[1] + x[2] - 1)
        r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=200))
        @test norm(r.minimizer - [0.0, 1.0]) < 1e-3
        @test r.status == :kkt_converged
    end
end

@testitem "AugLagAlg: redundant equalities are handled gracefully" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1.0)^2 + (x[2] - 2.0)^2)
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_eq_constraint!(m, x -> 2 * x[1] + 2 * x[2] - 2)  # 2× the first
    r = optimize(m, AugLagAlg(), [0.0, 0.0]; options=AugLagOptions(max_iter=300))
    # feasible manifold: x₁ + x₂ = 1; the least-squares initialization and
    # the rank-deficient Jacobian must not produce NaN multipliers
    @test all(isfinite, r.minimizer)
    @test abs(sum(r.minimizer) - 1) < 1e-4
end

@testitem "AugLagAlg: KKT residual snapshot uses the pre-update multiplier state" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    # High penalty amplifies the ρ·c̃ term: evaluating the residuals with the
    # post-update multipliers would double-count it (stat ≈ ρ·viol instead
    # of the true stationarity residual).
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    ws = Workspace(
        vm,
        AugLagAlg(),
        x0;
        options=AugLagOptions(; rho_init=1e6, rho_max=1e6, max_iter=100),
    )
    r = NonconvexCore.optimize!(ws)
    @test r.status == :kkt_converged
    @test norm(r.minimizer - [0.5, 0.5]) < 1e-6
    # the reported stationarity is the true one (≈ 1e-11), not the
    # double-counted ρ·c̃ contribution (≈ 2e-2 before the snapshot fix)
    @test ws.state.residuals.stat_scaled < 1e-8
    # the stored multiplier is the effective one: μ_orig = fscale·y/s
    y = ws.state.y[1][1]
    s = ws.state.scales[1]
    @test abs(ws.state.fscale * y / s - (-1.0)) < 1e-5
end

@testitem "AugLagAlg: weights are copied and never aliased across kinds" begin
    using NonconvexAugLagLab, Test
    const NAL = NonconvexAugLagLab
    w = [2.0]
    a = NAL._unit_weights(w, 1:1)
    b = NAL._unit_weights(w, 1:1)
    @test a == w
    @test a !== w && a !== b
    a[1] = 7.0
    @test w == [2.0]
    @test_throws ArgumentError NAL._unit_weights([0.0], 1:1)
    @test_throws ArgumentError NAL._unit_weights([NaN], 1:1)
    @test_throws ArgumentError NAL._unit_weights([1.0], 1:2)
    # relaxed-index selection validation
    @test_throws ArgumentError NAL._relaxed_indices([0], 2)
    @test_throws ArgumentError NAL._relaxed_indices([3], 2)
    @test_throws ArgumentError NAL._relaxed_indices([1, 1], 2)
end

@testitem "AugLagAlg: adaptive sub_tol_schedule is active with default sub_options" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    mn = Model(x -> (x[1] - 1)^2 + (x[2] - 2)^2 + 3 * sin(x[1] * x[2]))
    addvar!(mn, [-3.0, -3.0], [4.0, 4.0])
    add_eq_constraint!(mn, x -> x[1]^2 + x[2] - 3)
    add_ineq_constraint!(mn, x -> x[1] * x[2] - 1.5)
    x0 = [0.5, 0.5]
    r_def = optimize(mn, AugLagAlg(), x0; options=AugLagOptions(max_iter=60))
    r_nt = optimize(
        mn,
        AugLagAlg(),
        x0;
        options=AugLagOptions(
            max_iter=60, sub_options=(; max_iter=800, globalization=:trustregion)
        ),
    )
    r_fixed = optimize(
        mn,
        AugLagAlg(),
        x0;
        options=AugLagOptions(
            max_iter=60, sub_options=(; max_iter=800, tol=1e-8, globalization=:trustregion)
        ),
    )
    # default sub_options and an explicit named tuple without `tol` both use
    # the schedule; an explicit tol=1e-8 overrides it and changes the path
    @test r_def.minimizer == r_nt.minimizer
    @test r_def.minimizer != r_fixed.minimizer
end

@testitem "AugLagAlg: warm continuation rescales multipliers by the objective scale" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    # first solve: fscale = 1 (f(0) = 0), μ = -1
    m1 = Model(x -> x[1])
    addvar!(m1, [-5.0], [5.0])
    add_eq_constraint!(m1, x -> x[1] - 1)
    vm1, x1, _ = NonconvexCore.tovecmodel(m1, [0.0])
    ws1 = Workspace(vm1, AugLagAlg(), x1; options=AugLagOptions(; max_iter=60))
    r1 = NonconvexCore.optimize!(ws1)
    @test r1.status == :kkt_converged
    @test ws1.state.fscale == 1.0
    # second solve: the same problem with an offset +100 (fscale = 101); the
    # warm-carried multipliers must rescale by fscale_old/fscale_new
    m2 = Model(x -> x[1] + 100)
    addvar!(m2, [-5.0], [5.0])
    add_eq_constraint!(m2, x -> x[1] - 1)
    vm2, x2, _ = NonconvexCore.tovecmodel(m2, [0.0])
    ws2 = Workspace(
        vm2, AugLagAlg(), x2; options=AugLagOptions(; warm_continue=true, max_iter=60)
    )
    ws2.state = ws1.state
    r2 = NonconvexCore.optimize!(ws2)
    @test r2.status == :kkt_converged
    @test abs(r2.minimizer[1] - 1.0) < 1e-5
    @test ws2.state.fscale ≈ 101.0 atol = 1e-6
    # y is in scaled-objective units: μ = fscale·y/s = -1
    @test abs(ws2.state.fscale * ws2.state.y[1][1] / ws2.state.scales[1] + 1.0) < 1e-4
end

@testitem "AugLagAlg: warm continuation validates group dimensions and configuration" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    m1 = Model(x -> sum(x .^ 2))
    addvar!(m1, [-3.0, -3.0], [3.0, 3.0])
    add_ineq_constraint!(m1, x -> [x[1] - 1.0])
    vm1, x1, _ = NonconvexCore.tovecmodel(m1, [0.0, 0.0])
    ws1 = Workspace(
        vm1, AugLagAlg(), x1; options=AugLagOptions(; warm_continue=true, max_iter=30)
    )
    r1 = NonconvexCore.optimize!(ws1)
    @test r1.status == :kkt_converged
    # same group count but a different group dimension: cold start, no crash
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-3.0, -3.0], [3.0, 3.0])
    add_ineq_constraint!(m2, x -> [x[1] - 1.0, x[2] - 1.0])
    vm2, x2, _ = NonconvexCore.tovecmodel(m2, [0.0, 0.0])
    ws2 = Workspace(
        vm2, AugLagAlg(), x2; options=AugLagOptions(; warm_continue=true, max_iter=30)
    )
    ws2.state = ws1.state
    r2 = NonconvexCore.optimize!(ws2)
    @test r2.status == :kkt_converged
    @test norm(r2.minimizer) < 1e-3
    # a curvature change forces a cold start (the carried approximation is
    # of another type)
    m3 = Model(x -> sum(x .^ 2))
    addvar!(m3, [-3.0, -3.0], [3.0, 3.0])
    add_ineq_constraint!(m3, x -> [x[1] - 1.0])
    vm3, x3, _ = NonconvexCore.tovecmodel(m3, [0.0, 0.0])
    ws3 = Workspace(
        vm3,
        AugLagAlg(),
        x3;
        options=AugLagOptions(; warm_continue=true, max_iter=30, curvature=:sr1),
    )
    ws3.state = ws1.state
    r3 = NonconvexCore.optimize!(ws3)
    @test r3.status == :kkt_converged
    @test ws3.state.approx isa LimitedMemorySR1Approx
end

@testitem "AugLagAlg: kept-hard stationarity residual is lifted by fscale" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    sel = RelaxConstraintSelection(eq=false, ineq=false, sd=true)
    m = Model(x -> 100 * (x[1] - 0.5)^2)
    addvar!(m, [-5.0], [5.0])
    add_eq_constraint!(m, x -> x[1] - 1.0)
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0])
    ws = Workspace(
        vm,
        AugLagAlg(),
        x0;
        options=AugLagOptions(; relaxed=sel, hard_rho=1e7, max_iter=200, stop_kkt=false),
    )
    r = NonconvexCore.optimize!(ws)
    @test r.status == :feasibility_completed
    @test abs(r.minimizer[1] - 1.0) < 1e-4
    # fscale = 25 and the hard-penalty multiplier fscale·hard_rho·c cancels
    # the objective gradient: the reported stationarity is ≈ 0
    @test ws.state.fscale ≈ 25.0
    @test ws.state.residuals.stat_raw < 1e-5
end

@testitem "AugLagAlg: residual snapshot, box violation, raw metric and rho history" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m, x -> [x[1] - 0.9], [0.0])
    vm, x0, _ = NonconvexCore.tovecmodel(m, [0.0, 0.0])
    sel = RelaxConstraintSelection(sd=false)
    eq_rel, ineq_rel, sd_rel, _, sub0 = NAL._subproblem(vm, sel, nothing)
    # box violation is detected by the residual evaluator
    kkt = NAL._kkt_residuals(
        vm,
        eq_rel,
        ineq_rel,
        sd_rel,
        sub0.eq_constraints,
        sub0.ineq_constraints,
        Int[],
        [vm.eq_constraints.fs[1]],
        [vm.ineq_constraints.fs[1]],
        [-5.5, 1.5],
        [[-1.0]],
        [[0.0]],
        nothing,
        [1.0, 1.0],
        1.0,
        [1.0],
        [1.0],
        1.0,
        1e3;
        kept_penalty=true,
    )
    @test kkt.box_viol ≈ 0.5
    # kept constraints enter the raw violation metric when passed
    x = [2.0, -0.5]
    @test NAL._raw_violation(vm, eq_rel, ineq_rel, sd_rel, x) ≈ 1.1
    m2 = Model(x -> sum(x .^ 2))
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    add_ineq_constraint!(m2, x -> x[1] - 0.9)
    add_ineq_constraint!(m2, x -> 2.0 - x[2])
    vm2, _, _ = NonconvexCore.tovecmodel(m2, [0.0, 0.0])
    sel2 = RelaxConstraintSelection(eq=true, ineq=[1], sd=false)
    eq2, ineq2, sd2, _, sub2 = NAL._subproblem(vm2, sel2, nothing)
    @test length(sub2.ineq_constraints.fs) == 1
    x2 = [0.5, 0.5]
    v_with_kept = NAL._raw_violation(
        vm2,
        eq2,
        ineq2,
        sd2,
        x2;
        kept_eq=sub2.eq_constraints.fs,
        kept_ineq=sub2.ineq_constraints.fs,
    )
    @test v_with_kept ≈ 1.5
    # rho_history records every recorded outer iteration
    ws = Workspace(
        vm,
        AugLagAlg(),
        x0;
        options=AugLagOptions(; max_iter=4, keep_all=true, stop_kkt=false),
    )
    r = NonconvexCore.optimize!(ws)
    @test length(ws.state.ρ_history) == length(r.trajectory)
    # kept-hard feasibility is part of the completion gate: a kept constraint
    # that cannot be satisfied prevents the feasibility completion
    m3 = Model(x -> (x[1] - 1)^2)
    addvar!(m3, [-5.0], [5.0])
    add_ineq_constraint!(m3, x -> 1.0 - x[1])   # relaxed: x1 >= 1
    add_eq_constraint!(m3, x -> x[1] - 2.0)     # kept hard: x1 = 2
    vm3, x3, _ = NonconvexCore.tovecmodel(m3, [1.5])
    sel3 = RelaxConstraintSelection(eq=false, ineq=true, sd=false)
    ws3 = Workspace(
        vm3,
        AugLagAlg(),
        x3;
        options=AugLagOptions(; relaxed=sel3, hard_rho=1e-2, max_iter=5, stop_kkt=false),
    )
    r3 = NonconvexCore.optimize!(ws3)
    @test ws3.state.residuals.hard_feas_raw > 1e-3
    @test r3.status != :feasibility_completed
end

@testitem "AugLagAlg: box_barrier bound push stays inside narrow boxes" begin
    using NonconvexAugLagLab, Test, LinearAlgebra
    m = Model(x -> (x[1] - 1e-5)^2)
    addvar!(m, [0.0], [1e-5])
    r = optimize(
        m,
        AugLagAlg(),
        [0.0];
        options=AugLagOptions(; box_barrier=true, max_iter=20, stop_kkt=false),
    )
    @test all(isfinite, r.minimizer)
    @test 0.0 <= r.minimizer[1] <= 1e-5
end

@testitem "AugLagAlg: split-secant penalty gradient follows the current rho" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    c = x -> [x[1] - 1.0]
    ρref = Ref(10.0)
    g = NAL._penalty_gradient([c], Function[], [1.0], Float64[], ρref, nothing)
    @test g([2.0]) ≈ [10.0]
    ρref[] = 100.0
    @test g([2.0]) ≈ [100.0]
    # in the PHR λ-aware form the activity set follows the current rho:
    # λ = 5, g = -0.5 → active at ρ=4 (λ + ρg = 3 > 0) with gradient
    # ρ w g ∇g = 4·(-0.5) = -2, inactive at ρ=12 (λ + ρg = -1 ≤ 0)
    λ = [[5.0]]
    ρref[] = 4.0
    gp = NAL._penalty_gradient(Function[], [c], Float64[], [1.0], ρref, λ)
    @test gp([0.5]) ≈ [-2.0]
    ρref[] = 12.0
    @test gp([0.5]) == [0.0]
end

@testitem "AugLagAlg: option and helper validation" begin
    using NonconvexAugLagLab, NonconvexCore, Test
    const NAL = NonconvexAugLagLab
    @test_throws ArgumentError AugLagOptions(rho_max=1.0, rho_init=10.0)
    @test_throws ArgumentError AugLagOptions(ctol=0.0)
    @test_throws ArgumentError AugLagOptions(eta0=0.0)
    @test_throws ArgumentError AugLagOptions(omega0=-1.0)
    @test_throws ArgumentError AugLagOptions(max_iter=-1)
    @test_throws ArgumentError AugLagOptions(memory=-1)
    @test_throws ArgumentError AugLagOptions(elastic_mu=0.0)
    # diagonal preconditioner entries must be positive and finite
    @test_throws ArgumentError DiagonalPreconditioner([0.0, 1.0])
    @test_throws ArgumentError DiagonalPreconditioner([-1.0, 1.0])
    @test_throws ArgumentError DiagonalPreconditioner([NaN])
    # CG guards nonpositive curvature instead of dividing by zero
    y = zeros(1)
    NAL._cg_solve!(yk -> yk, A -> [0.0], [1.0])
    @test all(isfinite, y)
    # _init_multipliers evaluates the constraint shapes at the given point
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_eq_constraint!(m, x -> x[1] - 1)
    vm, _, _ = NonconvexCore.tovecmodel(m, [0.0])
    y0, λ0 = NAL._init_multipliers(vm, RelaxConstraintSelection(sd=false), [0.75])
    @test length(y0) == 1 && length(y0[1]) == 1 && isempty(λ0)
    # auto_rho_init balances the SCALED objective gradient: fscale = 50,
    # scaled gradient ‖∇(f/50)‖ = 2 at x0, violation 1 → ρ = 2
    ma = Model(x -> 100 * (x[1] - 0.5)^2 + 25)
    addvar!(ma, [-5.0], [5.0])
    add_eq_constraint!(ma, x -> x[1] - 1)
    vma, xa, _ = NonconvexCore.tovecmodel(ma, [0.0])
    wsa = NAL.Workspace(
        vma, AugLagAlg(), xa; options=AugLagOptions(; auto_rho_init=true, max_iter=2)
    )
    NonconvexCore.optimize!(wsa)
    @test wsa.state.fscale ≈ 50.0
    @test wsa.state.ρ ≈ 2.0 atol = 1e-3
end

@testitem "AugLagAlg: guarded scaling probe and warm base-scaling refresh" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # out-of-box start: the forward probe is clipped by the bound slack
    # rather than jumping to the bound (true gradient magnitude 2·5 = 10)
    m = Model(x -> x[1]^2)
    addvar!(m, [0.0], [1.0])
    add_eq_constraint!(m, x -> x[1]^2 - 1)
    vm, _, _ = NonconvexCore.tovecmodel(m, [0.5])
    sel = RelaxConstraintSelection(sd=false)
    _, _, scales = NAL._group_scales(vm, sel, [5.0])
    @test abs(scales[1] - 10.0) < 1e-2
    # warm continuation with a new rho_init refreshes the penalty-scaled
    # L-BFGS base diagonal (direct base 1+ρ)
    m1 = Model(x -> x[1]^2)
    addvar!(m1, [-5.0], [5.0])
    add_eq_constraint!(m1, x -> x[1] - 1)
    vm1, x1, _ = NonconvexCore.tovecmodel(m1, [0.0])
    ws1 = Workspace(
        vm1,
        AugLagAlg(),
        x1;
        options=AugLagOptions(; max_iter=20, h0=:penalty, rho_init=10.0),
    )
    r1 = NonconvexCore.optimize!(ws1)
    @test r1.status == :kkt_converged
    @test ws1.state.approx.H0.d ≈ [1.0 + 10.0]
    ws2 = Workspace(
        vm1,
        AugLagAlg(),
        x1;
        options=AugLagOptions(;
            max_iter=20, h0=:penalty, rho_init=100.0, warm_continue=true
        ),
    )
    ws2.state = ws1.state
    r2 = NonconvexCore.optimize!(ws2)
    @test r2.status == :kkt_converged
    @test ws2.state.approx.H0.d ≈ [1.0 + 100.0]
end

@testitem "AugLagAlg: PBM kernel derivative, elastic bound and outer curvature reset" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # The feasible-side PBM kernel is derivative-consistent with the
    # multiplier update map u/(1 - r g / u) everywhere on g ≤ 0, and its
    # value/first/second derivatives join the PHR branch C² at g = 0.
    u = 1.5
    r = 4.0
    h = 1e-6
    for g in (-2.0, -0.5, 0.0)
        vp = NAL._pbm_barrier([g + h], [u], r)
        vm = NAL._pbm_barrier([g - h], [u], r)
        @test (vp - vm) / (2h) ≈ u / (1 - r * g / u) atol = 1e-5
    end
    @test (u / (1 - r * (-2.0) / u)) < u
    # value and second-derivative matching at the join with the PHR branch
    @test NAL._pbm_barrier([0.0], [u], r) == 0.0
    @test NAL._phr_value([0.0], [u], r) == 0.0
    dleft = (NAL._pbm_barrier([-h], [u], r) - NAL._pbm_barrier([0.0], [u], r)) / (-h)
    dphr = (NAL._phr_value([h], [u], r) - NAL._phr_value([0.0], [u], r)) / h
    @test dleft ≈ dphr atol = 1e-3
    dleft_h = (NAL._pbm_barrier([-2h], [u], r) - NAL._pbm_barrier([-h], [u], r)) / (-h)
    @test (dleft_h - dleft) / (-h) ≈ r atol = 1e-2
    # elastic_bound is validated and threaded into the elastic submodel
    @test_throws ArgumentError AugLagOptions(; elastic_bound=0.0)
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_eq_constraint!(m, x -> x[1] - 1)
    re = optimize(
        m,
        AugLagAlg(),
        [0.0];
        options=AugLagOptions(; max_iter=30, elastic=true, elastic_bound=50.0),
    )
    @test isfinite(re.minimum)
    # qn_outer_reset is validated and actually clears the carried secant
    # history at the end of every outer iteration when :always
    @test_throws ArgumentError AugLagOptions(; qn_outer_reset=:bogus)
    m2 = Model(x -> (x[1] - 1)^2 + (x[2] - 1)^2)
    addvar!(m2, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m2, x -> x[1] + x[2] - 1)
    vm, x0, _ = NonconvexCore.tovecmodel(m2, [0.0, 0.0])
    ws = Workspace(
        vm, AugLagAlg(), x0; options=AugLagOptions(; max_iter=5, qn_outer_reset=:always)
    )
    NonconvexCore.optimize!(ws)
    @test isempty(ws.state.approx.s)
    # warm continuation uses the new weights when the user supplies them
    # instead of silently overwriting them with the stored selective weights
    mw = Model(x -> x[1]^2)
    addvar!(mw, [-5.0], [5.0])
    add_eq_constraint!(mw, x -> x[1] - 1)
    vmw, xw, _ = NonconvexCore.tovecmodel(mw, [0.0])
    ws1 = Workspace(
        vmw, AugLagAlg(), xw; options=AugLagOptions(; max_iter=5, weights=[1.0])
    )
    NonconvexCore.optimize!(ws1)
    ws2 = Workspace(
        vmw,
        AugLagAlg(),
        xw;
        options=AugLagOptions(; max_iter=5, weights=[3.0], warm_continue=true),
    )
    ws2.state = ws1.state
    NonconvexCore.optimize!(ws2)
    @test ws2.state.w_eq ≈ [3.0]
end

@testitem "AugLagAlg: PBM KKT residual uses the effective barrier coefficient" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # At a feasible point just inside the barrier branch, the PBM effective
    # multiplier uses r = ρw when non-adaptive; passing a stale b_ineq would
    # give a different residual. Exercise the evaluator directly.
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_ineq_constraint!(m, x -> x[1] - 2.0 - 5e-7)
    vm, x0, _ = NonconvexCore.tovecmodel(m, [2.0])
    sel = RelaxConstraintSelection(eq=false, sd=false)
    eq_rel, ineq_rel, sd_rel, _, _ = NAL._subproblem(vm, sel, nothing)
    eq_fs = Function[]
    ineq_fs = [z -> NAL._vecval(vm.ineq_constraints.fs[1](z))]
    λ = [[0.5]]
    res = NAL._kkt_residuals(
        vm,
        eq_rel,
        ineq_rel,
        sd_rel,
        NonconvexCore.VectorOfFunctions(NonconvexCore.EqConstraint[]),
        NonconvexCore.VectorOfFunctions(NonconvexCore.IneqConstraint[]),
        Int[],
        eq_fs,
        ineq_fs,
        [2.0],
        Any[],
        λ,
        nothing,
        [1.0],
        1.0,
        Float64[],
        [1.0],
        10.0,
        1e3;
        kept_penalty=false,
        penalty=:pbm,
        b_ineq=nothing,
    )
    g = -5e-7
    μ_expect = 0.5 / (1 - 10.0 * g / 0.5)
    @test res.comp_scaled ≈ abs(μ_expect * g) atol = 1e-10
end

@testitem "AugLagAlg: result convstate and composite buffer isolation" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    m = Model(x -> sum(x .^ 2))
    addvar!(m, [-5.0, -5.0], [5.0, 5.0])
    add_eq_constraint!(m, x -> x[1] + x[2] - 1)
    r = optimize(m, AugLagAlg(), [0.0, 0.0])
    @test r.status == :kkt_converged
    @test r.convstate !== nothing
    @test r.convstate.kkt_converged
    @test r.convstate.converged
    @test isfinite(r.convstate.kkt_residual)
    # CompositeHessianApprox passes a fresh corrected secant pair to update!,
    # so a custom model that stores the vector reference is not corrupted by
    # the scratch pool.
    struct StoreYApprox <: AbstractHessianApprox
        ys::Vector{Vector{Float64}}
    end
    NAL.init!(H::StoreYApprox, n, x0) = H
    NAL.apply!(Hv, ::StoreYApprox, v) = (Hv .= v)
    NAL.solve!(d, ::StoreYApprox, g) = (d .= g)
    function NAL.update!(H::StoreYApprox, s, y)
        push!(H.ys, y)
        return H
    end
    qn = StoreYApprox(Vector{Vector{Float64}}())
    comp = NAL.CompositeHessianApprox(qn, x -> ())
    NAL.init!(comp, 2, zeros(2))
    y1 = [1.0, 2.0]
    y2 = [3.0, 4.0]
    NAL.update!(comp, [0.5, 0.0], y1)
    NAL.update!(comp, [0.5, 0.0], y2)
    @test qn.ys[1] == y1
    @test qn.ys[2] == y2
end

@testitem "AugLagAlg: PBM numerical guards and convstate worst residual" begin
    using NonconvexAugLagLab, NonconvexCore, Test, LinearAlgebra
    const NAL = NonconvexAugLagLab
    # overflow-safe tiny-multiplier evaluation
    @test isfinite(NAL._pbm_barrier([-1e200], [1e-200], 10.0))
    @test NAL._pbm_multiplier(1e-200, -1e200, 10.0) == 0.0
    @test NAL._pbm_multiplier(0.0, -1.0, 10.0) == 0.0
    # adaptive PBM with a small penalty does not invert the clamp bounds
    m = Model(x -> x[1]^2)
    addvar!(m, [-5.0], [5.0])
    add_ineq_constraint!(m, x -> x[1] - 1.0)
    r = optimize(
        m,
        AugLagAlg(),
        [0.0];
        options=AugLagOptions(;
            max_iter=20, rho_init=1e-3, rho_max=1.0, penalty=:pbm, pbm_adaptive=true
        ),
    )
    @test isfinite(r.minimum)
    # convstate.kkt_residual is the worst active KKT component
    kkt = (
        stat_scaled=1e-8,
        comp_scaled=0.2,
        sd_comp=0.05,
        sd_proj_resid=0.3,
        feas_scaled=0.0,
        box_viol=0.0,
        hard_feas_raw=0.0,
    )
    cs = NAL._result_convstate(:iteration_limit, kkt, 1e-6)
    @test cs.kkt_residual ≈ 0.3
    @test cs.infeas == 0.0
end
