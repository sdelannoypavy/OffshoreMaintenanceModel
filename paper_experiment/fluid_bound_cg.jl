# fluid_bound_cg.jl
#
# Lower bounds on the optimal expected cost of the simplified instances (*_simple) with any number of substations:
# JFLP and the order-2 fluid LP (pairs of components of a same substation) solved ONCE over the whole horizon
# T = 120 from the initial state, by column generation. Usage:
#
#   FIRST_START_DAY=16 QUOTA_STEP=15 julia --project=. paper_experiment/fluid_bound_cg.jl <instance> <out prefix>
#
# Writes <out prefix>_bounds.txt (both LP values) and <out prefix>_y.jls (the duals y[m][t][n] of the flow
# constraints of JFLP, used by pi_bound.jl as value function for the information-relaxation penalty).
#
# LP (same as order2_bound.jl, which enumerates the joint actions and is limited to one substation): variables
# q^m_{n,a,t} (component m in state n with local action a at period t), q^G_{(n1,n2),(a1,a2),t} for the pairs G
# (order 2 only) and μ_{b,t} (weight of joint action b at period t). The cost of a period is exactly separable on the
# simplified instances: local_cost(fd, m, n, a) plus the cost f(b) of the maintenance days of the joint action.
#
# Column generation. A joint action is a schedule of every substation on the start-day grid (slots of QUOTA_STEP
# days from FIRST_START_DAY), the substations sharing the technician capacity R on every slot. Its cost is the sum
# over substations of the penalty of their maintenance days. The reduced cost of μ_{b,t} is f(b) plus the duals of
# the consistency constraints of every component (and every pair of a same substation) minus the dual of
# Σ_b μ_{b,t} = 1. It is a sum over substations of terms that only depend on the schedule of the substation, linked
# by the technician capacity. The pricing problem is therefore solved exactly by dynamic programming over the
# substations, with state the technician load of every slot.

using JuMP, Gurobi, Printf, Serialization

include(joinpath(@__DIR__, "instances.jl"))
include(joinpath(@__DIR__, "fluid_lp_cg.jl"))
include(joinpath(@__DIR__, "fluid_cg_paper.jl"))
include(joinpath(@__DIR__, "fluid_enum_paper.jl"))
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

tp(Pm, n, np, a) = a == 1 ? Pm[n, np] : (n == 1 ? 1.0 : 0.0)

"Schedule options of one substation: modes of its components, technician load of every slot (in 1/1000), cost."
struct PoleOption
    modes::Vector{Int}
    load::Vector{Int}
    cost::Float64
end

"""
Options of substation p: every schedule of its components on the start-day grid with load ≤ R on every slot,
reduced to one option of least cost per (modes, load profile).
"""
function pole_options(fd::FluidData, p::Int)
    inst = fd.inst; Δ = QUOTA_STEP; first = FIRST_START_DAY; Tp = inst.T_period
    nslots = (Tp - first + 1) ÷ Δ
    @assert all(d % Δ == 0 for d in fd.d) && (Tp - first + 1) % Δ == 0
    pen = inst.poles[p].daily_penalty[1]
    @assert all(==(pen), inst.poles[p].daily_penalty)
    ms = fd.comps_of_pole[p]; Rk = round(Int, 1000 * inst.R)
    best = Dict{Tuple{Vector{Int},Vector{Int}},Float64}()
    load = zeros(Int, nslots); modes = ones(Int, length(ms)); cover = zeros(Int, nslots)
    function rec(i)
        if i > length(ms)
            c = pen * Δ * count(>(0), cover)
            key = (copy(modes), copy(load))
            c < get(best, key, Inf) && (best[key] = c)
            return
        end
        rec(i + 1)
        m = ms[i]; nd = fd.d[m] ÷ Δ; r = round(Int, 1000 * fd.rho[m])
        for k in 1:(nslots - nd + 1)
            sl = k:(k + nd - 1)
            all(load[s] + r <= Rk for s in sl) || continue
            load[sl] .+= r; cover[sl] .+= 1; modes[i] = 2
            rec(i + 1)
            load[sl] .-= r; cover[sl] .-= 1; modes[i] = 1
        end
    end
    rec(1)
    return [PoleOption(k[1], k[2], c) for (k, c) in best], Rk
end

mutable struct BoundMaster
    model::Model
    q::Dict{NTuple{4,Int},VariableRef}
    flow::Dict{NTuple{3,Int},ConstraintRef}
    cons::Dict{NTuple{3,Int},ConstraintRef}          # (m, a, t): Σ_n q - Σ_b μ = 0
    pcons::Dict{NTuple{4,Int},ConstraintRef}         # (G index, a1, a2, t): Σ g - Σ_b μ = 0
    conv::Vector{ConstraintRef}                      # Σ_b μ_{b,t} = 1
    cols::Vector{Dict{Vector{Int},Float64}}          # modes -> cost of the columns already in the master, per t
    ncols::Int
end

function build_bound_master(fd::FluidData, T::Int, pairs::Vector{Tuple{Int,Int}})
    M = fd.M; N = fd.n_states; P = [paper_P(fd, m) for m in 1:M]
    model = direct_model(Gurobi.Optimizer(GRB_ENV)); set_silent(model)
    q = Dict{NTuple{4,Int},VariableRef}()
    for m in 1:M, t in 1:T, n in 1:N[m], a in 1:2
        q[(m, n, a, t)] = @variable(model, lower_bound = 0)
    end
    @objective(model, Min, sum(local_cost(fd, m, n, a) * q[(m, n, a, t)] for m in 1:M, t in 1:T, n in 1:N[m], a in 1:2))
    flow = Dict{NTuple{3,Int},ConstraintRef}()
    for m in 1:M, n in 1:N[m]
        flow[(m, n, 1)] = @constraint(model, sum(q[(m, n, a, 1)] for a in 1:2) == (n == 1 ? 1.0 : 0.0))
    end
    for m in 1:M, t in 2:T, n in 1:N[m]
        flow[(m, n, t)] = @constraint(model, sum(q[(m, n, a, t)] for a in 1:2) -
            sum(tp(P[m], n, np, a) * q[(m, np, a, t - 1)] for np in 1:N[m], a in 1:2 if tp(P[m], n, np, a) != 0) == 0)
    end
    cons = Dict{NTuple{3,Int},ConstraintRef}()
    for m in 1:M, a in 1:2, t in 1:T
        cons[(m, a, t)] = @constraint(model, sum(q[(m, n, a, t)] for n in 1:N[m]) == 0)
    end
    pcons = Dict{NTuple{4,Int},ConstraintRef}()
    for (gi, (m1, m2)) in enumerate(pairs)
        g = Dict{NTuple{5,Int},VariableRef}()
        for t in 1:T, n1 in 1:N[m1], n2 in 1:N[m2], a1 in 1:2, a2 in 1:2
            g[(n1, n2, a1, a2, t)] = @variable(model, lower_bound = 0)
        end
        for t in 1:T, n1 in 1:N[m1], n2 in 1:N[m2]
            lhs = sum(g[(n1, n2, a1, a2, t)] for a1 in 1:2, a2 in 1:2)
            if t == 1
                @constraint(model, lhs == (n1 == 1 && n2 == 1 ? 1.0 : 0.0))
            else
                rhs = AffExpr(0.0)
                for p1 in 1:N[m1], a1 in 1:2
                    w1 = tp(P[m1], n1, p1, a1); w1 == 0 && continue
                    for p2 in 1:N[m2], a2 in 1:2
                        w2 = tp(P[m2], n2, p2, a2); w2 == 0 && continue
                        add_to_expression!(rhs, w1 * w2, g[(p1, p2, a1, a2, t - 1)])
                    end
                end
                @constraint(model, lhs - rhs == 0)
            end
        end
        for t in 1:T
            for n1 in 1:N[m1], a1 in 1:2
                @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n2 in 1:N[m2], a2 in 1:2) - q[(m1, n1, a1, t)] == 0)
            end
            for n2 in 1:N[m2], a2 in 1:2
                @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n1 in 1:N[m1], a1 in 1:2) - q[(m2, n2, a2, t)] == 0)
            end
            for a1 in 1:2, a2 in 1:2
                pcons[(gi, a1, a2, t)] = @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n1 in 1:N[m1], n2 in 1:N[m2]) == 0)
            end
        end
    end
    # the column "no maintenance" of every period keeps the master feasible, and carries the constraint Σ_b μ_{b,t} = 1
    conv = ConstraintRef[]
    for t in 1:T
        v = @variable(model, lower_bound = 0)
        push!(conv, @constraint(model, v == 1))
        for m in 1:M
            set_normalized_coefficient(cons[(m, 1, t)], v, -1.0)
        end
        for (gi, _) in enumerate(pairs)
            set_normalized_coefficient(pcons[(gi, 1, 1, t)], v, -1.0)
        end
    end
    cols = [Dict{Vector{Int},Float64}(ones(Int, M) => 0.0) for _ in 1:T]
    return BoundMaster(model, q, flow, cons, pcons, conv, cols, T)
end

function add_bound_column!(bm::BoundMaster, pairs, modes::Vector{Int}, cost::Float64, t::Int)
    haskey(bm.cols[t], modes) && return false
    bm.cols[t][copy(modes)] = cost
    v = @variable(bm.model, lower_bound = 0)
    set_objective_coefficient(bm.model, v, cost)
    set_normalized_coefficient(bm.conv[t], v, 1.0)
    for m in eachindex(modes)
        set_normalized_coefficient(bm.cons[(m, modes[m], t)], v, -1.0)
    end
    for (gi, (m1, m2)) in enumerate(pairs)
        set_normalized_coefficient(bm.pcons[(gi, modes[m1], modes[m2], t)], v, -1.0)
    end
    bm.ncols += 1
    return true
end

"""
Exact pricing at period t: joint action of least reduced cost, by dynamic programming over the substations with
state the technician load of every slot. Returns (reduced cost, modes of every component, cost f(b)).
"""
function price_bound(fd::FluidData, bm::BoundMaster, pairs, opts, Rk, t::Int)
    K = fd.inst.n_poles
    λ(m, a) = dual(bm.cons[(m, a, t)])
    pairs_of = [[(gi, G) for (gi, G) in enumerate(pairs) if fd.pole_of[G[1]] == p] for p in 1:K]
    pos = Dict(m => i for p in 1:K for (i, m) in enumerate(fd.comps_of_pole[p]))
    states = Dict{Vector{Int},Tuple{Float64,Vector{Int}}}(zeros(Int, length(first(opts[1]).load)) => (0.0, Int[]))
    for p in 1:K
        ms = fd.comps_of_pole[p]
        rcs = [o.cost + sum(λ(m, o.modes[i]) for (i, m) in enumerate(ms)) +
               sum((dual(bm.pcons[(gi, o.modes[pos[G[1]]], o.modes[pos[G[2]]], t)]) for (gi, G) in pairs_of[p]); init = 0.0)
               for o in opts[p]]
        new = Dict{Vector{Int},Tuple{Float64,Vector{Int}}}()
        for (s, (v, ch)) in states, (j, o) in enumerate(opts[p])
            ns = s .+ o.load
            any(>(Rk), ns) && continue
            nv = v + rcs[j]
            nv < get(new, ns, (Inf, Int[]))[1] && (new[ns] = (nv, vcat(ch, j)))
        end
        states = new
    end
    v, ch = minimum(values(states))
    modes = vcat([opts[p][ch[p]].modes for p in 1:K]...)
    cost = sum(opts[p][ch[p]].cost for p in 1:K)
    # modes are ordered by substation, then by component of the substation: back to the component order of fd
    full = zeros(Int, fd.M)
    k = 0
    for p in 1:K, m in fd.comps_of_pole[p]
        k += 1; full[m] = modes[k]
    end
    return v - dual(bm.conv[t]), full, cost
end

function solve_bound_cg!(fd, bm, pairs, opts, Rk, T; tol = 1e-7, max_iter = 500, label = "", gap = 0.0, simplex_after_first = false, io = nothing)
    best_lb = -Inf
    for it in 1:max_iter
        # after the first solve, primal simplex warm-started from the previous basis (exact duals, few pivots per iteration)
        simplex_after_first && it == 2 && set_optimizer_attribute(bm.model, "Method", 0)
        t0 = time(); optimize!(bm.model)
        if termination_status(bm.model) in (MOI.INFEASIBLE, MOI.INFEASIBLE_OR_UNBOUNDED, MOI.NUMERICAL_ERROR)
            # the LP is always feasible (the column "no maintenance" of every period): numerical trouble of presolve
            set_optimizer_attribute(bm.model, "Presolve", 0); optimize!(bm.model)
        end
        ts = time() - t0
        @assert termination_status(bm.model) in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED) "$(termination_status(bm.model))"
        lpv = objective_value(bm.model)
        t0 = time(); n_new = 0; lb = lpv
        for t in 1:T
            rc, modes, cost = price_bound(fd, bm, pairs, opts, Rk, t)
            lb += min(0.0, rc)
            rc < -tol && add_bound_column!(bm, pairs, modes, cost, t) && (n_new += 1)
        end
        best_lb = max(best_lb, lb)
        @printf("%s iter %3d  LP %.4f  Lagrangian bound %.4f  best bound %.4f  master %.1fs  pricing %.1fs  new %d  columns %d\n",
                label, it, lpv, lb, best_lb, ts, time() - t0, n_new, bm.ncols)
        flush(stdout)
        isnothing(io) || (@printf(io, "%s iter %d LP %.6f bound %.6f\n", label, it, lpv, best_lb); flush(io))
        n_new == 0 && return lpv
        # valid stop: with the exact duals of the simplex, the Lagrangian bound is a lower bound on the LP value
        gap > 0 && lpv - best_lb <= gap * abs(lpv) && return best_lb
    end
    error("column generation did not converge")
end

if abspath(PROGRAM_FILE) == @__FILE__
    instance, prefix = ARGS[1], ARGS[2]
    fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
    T = fd.inst.n_years * N_PERIODS_PER_YEAR
    K = fd.inst.n_poles
    opts_Rk = [pole_options(fd, p) for p in 1:K]
    opts = [o[1] for o in opts_Rk]; Rk = opts_Rk[1][2]
    @printf("instance %s: %d substations, %d components, %s options per substation\n", instance, K, fd.M,
            string(length.(opts)))
    # order 1
    bm1 = build_bound_master(fd, T, Tuple{Int,Int}[])
    set_optimizer_attribute(bm1.model, "Method", 0)
    v1 = solve_bound_cg!(fd, bm1, Tuple{Int,Int}[], opts, Rk, T; label = "order 1")
    y = [[[dual(bm1.flow[(m, n, t)]) for n in 1:fd.n_states[m]] for t in 1:T] for m in 1:fd.M]
    serialize(prefix * "_y.jls", y)
    open(prefix * "_bounds.txt", "w") do io; @printf(io, "order1 %.6f\n", v1); end
    # order 2 (pairs of a same substation), initialized with the columns of order 1
    pairs = same_pole_pairs(fd)
    bm2 = build_bound_master(fd, T, pairs)
    set_optimizer_attribute(bm2.model, "Method", 2)
    # first solve by barrier WITH crossover (a basis, exact duals), then warm-started primal simplex
    set_optimizer_attribute(bm2.model, "Crossover", parse(Int, get(ENV, "O2_CROSSOVER", "-1")))
    set_optimizer_attribute(bm2.model, "Aggregate", 0)   # with aggregation, presolve wrongly declares this long-horizon LP infeasible (as for the order-2 master of fluid_cg_paper.jl)
    for t in 1:T, (modes, cost) in bm1.cols[t]
        add_bound_column!(bm2, pairs, modes, cost, t)
    end
    v2 = open(prefix * "_o2_progress.txt", "w") do io
        solve_bound_cg!(fd, bm2, pairs, opts, Rk, T; label = "order 2", gap = parse(Float64, get(ENV, "O2_GAP", "1e-4")),
                        simplex_after_first = get(ENV, "O2_CROSSOVER", "-1") != "0", io = io)
    end
    open(prefix * "_bounds.txt", "a") do io; @printf(io, "order2 %.6f\n", v2); end
    println("done")
end
