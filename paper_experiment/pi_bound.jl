# pi_bound.jl
#
# Information-relaxation bound (Brown & Smith 2022) on the simplified model (*_simplified instances), with the
# penalty built from the value function of DLP. Usage:
#
#   julia --project=. paper_experiment/pi_bound.jl <instance> <first scenario> <last scenario> <out.csv>
#
# Bound. For any function V̂_t of the state, the penalty of period t
#     π_t = V̂_{t+1}(x_{t+1}) − E[ V̂_{t+1}(X_{t+1}) | x_t, a_t ]
# has zero mean under any non-anticipative policy, so that, for every such policy,
#     E[Σ_t c_t] = E[Σ_t (c_t − π_t)] ≥ E[ min_{a_1..a_T} Σ_t (c_t − π_t) ],
# where the inner minimum is taken with the whole scenario known in advance (perfect information). With π = 0 this
# is the anticipative bound of anticipative.jl. A good V̂ makes the inner problem penalize the "lucky" decisions that
# use the knowledge of the future, and tightens the bound (it is exact with the true value function).
#
# Value function. V̂_t(x) = Σ_m y_{m,t}(x_m), where y_{m,t}(n) is the dual of the flow constraint of component m in
# state n at period t of DLP (paper, eq:fluid) solved ONCE over the whole horizon T = 120 from the initial state
# (every component new). On the simplified model the cost decomposes exactly into the local costs
# local_cost(fd, m, x, mode) (fluid_lp_cg.jl) and the cost of the maintenance days of the joint action (columns of
# the enumeration of fluid_enum_paper.jl).
#
# Inner problem. The penalty is separable over the components. A component in state x at period t moves to the state
# x' drawn from the scenario, from x if it is not maintained and from state 1 if it is (MAINTAINED_AS_STATE1), and
# its penalty is y_{m,t+1}(x') − Σ_{n'} P_m(n' | s) y_{m,t+1}(n'), s = x or 1, with the transition matrices of the
# simulator (P_period). The penalty is therefore added to the arc costs of the MILP of anticipative.jl, which is
# solved on every scenario with the same draws as the simulations (common random numbers).

using JuMP, Gurobi, Printf, Random, Statistics, Serialization

include(joinpath(@__DIR__, "anticipative.jl"))   # instances.jl, fluid_lp_cg.jl, simulation.jl
include(joinpath(@__DIR__, "fluid_cg_paper.jl"))
include(joinpath(@__DIR__, "fluid_enum_paper.jl"))
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

"Simulator transition matrix (to, from) of component m."
sim_P(fd::FluidData, m::Int) = fd.inst.poles[fd.pole_of[m]].P_period[fd.comp_of[m]]

"""
Joint fluid LP over the periods 1..T from the state x0, with every joint action of the enumeration, exact costs of
the simplified model. Returns (LP value, y) with y[m][t][n] the dual of the flow constraint of (m, n, t).
`P` gives the transition matrix (to, from) used by the LP.
"""
function fluid_value_function(fd::FluidData, x0::Vector{Int}, T::Int; P = m -> paper_P(fd, m))
    E = joint_action_enum(fd)
    @assert all(fd.K0 .== 0)
    cols = [b for b in eachindex(E.col_cost) if all(E.kappas[E.col_kappa[b]] .== 0)]
    M = fd.M
    model = direct_model(Gurobi.Optimizer(GRB_ENV)); set_silent(model)
    q = Dict{NTuple{4,Int},VariableRef}()
    for m in 1:M, t in 1:T, n in 1:fd.n_states[m], mode in 1:2
        q[(m, n, mode, t)] = @variable(model, lower_bound = 0)
    end
    μ = Dict{Tuple{Int,Int},VariableRef}()
    for t in 1:T, b in cols
        μ[(b, t)] = @variable(model, lower_bound = 0)
    end
    @objective(model, Min,
        sum(local_cost(fd, m, n, mode) * q[(m, n, mode, t)] for m in 1:M, t in 1:T, n in 1:fd.n_states[m], mode in 1:2) +
        sum(E.col_cost[b] * μ[(b, t)] for t in 1:T, b in cols))
    flow = Dict{NTuple{3,Int},ConstraintRef}()
    for m in 1:M, n in 1:fd.n_states[m]
        flow[(m, n, 1)] = @constraint(model, sum(q[(m, n, mode, 1)] for mode in 1:2) == (n == x0[m] ? 1.0 : 0.0))
    end
    Pm = [P(m) for m in 1:M]
    for m in 1:M, t in 2:T, n in 1:fd.n_states[m]
        # mode 1: transition P; mode 2 (maintained): new, or, with MAINTAINED_AS_STATE1, the transition of state 1
        maint_to_n = MAINTAINED_AS_STATE1 ? Pm[m][n, 1] : (n == 1 ? 1.0 : 0.0)
        rhs = sum(Pm[m][n, np] * q[(m, np, 1, t - 1)] for np in 1:fd.n_states[m]) +
              maint_to_n * sum(q[(m, np, 2, t - 1)] for np in 1:fd.n_states[m])
        flow[(m, n, t)] = @constraint(model, sum(q[(m, n, mode, t)] for mode in 1:2) - rhs == 0)
    end
    for t in 1:T
        @constraint(model, sum(μ[(b, t)] for b in cols) == 1)
        for m in 1:M, mode in 1:2
            bs = [b for b in cols if (E.sets[E.col_set[b]][m] ? 2 : 1) == mode]
            @constraint(model, sum(q[(m, n, mode, t)] for n in 1:fd.n_states[m]) == sum(μ[(b, t)] for b in bs; init = 0.0))
        end
    end
    optimize!(model)
    assert_is_solved_and_feasible(model; dual = true)
    y = [[[dual(flow[(m, n, t)]) for n in 1:fd.n_states[m]] for t in 1:T] for m in 1:M]
    return objective_value(model), y
end

"""
Arc costs of component m with the penalty: as anticipative.jl's arc_costs, minus the penalty of every period.
y[t][n] is the value function of the component at period t (y[T+1] = 0). Not maintained in period t: the next state
is drawn from the current one. Maintained in period t: the next state is new (no penalty) or, with
MAINTAINED_AS_STATE1, drawn from state 1, and the penalty compares it with the expectation from state 1.
"""
function penalized_arc_costs(fd::FluidData, U, m::Int, T::Int, y)
    P = sim_P(fd, m); N = size(P, 1)
    Ey = [t <= T ? [sum(P[np, x] * y[t][np] for np in 1:N) for x in 1:N] : zeros(N) for t in 1:(T + 1)]
    yv(t, n) = t <= T ? y[t][n] : 0.0
    rep = exposed_days(fd, m, 2) / fd.inst.T_period
    C = fill(Inf, T, T); E = zeros(T)
    for i in 1:T
        x = arc_start_state(P, U, m, i); cum = 0.0
        for t in i:T
            pen_maint = MAINTAINED_AS_STATE1 ? yv(t + 1, sample_next(P, 1, U[t, 1, m])) - Ey[t + 1][1] : 0.0
            C[i, t] = cum + fd.δ[m][x] * rep + fd.cc[m] - pen_maint   # maintained in period t
            cum += fd.δ[m][x]
            xn = sample_next(P, x, U[t, 1, m])
            cum -= yv(t + 1, xn) - Ey[t + 1][x]   # not maintained in period t: penalty
            x = xn
        end
        E[i] = cum
    end
    return C, E
end

function solve_pi!(am::AnticipativeModel, fd::FluidData, scen::Int, ys)
    U = scenario_draws(fd, scen)
    for m in 1:fd.M
        C, E = isnothing(ys) ? arc_costs(fd, U, m, am.T) : penalized_arc_costs(fd, U, m, am.T, ys[m])
        for i in 1:am.T
            for j in i:am.T
                set_objective_coefficient(am.model, am.arc[(m, i, j)], C[i, j])
            end
            set_objective_coefficient(am.model, am.endarc[(m, i)], E[i])
        end
    end
    optimize!(am.model)
    # with a time limit (PI_TIME_LIMIT), the best bound of an unfinished MILP is still a valid lower bound
    @assert termination_status(am.model) in (MOI.OPTIMAL, MOI.TIME_LIMIT) "scenario $scen: $(termination_status(am.model))"
    # best bound of the MILP (<= its optimal value), so that the reported value is a valid bound whatever the MIP gap
    return objective_bound(am.model), solve_time(am.model)
end

if abspath(PROGRAM_FILE) == @__FILE__
    instance, first_scen, last_scen, out = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4]
    fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
    T = fd.inst.n_years * N_PERIODS_PER_YEAR
    t0 = time()
    # value function: duals of JFLP over the horizon, enumerated (one substation) or read from fluid_bound_cg.jl (PI_Y)
    lpv, ys = haskey(ENV, "PI_Y") ? (NaN, deserialize(ENV["PI_Y"])) : fluid_value_function(fd, ones(Int, fd.M), T)
    @printf("Joint fluid LP over %d periods: value %.4f, V̂_1(x0) = %.4f (%.1fs)\n", T, lpv,
            sum(ys[m][1][1] for m in 1:fd.M), time() - t0)
    am = build_anticipative(fd)
    set_optimizer_attribute(am.model, "MIPGap", 0.0)   # inner problems solved to optimality
    haskey(ENV, "PI_TIME_LIMIT") && set_optimizer_attribute(am.model, "TimeLimit", parse(Float64, ENV["PI_TIME_LIMIT"]))
    skip_antic = get(ENV, "PI_SKIP_ANTICIPATIVE", "0") == "1"
    done = Set{Int}()
    isfile(out) && for l in readlines(out)[2:end]; push!(done, parse(Int, split(l, ",")[1])); end
    for scen in first_scen:last_scen
        scen in done && continue
        a, ta = skip_antic ? (NaN, 0.0) : solve_pi!(am, fd, scen, nothing)
        b, tb = solve_pi!(am, fd, scen, ys)
        append_csv(out, "scenario,anticipative,penalized,time_anticipative,time_penalized",
                   @sprintf("%d,%.4f,%.4f,%.3f,%.3f", scen, a, b, ta, tb))
        @printf("  scenario %4d  anticipative %.4f  penalized %.4f  (%.1fs + %.1fs)\n", scen, a, b, ta, tb)
        flush(stdout)
    end
end
