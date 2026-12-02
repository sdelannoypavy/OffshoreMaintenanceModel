# order2_bound.jl
#
# Lower bounds on the optimal expected cost of the simplified instances (*_simple), from the Joint fluid LP (order 1)
# and the order-2 fluid LP (paper, Section 4.2) solved ONCE over the whole horizon T = 120 from the initial state
# (every component new). Usage:
#
#   FIRST_START_DAY=16 QUOTA_STEP=15 julia --project=. paper_experiment/order2_bound.jl <instance> [pairs: pole|all]
#
# On the simplified instances the cost of a period is exactly the sum of the local costs local_cost(fd, m, x, mode)
# (fluid_lp_cg.jl) and of the cost of the maintenance days of the joint action (columns of the enumeration of
# fluid_enum_paper.jl). Both LPs are relaxations of the exact LP of the MDP (the marginals of any policy satisfy their
# constraints), so their values are lower bounds on the expected cost of any policy, and the order-2 value is at
# least the order-1 value. No pair cost is added (the cost is exactly separable on these instances).
#
# Order-2 LP: on top of the order-1 variables q^m_{n,a,t} and μ_{b,t}, every pair G = (m1, m2) has variables
# q^G_{(n1,n2),(a1,a2),t} >= 0 with
#   * initial condition at t = 1 (both components new) and flow at t >= 2 with the product transitions
#     P_{m1}(n1 | n1', a1) P_{m2}(n2 | n2', a2) (a maintained component is reset to state 1),
#   * marginalization onto each component: Σ_{n2,a2} q^G = q^{m1}_{n1,a1,t}, and the same for m2,
#   * consistency with the joint actions: Σ_{n1,n2} q^G_{.,(a1,a2),t} = Σ_{b | (A_{m1}(b), A_{m2}(b)) = (a1,a2)} μ_{b,t}.
# Transitions: cleaned matrices paper_P (fluid_cg_paper.jl), as in the fluid LPs of the paper.

using JuMP, Gurobi, Printf

include(joinpath(@__DIR__, "instances.jl"))
include(joinpath(@__DIR__, "fluid_lp_cg.jl"))
include(joinpath(@__DIR__, "fluid_cg_paper.jl"))
include(joinpath(@__DIR__, "fluid_enum_paper.jl"))
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

"Transition probability n' -> n of component m under mode a (1: not maintained, 2: maintained, reset to state 1)."
tp(Pm, n, np, a) = a == 1 ? Pm[n, np] : (n == 1 ? 1.0 : 0.0)

function fluid_bound(fd::FluidData, T::Int; pairs::Vector{Tuple{Int,Int}} = Tuple{Int,Int}[], method::Int = 2)
    E = joint_action_enum(fd)
    @assert all(fd.K0 .== 0)
    cols = [b for b in eachindex(E.col_cost) if all(E.kappas[E.col_kappa[b]] .== 0)]
    mode_of(b, m) = E.sets[E.col_set[b]][m] ? 2 : 1
    M = fd.M; N = fd.n_states; P = [paper_P(fd, m) for m in 1:M]
    model = direct_model(Gurobi.Optimizer(GRB_ENV)); set_silent(model)
    set_optimizer_attribute(model, "Method", method)
    q = Dict{NTuple{4,Int},VariableRef}()
    for m in 1:M, t in 1:T, n in 1:N[m], a in 1:2
        q[(m, n, a, t)] = @variable(model, lower_bound = 0)
    end
    μ = Dict{Tuple{Int,Int},VariableRef}()
    for t in 1:T, b in cols
        μ[(b, t)] = @variable(model, lower_bound = 0)
    end
    @objective(model, Min,
        sum(local_cost(fd, m, n, a) * q[(m, n, a, t)] for m in 1:M, t in 1:T, n in 1:N[m], a in 1:2) +
        sum(E.col_cost[b] * μ[(b, t)] for t in 1:T, b in cols))
    for m in 1:M, n in 1:N[m]
        @constraint(model, sum(q[(m, n, a, 1)] for a in 1:2) == (n == 1 ? 1.0 : 0.0))
    end
    for m in 1:M, t in 2:T, n in 1:N[m]
        @constraint(model, sum(q[(m, n, a, t)] for a in 1:2) ==
                           sum(tp(P[m], n, np, a) * q[(m, np, a, t - 1)] for np in 1:N[m], a in 1:2 if tp(P[m], n, np, a) != 0))
    end
    for t in 1:T
        @constraint(model, sum(μ[(b, t)] for b in cols) == 1)
        for m in 1:M, a in 1:2
            @constraint(model, sum(q[(m, n, a, t)] for n in 1:N[m]) == sum(μ[(b, t)] for b in cols if mode_of(b, m) == a; init = 0.0))
        end
    end
    for (m1, m2) in pairs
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
                @constraint(model, lhs == rhs)
            end
        end
        for t in 1:T
            # marginalization onto each component
            for n1 in 1:N[m1], a1 in 1:2
                @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n2 in 1:N[m2], a2 in 1:2) == q[(m1, n1, a1, t)])
            end
            for n2 in 1:N[m2], a2 in 1:2
                @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n1 in 1:N[m1], a1 in 1:2) == q[(m2, n2, a2, t)])
            end
            # consistency with the joint actions
            for a1 in 1:2, a2 in 1:2
                @constraint(model, sum(g[(n1, n2, a1, a2, t)] for n1 in 1:N[m1], n2 in 1:N[m2]) ==
                                   sum(μ[(b, t)] for b in cols if mode_of(b, m1) == a1 && mode_of(b, m2) == a2; init = 0.0))
            end
        end
    end
    return model
end

if abspath(PROGRAM_FILE) == @__FILE__
    instance = ARGS[1]
    which = length(ARGS) >= 2 ? ARGS[2] : "pole"
    fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
    T = fd.inst.n_years * N_PERIODS_PER_YEAR
    @printf("instance %s, %d components, states %s, T = %d\n", instance, fd.M, string(fd.n_states), T)
    for (name, pairs) in (("order 1", Tuple{Int,Int}[]),
                          ("order 2", which == "all" ? [(i, j) for i in 1:fd.M for j in (i + 1):fd.M] : same_pole_pairs(fd)))
        t0 = time(); model = fluid_bound(fd, T; pairs = pairs); tb = time() - t0
        t0 = time(); optimize!(model); ts = time() - t0
        @printf("%s (%d pairs): status %s, value %.4f, dual value %.4f, %d variables, %d constraints, build %.1fs, solve %.1fs\n",
                name, length(pairs), termination_status(model), objective_value(model), dual_objective_value(model), num_variables(model),
                num_constraints(model; count_variable_in_set_constraints = false), tb, ts)
        flush(stdout)
    end
end
