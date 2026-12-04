# baselines_b1b2_paper.jl
#
# Two baselines from the maintenance literature (Plan-2, workstream B), built on the scheme of the two-step baseline
# (baseline_greedy_paper.jl): a rule chooses the set S of components to maintain, then the joint action that
# maintains S at least cost over the period is applied.
#
#   B1, corrective (make_policy_corrective_paper): S = the components that have lost capacity (first state with a
#       capacity loss or a worse one). No parameter.
#   B2, periodic / age-based (make_policy_periodic_paper): every component m has an interval T_m (in periods). S = the
#       failed components and the components whose age (periods since their last maintenance, 0 at the start of the
#       concession) has reached T_m. The age of a maintained component goes back to 0, whether it was maintained
#       preventively or after a failure (age replacement). T_m = T_total + 1 means corrective only.
#
# Offline optimization of the intervals, as step 1 of the two-step baseline: every component alone, without quota,
# with the same costs per period (not maintained in state n: Σ_τ π_τ ℓ_m(n), maintained: replacement cost +
# penalty before the start day + γ × penalty of the maintenance days + penalty after the repair in state 1, the
# maintained component making, with MAINTAINED_AS_STATE1, the transition of a component in state 1, as in the paper,
# and being new at the next period otherwise), the expected cost over the horizon of the simulation
# from the new state is computed exactly on the Markov chain (state, age) for every T_m ∈ {1, …, T_total + 1}, and the
# best T_m is kept. γ is then tuned by simulation like for the two-step baseline (tune_b2.jl).
#
# Step 2 (both baselines, as in make_policy_baseline_greedy_paper): if S does not fit in the technician capacity, the
# components are added by decreasing priority as long as the set fits. The penalty-free days are declared greedily
# (greedy_column), and among the schedules of S (start days on the grid) the one of least true cost of the period is
# applied.
#
# Requires instances.jl, fluid_lp_cg.jl, fluid_cg_paper.jl, fluid_enum_paper.jl and baseline_greedy_paper.jl.

using Printf

"Joint action of least true cost of the period that maintains the set S (BitVector) or, if S does not fit in the technician capacity, the largest subset taken in the order `order`."
function best_action_for_set(fd::FluidData, E, set_id, scheds_of, x::Vector{Int}, k::Vector{Int}, S::BitVector,
                             order::Vector{Int}; cyc::Int = 0)
    if !haskey(set_id, S)
        S = falses(fd.M)
        for m in order
            S[m] = true
            haskey(set_id, S) || (S[m] = false)
        end
    end
    best = nothing; best_cost = Inf
    for i in scheds_of[set_id[S]]
        col = greedy_column(fd, x, k, E.scheds[i]; cyc = cyc)
        c = baseline_period_cost(fd, x, col; cyc = cyc)
        c < best_cost - 1e-12 && (best = col; best_cost = c)
    end
    return best, best_cost
end

"Enumeration of the joint actions and, for every feasible set of maintained components, its schedules."
function set_enumeration(fd::FluidData)
    E = joint_action_enum(fd)
    set_id = Dict(s => i for (i, s) in enumerate(E.sets))
    scheds_of = [Int[] for _ in E.sets]
    for (i, si) in enumerate(E.sched_set); push!(scheds_of[si], i); end
    return E, set_id, scheds_of
end

"""
Policy (x, k, t_global) -> (Column, solve_time) of the corrective baseline B1: maintain the components that have lost
capacity, i.e. that are in the first state with a capacity loss or a worse one (the failed state for most components,
state 4 of 8 for the fans, state 2 of 3 for the pump systems). If they do not all fit in the technician capacity, by
decreasing capacity loss.
"""
function make_policy_corrective_paper(fd::FluidData; log_solve::Function = info -> nothing)
    E, set_id, scheds_of = set_enumeration(fd)
    function policy(x::Vector{Int}, k::Vector{Int}, t_global::Int)
        t_begin = time()
        t0_cyc = (t_global - 1) % N_PERIODS_PER_YEAR + 1
        cyc = SEASONAL ? t0_cyc : 0
        S = BitVector([capacity_loss(fd, m, x[m]) > 1e-12 for m in 1:fd.M])
        order = sort([m for m in 1:fd.M if S[m]]; by = m -> -capacity_loss(fd, m, x[m]))
        best, best_cost = best_action_for_set(fd, E, set_id, scheds_of, x, k, S, order; cyc = cyc)
        elapsed = time() - t_begin
        log_solve((key = (Tuple(x), Tuple(k), t0_cyc, 1), time = elapsed, lp_value = best_cost,
                   iterations = 0, n_columns = 0, converged = true, t_milp = 0.0, t_lp = 0.0))
        return best, elapsed
    end
    return policy
end

"""
    optimize_intervals_paper(fd; gamma = 1.0) -> (T, expected_costs)

For every component m alone, the interval T_m ∈ {1, …, T_total + 1} of the age-replacement policy (maintain when
failed or when the age reaches T_m, T_total + 1 = corrective only) of least expected cost over the horizon of the
simulation from the new state, with the costs of step 1 of the two-step baseline. Ties go to the largest T_m.
"""
function optimize_intervals_paper(fd::FluidData; gamma::Float64 = 1.0)
    0.0 <= gamma <= 1.0 || error("gamma must be in [0, 1], got $gamma")
    T_total = fd.inst.n_years * N_PERIODS_PER_YEAR
    F = FIRST_START_DAY
    Tbest = zeros(Int, fd.M); best_costs = zeros(fd.M)
    for m in 1:fd.M
        n = fd.n_states[m]; pen = fd.inst.poles[fd.pole_of[m]].daily_penalty
        ℓ(s) = capacity_loss(fd, m, s)
        cost_keep = [sum(pen) * ℓ(s) for s in 1:n]
        cost_maint = [rep_cost(fd, m, s) + MOBILIZATION_COST + gamma * sum(pen[F:(F + fd.d[m] - 1)]) +
                      baseline_failure_cost_maint(fd, m, s) for s in 1:n]
        best = Inf
        for Tm in (T_total + 1):-1:1   # from corrective only down, so that ties go to the largest interval
            v = zeros(n, T_total + 1); v[1, 1] = 1.0   # v[state, age + 1]
            total = 0.0
            for _ in 1:T_total
                w = zeros(n, T_total + 1)
                for a in 0:T_total, s in 1:n
                    p = v[s, a + 1]; p == 0.0 && continue
                    if s == n || a >= Tm
                        total += p * cost_maint[s]
                        # age 0 at the next period, state new or, with MAINTAINED_AS_STATE1 (paper), drawn from state 1
                        if MAINTAINED_AS_STATE1
                            for s2 in 1:n
                                q = fd.P[m][s2, 1]; q > 0 && (w[s2, 1] += p * q)
                            end
                        else
                            w[1, 1] += p
                        end
                    else
                        total += p * cost_keep[s]
                        a2 = min(a + 1, T_total)
                        for s2 in 1:n
                            q = fd.P[m][s2, s]; q > 0 && (w[s2, a2 + 1] += p * q)
                        end
                    end
                end
                v = w
            end
            if total < best - 1e-9
                best = total; Tbest[m] = Tm
            end
        end
        best_costs[m] = best
    end
    return Tbest, best_costs
end

"""
Policy (x, k, t_global) -> (Column, solve_time) of the periodic (age-based) baseline B2 with the intervals T
(optimize_intervals_paper(fd; gamma) if not given). The policy keeps the age of every component: it must be called
at every period of a scenario in order, t_global = 1 starting a new scenario (as simulate_scenario does).
"""
function make_policy_periodic_paper(fd::FluidData; log_solve::Function = info -> nothing, gamma::Float64 = 1.0,
                                    T::Union{Vector{Int},Nothing} = nothing)
    T = isnothing(T) ? optimize_intervals_paper(fd; gamma = gamma)[1] : T
    @printf("  periodic intervals T_m (periods, %d = corrective only), gamma = %.3f: %s\n",
            fd.inst.n_years * N_PERIODS_PER_YEAR + 1, gamma, string(T))
    E, set_id, scheds_of = set_enumeration(fd)
    age = zeros(Int, fd.M); last_t = Ref(0)
    function policy(x::Vector{Int}, k::Vector{Int}, t_global::Int)
        t_begin = time()
        if t_global == 1
            fill!(age, 0)
        else
            t_global == last_t[] + 1 || error("the periodic policy must be called at every period, in order")
        end
        last_t[] = t_global
        t0_cyc = (t_global - 1) % N_PERIODS_PER_YEAR + 1
        cyc = SEASONAL ? t0_cyc : 0
        failed = [x[m] == fd.n_states[m] for m in 1:fd.M]
        S = BitVector([failed[m] || age[m] >= T[m] for m in 1:fd.M])
        # priority: failed first, then the most overdue, then the largest capacity loss
        order = sort([m for m in 1:fd.M if S[m]]; by = m -> (!failed[m], -(age[m] - T[m]), -capacity_loss(fd, m, x[m])))
        best, best_cost = best_action_for_set(fd, E, set_id, scheds_of, x, k, S, order; cyc = cyc)
        for m in 1:fd.M
            age[m] = best.start[m] > 0 ? 0 : age[m] + 1
        end
        elapsed = time() - t_begin
        log_solve((key = (Tuple(x), Tuple(k), t0_cyc, 1), time = elapsed, lp_value = best_cost,
                   iterations = 0, n_columns = 0, converged = true, t_milp = 0.0, t_lp = 0.0))
        return best, elapsed
    end
    return policy
end
