# baseline_greedy_paper.jl
#
# Two-step heuristic on the model of paper.tex (true cost Tc, quota of penalty-free days):
#
#   Offline, component by component, ignoring the quotas: for every component m alone, the
#     threshold θ_m ("maintain iff n_m ≥ θ_m") of least expected cost over the horizon of the
#     simulation, starting new. Cost of a period for m alone, with the true cost of the paper
#     restricted to m (no free day):
#       not maintained in state n: Σ_τ π_τ ℓ_m(n),
#       maintained in state n, starting on the earliest day F = FIRST_START_DAY = L + 1:
#         Rc_m + mobilization cost + γ Σ_{τ ∈ repair} π_τ + Σ_{τ ∉ repair} π_τ ℓ_m(n), i.e. the local cost
#         c̃_m((n,0),(1,0)) of the paper plus γ times the cost of the maintenance days, in both models
#         (baseline_failure_cost_maint). Before 2026-12-04, the full model used
#         Σ_{τ < F} π_τ ℓ_m(n) + Σ_{τ after repair} π_τ ℓ_m(1) instead of the last term. The step 2 minimizes the cost of the
#         simulated model (baseline_period_cost). A maintained component makes, with MAINTAINED_AS_STATE1, the
#         transition of a component in state 1.
#     γ ∈ [0, 1] (paragraph "Two-step baseline" of paper.tex) is the fraction of the penalty of the
#     maintenance days charged to m alone: several components are usually maintained together and
#     share the same maintenance days. γ = 1 charges them all to m.
#   Online: the components to maintain are S = {m : x_m ≥ θ_m} (if S does not fit in the
#     technician capacity, the components are added by decreasing priority x_m − θ_m, then
#     ℓ_m(x_m), as long as the set still fits). The penalty-free days are then given greedily so
#     as not to pay penalties, as far as the remaining quota allows: on every pole, the κ days of
#     largest loss π_τ Cl^s_τ are declared free, κ being the smallest multiple of QUOTA_STEP that
#     covers every day with a positive loss, capped by the remaining quota k (largest multiple of
#     QUOTA_STEP ≤ k). Among the schedules of S, the one of least true cost with these free days
#     is applied.
#
# Uses the enumeration of the schedules of fluid_enum_paper.jl (requires fluid_lp_cg.jl,
# fluid_cg_paper.jl and fluid_enum_paper.jl).

using Printf

"""
Penalty of the capacity loss of component m, maintained in state n, in step 1 of the baselines: the failure cost of
the local cost of the paper (eq:intro-failure-cost) without quota, c̃_m((n,0),(1,0)) − c^rep_m = (60 − d_m) ℓ_m(n),
i.e. the penalty of ℓ_m(n) on the days of the period outside the repair (starting on day F = FIRST_START_DAY), in
both models.
"""
function baseline_failure_cost_maint(fd::FluidData, m::Int, n::Int)
    F = FIRST_START_DAY; pen = fd.inst.poles[fd.pole_of[m]].daily_penalty
    return (sum(pen) - sum(pen[F:(F + fd.d[m] - 1)])) * capacity_loss(fd, m, n)
end

"""
Cost of a period minimized by step 2 of the baselines: the cost of the simulated model, i.e. the cost of the
simplified model (lp_approx_cost, equal to the cost of simulate_period's simplified branch) on the simplified
instances, and the true cost otherwise.
"""
function baseline_period_cost(fd::FluidData, x::Vector{Int}, col::Column; cyc::Int = 0)
    if fd.inst.simplified
        SEASONAL && error("baseline_period_cost: seasonal production not supported on the simplified instances")
        return lp_approx_cost(fd, x, col)
    end
    return sum(true_period_cost(fd, x, col; cyc = cyc))
end

"""
    optimize_thresholds_paper(fd; gamma = 1.0)

For every component m alone, the threshold θ_m ∈ {1, …, n_m + 1} (n_m + 1: never maintain) of
least expected cost over the horizon of the simulation, starting in state 1, without quota, with
the fraction `gamma` of the penalty of the maintenance days charged to m.
Returns `(θ, expected_costs)`; ties go to the smallest θ.
"""
function optimize_thresholds_paper(fd::FluidData; gamma::Float64 = 1.0)
    0.0 <= gamma <= 1.0 || error("gamma must be in [0, 1], got $gamma")
    T_total = fd.inst.n_years * N_PERIODS_PER_YEAR
    F = FIRST_START_DAY
    θ = zeros(Int, fd.M); best_costs = zeros(fd.M)
    for m in 1:fd.M
        n = fd.n_states[m]; pen = fd.inst.poles[fd.pole_of[m]].daily_penalty
        ℓ(s) = capacity_loss(fd, m, s)
        cost_keep = [sum(pen) * ℓ(s) for s in 1:n]
        cost_maint = [rep_cost(fd, m, s) + MOBILIZATION_COST + gamma * sum(pen[F:(F + fd.d[m] - 1)]) +
                      baseline_failure_cost_maint(fd, m, s) for s in 1:n]
        best = Inf
        for θm in 1:(n + 1)
            Q = zeros(n, n); c = zeros(n)   # Q[to, from]
            for s in 1:n
                if s >= θm
                    # maintained: new, or, with MAINTAINED_AS_STATE1 (paper), the transition of a component in state 1
                    MAINTAINED_AS_STATE1 ? (Q[:, s] = fd.P[m][:, 1]) : (Q[1, s] = 1.0)
                    c[s] = cost_maint[s]
                else
                    Q[:, s] = fd.P[m][:, s]; c[s] = cost_keep[s]
                end
            end
            v = zeros(n); v[1] = 1.0; total = 0.0
            for _ in 1:T_total
                total += sum(v .* c); v = Q * v
            end
            if total < best - 1e-9
                best = total; θ[m] = θm
            end
        end
        best_costs[m] = best
    end
    return θ, best_costs
end

"Greedy free days of pole p: the κ declarable days of largest loss w, κ the smallest multiple of QUOTA_STEP covering the declarable days of positive loss, capped by k."
function greedy_free_days(w::Vector{Float64}, k::Int)
    n_pos = count(>(1e-12), w[declarable_days(length(w))])
    κ = min(QUOTA_STEP * cld(n_pos, QUOTA_STEP), QUOTA_STEP * div(k, QUOTA_STEP))
    return best_free_days(w, κ)
end

"Greedy free days of every pole for the schedule `start` in the state (x, k), and the resulting joint action."
function greedy_column(fd::FluidData, x::Vector{Int}, k::Vector{Int}, start::Vector{Int}; cyc::Int = 0)
    return Column(copy(start), [greedy_free_days(loss_weights(fd, x, start, p; cyc = cyc), k[p]) for p in 1:fd.inst.n_poles])
end

"""
Schedules of the sets of maintained components, enumerated on demand and kept in memory: for a set S (BitVector),
the admissible schedules (as in enumerate_schedules of fluid_enum_paper.jl) that maintain exactly the components of
S, in the same order as in enumerate_schedules. S fits in the technician capacity iff this list is not empty. This
replaces the enumeration of all the joint actions (joint_action_enum), whose size grows exponentially with the
number of substations and which cannot be built beyond one substation.
"""
struct SetSchedules
    fd::FluidData
    cache::Dict{BitVector,Vector{Vector{Int}}}
end
SetSchedules(fd::FluidData) = SetSchedules(fd, Dict{BitVector,Vector{Vector{Int}}}())

function schedules_of_set(SS::SetSchedules, S::BitVector)
    haskey(SS.cache, S) && return SS.cache[S]
    fd = SS.fd; inst = fd.inst; T = inst.T_period
    ms = findall(S)
    scheds = Vector{Vector{Int}}()
    load = zeros(T); cur = zeros(Int, fd.M); busy = zeros(Int, inst.n_poles, T)
    function rec(i)
        if i > length(ms)
            push!(scheds, copy(cur)); return
        end
        m = ms[i]; p = fd.pole_of[m]
        for s in FIRST_START_DAY:QUOTA_STEP:(T - fd.d[m] + 1 - inst.margin)
            days = s:(s + fd.d[m] - 1)
            all(load[τ] + fd.rho[m] <= inst.R + 1e-9 for τ in days) || continue
            SEQUENTIAL_POLE && any(busy[p, τ] > 0 for τ in days) && continue
            load[days] .+= fd.rho[m]; busy[p, days] .+= 1; cur[m] = s
            rec(i + 1)
            load[days] .-= fd.rho[m]; busy[p, days] .-= 1; cur[m] = 0
        end
    end
    rec(1)
    SS.cache[copy(S)] = scheds
    return scheds
end

fits(SS::SetSchedules, S::BitVector) = !isempty(schedules_of_set(SS, S))

"""
Policy (x, k, t_global) -> (Column, solve_time) of the greedy two-step heuristic. The thresholds
are optimised once, at construction.
"""
function make_policy_baseline_greedy_paper(fd::FluidData; log_solve::Function = info -> nothing,
                                           gamma::Float64 = 1.0)
    θ, _ = optimize_thresholds_paper(fd; gamma = gamma)
    @printf("  baseline_greedy thresholds θ_m (maintain iff state >= θ_m), gamma = %.2f: %s\n", gamma, string(θ))
    SS = SetSchedules(fd)

    function policy(x::Vector{Int}, k::Vector{Int}, t_global::Int)
        t_begin = time()
        t0_cyc = (t_global - 1) % N_PERIODS_PER_YEAR + 1
        cyc = SEASONAL ? t0_cyc : 0   # seasonal production (instances.jl): cost of the period of the year
        S = BitVector([x[m] >= θ[m] for m in 1:fd.M])
        if !fits(SS, S)   # S does not fit in the technician capacity: priority order
            order = sort([m for m in 1:fd.M if S[m]]; by = m -> (-(x[m] - θ[m]), -capacity_loss(fd, m, x[m])))
            S = falses(fd.M)
            for m in order
                S[m] = true
                fits(SS, S) || (S[m] = false)
            end
        end
        best = nothing; best_cost = Inf
        for sched in schedules_of_set(SS, S)
            col = greedy_column(fd, x, k, sched; cyc = cyc)
            c = baseline_period_cost(fd, x, col; cyc = cyc)
            c < best_cost - 1e-12 && (best = col; best_cost = c)
        end
        elapsed = time() - t_begin
        log_solve((key = (Tuple(x), Tuple(k), t0_cyc, 1), time = elapsed, lp_value = best_cost,
                   iterations = 0, n_columns = 0, converged = true, t_milp = 0.0, t_lp = 0.0))
        return best, elapsed
    end
    return policy
end
