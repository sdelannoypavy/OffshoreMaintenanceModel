# simulation.jl
#
# Monte Carlo simulation of a policy on an instance of instances.jl, over the whole concession.
# A policy is a function (x, k, t_global) -> (action::Column, solve_time), where
#   x  : flat vector of the degradation states of all the components (see FluidData),
#   k  : vector of the remaining quotas of free days of each pole,
#   t_global : index of the period (1..T),
#   solve_time : time (s) spent computing the action, 0 if it was read from the cache.
# There is no weather scenario: the only randomness is the degradation of the components.
# Trajectories use common random numbers (same seed for scenario s whatever the method).

using Printf, Statistics, Random

function append_csv(file::String, header::String, row::String)
    mkpath(dirname(file))
    (!isfile(file) || filesize(file) == 0) && open(io -> println(io, header), file, "w")
    open(io -> println(io, row), file, "a")
end

function sample_next(P::Matrix{Float64}, x::Int, u::Float64)
    cum = 0.0
    for xp in 1:size(P, 1)
        cum += P[xp, x]
        u <= cum && return xp
    end
    return x
end

"""
Simulate one period. `U[τ, m]` are uniform draws; only `U[1, m]` is used, since every
component that is not maintained transitions once per period, via P_period (no degradation
during the period, as in the MDP of the paper).
Returns (penalty, replacement cost, new states).
"""
function simulate_period(fd::FluidData, x::Vector{Int}, col::Column, U::Matrix{Float64}; cyc::Int = 0)
    inst = fd.inst; T = inst.T_period
    for m in 1:fd.M
        col.start[m] > 0 && @assert col.start[m] + fd.d[m] - 1 <= T "maintenance of $m does not end in the period"
    end

    if inst.simplified
        # No within-period degradation, and no separate "true" cost to track: the period
        # cost IS the additive fluid LP's own cost model, by definition (see
        # implemented_formulations.tex, "Simplified problem: no within-period transition") --
        # penalty + replacement below is exactly lp_approx_cost(fd, x, col) (fluid_lp_cg.jl),
        # split into its two reported pieces. A maintained component resets to the as-new
        # state; every other component only transitions once, via P_period, at the end of
        # the period (instead of once per day via P_daily) -- there is no day-by-day
        # pole_penalty accounting at all (in particular, no pre-repair exposure cost is
        # charged during the LEAD_MARGIN days before a maintained component's repair
        # actually starts: matching mode = 2's flat cc_m in the additive model exactly).
        # Seasonal production (SUMMER_PRODUCTION, instances.jl): the period penalty δ_m(x) of a component, proportional
        # to its capacity loss ℓ, becomes proportional to seasonal_loss(ℓ, cyc), and a day of shutdown costs
        # seasonal_loss(1, cyc) (column_penalty). Without seasonality, seasonal_loss(ℓ, cyc) = ℓ and nothing changes.
        seasonal_δ(m) = (ℓ = capacity_loss(fd, m, x[m]); ℓ > 0 ? fd.δ[m][x[m]] * seasonal_loss(ℓ, cyc) / ℓ : fd.δ[m][x[m]])
        penalty = sum((SEASONAL ? seasonal_δ(m) : fd.δ[m][x[m]]) for m in 1:fd.M) + column_penalty(fd, col; cyc = SEASONAL ? cyc : 0)
        replacement = sum(fd.cc[m] for m in 1:fd.M if col.start[m] > 0; init = 0.0)
        xnext = copy(x)
        for m in 1:fd.M
            if col.start[m] > 0
                xnext[m] = MAINTAINED_AS_STATE1 ?   # repaired: as new, or the transition of state 1 (instances.jl)
                    sample_next(inst.poles[fd.pole_of[m]].P_period[fd.comp_of[m]], 1, U[1, m]) : 1
            else
                P = inst.poles[fd.pole_of[m]].P_period[fd.comp_of[m]]
                xnext[m] = sample_next(P, x[m], U[1, m])
            end
        end
        return penalty, replacement, xnext
    end

    # Original instances: true cost Tc of the paper (Section 2.2), with no degradation during
    # the period (true_period_cost, fluid_lp_cg.jl). The declared penalty-free days exempt
    # every capacity loss, due to maintenance or to degradation. The transitions are those of
    # the MDP of the paper: a maintained component returns to the new state, every other
    # component transitions once, via P_period, at the end of the period.
    penalty, replacement = true_period_cost(fd, x, col; cyc = cyc)
    xnext = copy(x)
    for m in 1:fd.M
        if col.start[m] > 0
            # repaired: as new, or (MAINTAINED_AS_STATE1, instances.jl) the transition of a component in state 1
            xnext[m] = MAINTAINED_AS_STATE1 ?
                sample_next(inst.poles[fd.pole_of[m]].P_period[fd.comp_of[m]], 1, U[1, m]) : 1
        else
            P = inst.poles[fd.pole_of[m]].P_period[fd.comp_of[m]]
            xnext[m] = sample_next(P, x[m], U[1, m])
        end
    end
    return penalty, replacement, xnext
end

"""
Sanity check of the action: the total daily technician demand never exceeds R, the number of
declared penalty-free days of every pole does not exceed its remaining quota, and no day of the
lead time (days 1..LEAD_MARGIN) is declared penalty-free.
"""
function check_action(fd::FluidData, col::Column, k::Vector{Int})
    inst = fd.inst
    for τ in 1:inst.T_period
        demand = sum(fd.rho[m] for m in 1:fd.M
                     if col.start[m] > 0 && col.start[m] <= τ <= col.start[m] + fd.d[m] - 1; init = 0.0)
        demand <= inst.R + 1e-9 || error("technician capacity exceeded on day $τ")
        if SEQUENTIAL_POLE   # at most one component of a pole under repair on every day (instances.jl)
            for p in 1:inst.n_poles
                count(m -> col.start[m] > 0 && col.start[m] <= τ <= col.start[m] + fd.d[m] - 1, fd.comps_of_pole[p]) <= 1 ||
                    error("two components of pole $p under repair on day $τ")
            end
        end
    end
    for p in 1:inst.n_poles
        length(col.free_days[p]) <= k[p] || error("quota exceeded on pole $p")
        all(is_declarable_day, col.free_days[p]) || error("a day of the lead time is declared penalty-free on pole $p")
    end
end

"""
Simulate scenario `scen` over the whole concession. Writes one row per period in `periods_file`.
Returns a named tuple with the costs and the time spent computing new actions.

`lp_cost`, if given, is a function `(x, col) -> Float64` returning the LP's own additive
approximation of the period cost at the realised pre-period state `x` and chosen column
`col` (see `lp_approx_cost` in fluid_lp_cg.jl) -- i.e. the cost model actually optimised by
the method that produced `policy` (order-1 for fluid_cg/compact/lift_project, order-2 for
fluid_cg_order2), evaluated on the SAME simulated trajectory as the true cost. This lets
the model gap between the two cost functions (Appendix C.4 of the paper) be read directly
off the results files, scenario by scenario, without a separate re-simulation.
"""
function simulate_scenario(fd::FluidData, policy::Function, scen::Int;
                           method::String, instance::String, periods_file::Union{String,Nothing},
                           lp_cost::Union{Function,Nothing} = nothing,
                           seed_base::Int = 1000)
    inst = fd.inst
    T_total = inst.n_years * N_PERIODS_PER_YEAR
    rng = MersenneTwister(seed_base + scen)
    U = rand(rng, T_total, inst.T_period, fd.M)

    x = ones(Int, fd.M)
    k = copy(fd.K0)
    penalty_total = 0.0; replacement_total = 0.0; lp_cost_total = 0.0
    n_maint = 0; solve_time = 0.0; n_solves = 0

    for t in 1:T_total
        (t - 1) % QUOTA_CYCLE == 0 && (k = copy(fd.K0))   # reset of the quota (every year by default, QUOTA_RENEWAL_YEARS)
        col, dt = policy(x, k, t)
        check_action(fd, col, k)
        dt > 0 && (solve_time += dt; n_solves += 1)

        lp_c = isnothing(lp_cost) ? 0.0 : lp_cost(x, col)
        lp_cost_total += lp_c

        penalty, replacement, x_next = simulate_period(fd, x, col, U[t, :, :]; cyc = (t - 1) % N_PERIODS_PER_YEAR + 1)
        penalty_total += penalty; replacement_total += replacement
        n_maint += count(>(0), col.start)

        if !isnothing(periods_file)
            append_csv(periods_file,
                "method,instance,scenario,period,states,quota,maintained,start_days,n_free_days,penalty,replacement_cost,lp_cost,solve_time",
                @sprintf("%s,%s,%d,%d,%s,%s,%s,%s,%s,%.4f,%.4f,%.4f,%.4f", method, instance, scen, t,
                    join(x, "-"), join(k, "-"),
                    join([m for m in 1:fd.M if col.start[m] > 0], "-"),
                    join([col.start[m] for m in 1:fd.M if col.start[m] > 0], "-"),
                    join(length.(col.free_days), "-"), penalty, replacement, lp_c, dt))
        end

        k = k .- length.(col.free_days)
        x = x_next
    end
    return (total = penalty_total + replacement_total, penalty = penalty_total,
            replacement = replacement_total, lp_cost = lp_cost_total,
            n_maintenances = n_maint, solve_time = solve_time, n_solves = n_solves)
end

"Conditional value at risk: mean of the worst (1 − α) fraction of the costs."
function cvar(costs::Vector{Float64}, α::Float64 = 0.95)
    sorted = sort(costs; rev = true)
    return mean(sorted[1:max(1, ceil(Int, (1 - α) * length(costs)))])
end
