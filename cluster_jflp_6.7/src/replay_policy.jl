# replay_policy.jl
#
# Computing time of the decisions of a simulation of fluid_cg, replayed in the same order with other settings, to
# measure the effect of the pools of columns and of the pricing method.
#
#   julia --project=. src/replay_policy.jl <instance> <policy file> <n> <out.csv>
#
# - The first <n> decisions of <policy file> (<prefix>_policy.csv of a chunk of sim_range.jl, one row per decision in
#   the order in which they were computed) are solved again, in the same order, in one process.
# - Settings (environment variables):
#     POOL=1 (default): pools of columns as in the simulations (make_policy_fluid_cg_paper), bounded by
#                       COLUMN_POOL_MAX if set, unbounded otherwise
#     POOL=0          : every decision solved from scratch (no pool)
#     PRICING=dp|milp|auto (default auto, i.e. dp for the Joint fluid LP)
# - One row per decision in out.csv: total time, pricing time, LP time, LP value, and the LP value and time of the
#   simulation (from the policy file), to check that the LP value is unchanged. An interrupted run starts again.

const D = @__DIR__
include(joinpath(D, "instances.jl")); include(joinpath(D, "fluid_lp_cg.jl")); include(joinpath(D, "fluid_cg_paper.jl"))
using Printf, Statistics
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

instance, policy_file, n, out = ARGS[1], ARGS[2], parse(Int, ARGS[3]), ARGS[4]
const POOL = get(ENV, "POOL", "1") != "0"
const PRICING = Symbol(get(ENV, "PRICING", "auto"))
fd = build_fluid_data(Dict(i.name => i for i in instances)[instance])
T_total = fd.inst.n_years * N_PERIODS_PER_YEAR

# decisions of the simulation, in the order of the policy file: (x, k, t0_cyc, H, time, LP value)
decisions = Tuple{Vector{Int},Vector{Int},Int,Int,Float64,Float64}[]
for l in readlines(policy_file)[2:end]
    r = split(l, ",")
    length(r) == 8 || continue
    push!(decisions, (parse.(Int, split(r[1], "-")), parse.(Int, split(r[2], "-")), parse(Int, r[3]), parse(Int, r[4]),
                      parse(Float64, r[7]), parse(Float64, r[8])))
    length(decisions) == n && break
end
@printf("%s: %d decisions of %s, POOL=%s COLUMN_POOL_MAX=%s PRICING=%s\n", instance, length(decisions), policy_file,
        POOL, string(COLUMN_POOL_MAX), PRICING); flush(stdout)

# a global period with this position in the quota cycle and this horizon (the policy only uses t0_cyc and H_eff)
function t_global_of(t0, H)
    H == min(H, T_total - t0 + 1) && return t0
    t = T_total - H + 1
    @assert (t - 1) % QUOTA_CYCLE + 1 == t0
    return t
end

last_info = Ref{Any}(nothing)
policy = make_policy_fluid_cg_paper(fd; H = parse(Int, get(ENV, "FLUID_H", "6")), pricing = PRICING,
                                    log_solve = info -> (last_info[] = info))

open(io -> println(io, "i,t0_cyc,horizon,time,t_pricing,t_lp,lp_value,sim_time,sim_lp_value"), out, "w")
for (i, (x, k, t0, H, sim_t, sim_v)) in enumerate(decisions)
    if POOL
        policy(x, k, t_global_of(t0, H))
        info = last_info[]
        t, tp, tl, v = info.time, info.t_milp, info.t_lp, info.lp_value
    else
        _, info = solve_fluid_cg_paper(fd, x, k, t0, H; pricing = PRICING)
        t, tp, tl, v = info.time, info.t_pricing, info.t_master, info.lp_value
    end
    open(io -> @printf(io, "%d,%d,%d,%.4f,%.4f,%.4f,%.8g,%.4f,%.8g\n", i, t0, H, t, tp, tl, v, sim_t, sim_v), out, "a")
    @printf("decision %d/%d: %.1f s (pricing %.1f, LP %.1f), LP %.6g (simulation %.1f s, LP %.6g)\n",
            i, length(decisions), t, tp, tl, v, sim_t, sim_v); flush(stdout)
end

rows = [split(l, ",") for l in readlines(out)[2:end]]
col(j) = [parse(Float64, r[j]) for r in rows]
rel = abs.(col(7) .- col(9)) ./ max.(abs.(col(9)), 1e-9)
@printf("\nmean over %d decisions: %.2f s (pricing %.2f, LP %.2f), simulation %.2f s; max relative LP gap %.2e\n",
        length(rows), mean(col(4)), mean(col(5)), mean(col(6)), mean(col(8)), maximum(rel))
