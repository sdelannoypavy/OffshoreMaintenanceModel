# time_compare.jl
#
# Fair comparison of the computing time of a decision of DLP by enumeration of the joint actions (fluid_enum) and by
# column generation (fluid_cg), on a sample of states visited by the simulations.
#
#   julia --project=. src/time_compare.jl <instance> <n_states> <results folder> <out.csv> [methods]
#
# - The states are drawn at random (seed 2026) among the distinct decisions stored in the policy files
#   <results folder>/<instance>_*_policy.csv of the simulations: (states, quotas, position in the year, horizon).
# - Every state is solved from scratch by every method (no pool of columns), one method after the other, in the same
#   process, with the Gurobi threads given by GUROBI_THREADS. Run it alone on the machine, or with the same load for
#   every method, so that the times are comparable.
# - methods: comma-separated, default "fluid_enum,fluid_cg". The order of the methods alternates from one state to
#   the next, so that a drift of the machine load does not favor one of them.
# - One row per (state, method) in out.csv: total time, time of the pricing problems, time of the LP solves, the rest
#   being the construction of the models, value of the LP and decision. An interrupted run resumes.

const D = @__DIR__
include(joinpath(D, "instances.jl")); include(joinpath(D, "fluid_lp_cg.jl"))
include(joinpath(D, "fluid_cg_paper.jl")); include(joinpath(D, "fluid_enum_paper.jl"))
using Printf, Random, Statistics
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

instance, n_states, folder, out = ARGS[1], parse(Int, ARGS[2]), ARGS[3], ARGS[4]
methods = length(ARGS) >= 5 ? String.(split(ARGS[5], ",")) : ["fluid_enum", "fluid_cg"]
fd = build_fluid_data(Dict(i.name => i for i in instances)[instance])

# distinct decisions of the simulations, in a fixed order, then a random sample
keys_all = Set{Tuple{Vector{Int},Vector{Int},Int,Int}}()
for f in sort(readdir(folder))
    occursin(Regex("^" * instance * raw"_\w+_\d+_policy\.csv$"), f) || continue
    for l in eachline(joinpath(folder, f))
        r = split(l, ",")
        (length(r) == 8 && r[1] != "state") || continue
        push!(keys_all, (parse.(Int, split(r[1], "-")), parse.(Int, split(r[2], "-")), parse(Int, r[3]), parse(Int, r[4])))
    end
end
keys_sorted = sort(collect(keys_all))
isempty(keys_sorted) && error("no decision found in $folder for $instance")
sample = keys_sorted[randperm(MersenneTwister(2026), length(keys_sorted))[1:min(n_states, length(keys_sorted))]]
@printf("%s: %d distinct decisions in the simulations, %d sampled, methods %s\n", instance, length(keys_sorted),
        length(sample), join(methods, ", ")); flush(stdout)

function solve(method, x, k, t0, H)
    if method == "fluid_enum"
        col, info = solve_fluid_enum_paper(fd, x, k, t0, H)
        return col, info.time, 0.0, info.t_solve, info.lp_value
    elseif method == "fluid_cg"
        col, info = solve_fluid_cg_paper(fd, x, k, t0, H)
        return col, info.time, info.t_pricing, info.t_master, info.lp_value
    elseif method == "fluid_cg_milp"   # same column generation, pricing by MILP instead of dynamic programming
        col, info = solve_fluid_cg_paper(fd, x, k, t0, H; pricing = :milp)
        return col, info.time, info.t_pricing, info.t_master, info.lp_value
    else
        error("unknown method $method")
    end
end

# Methods stopped by the watchdog of run_timing.sh (a decision over the time limit): <out>.stopped, one line
# "method,state" per method. <out>.solving holds "state,method" while a decision is being solved (state 0 = warm-up),
# so that the watchdog knows which method to stop.
stopped_file = out * ".stopped"; solving_file = out * ".solving"
stopped = Dict{String,Int}()
isfile(stopped_file) && for l in eachline(stopped_file)
    c = split(strip(l), ","); length(c) == 2 && (stopped[c[1]] = parse(Int, c[2]))
end
active = [m for m in methods if !haskey(stopped, m)]
isempty(stopped) || println("stopped methods (a decision over the time limit): ", join(["$m at state $i" for (m, i) in stopped], ", "))
function timed_solve(i, m, x, k, t0, H)
    write(solving_file, "$i,$m")
    r = solve(m, x, k, t0, H)
    rm(solving_file; force = true)
    return r
end

# warm-up (compilation), not recorded
let (x, k, t0, H) = sample[1]
    for m in active; timed_solve(0, m, x, k, t0, H); end
end

done = Set{Tuple{Int,String}}()
isfile(out) && for l in readlines(out)[2:end]
    c = split(l, ","); push!(done, (parse(Int, c[2]), c[3]))
end
isfile(out) || open(io -> println(io, "instance,i,method,time,t_pricing,t_lp,lp_value,start,n_free_days"), out, "w")
for (i, (x, k, t0, H)) in enumerate(sample)
    order = isodd(i) ? active : reverse(active)
    for m in order
        (i, m) in done && continue
        col, t, tp, tl, v = timed_solve(i, m, x, k, t0, H)
        open(io -> @printf(io, "%s,%d,%s,%.4f,%.4f,%.4f,%.8f,%s,%s\n", instance, i, m, t, tp, tl, v,
                           join(col.start, "-"), join(length.(col.free_days), "-")), out, "a")
        @printf("state %d/%d %s %.2f s LP %.6f\n", i, length(sample), m, t, v); flush(stdout)
    end
end

# summary
rows = [split(l, ",") for l in readlines(out)[2:end]]
println("\nmethod: decisions, mean time (s) ± standard error, split build / pricing / LP")
for (m, i) in stopped
    @printf("%s: STOPPED, a decision took more than the time limit (state %d%s)\n", m, i, i == 0 ? ", warm-up on state 1" : "")
end
for m in methods
    r = [x for x in rows if x[3] == m]
    isempty(r) && continue
    t = parse.(Float64, getindex.(r, 4)); tp = sum(parse.(Float64, getindex.(r, 5))); tl = sum(parse.(Float64, getindex.(r, 6)))
    T = sum(t)
    @printf("%s: %d, %.4f ± %.4f s, %.0f / %.0f / %.0f %%\n", m, length(t), mean(t), std(t) / sqrt(length(t)),
            100 * (T - tp - tl) / T, 100 * tp / T, 100 * tl / T)
end
if length(methods) == 2
    v = Dict((parse(Int, x[2]), x[3]) => (parse(Float64, x[7]), x[8], x[9]) for x in rows)
    both = [i for i in 1:length(sample) if haskey(v, (i, methods[1])) && haskey(v, (i, methods[2]))]
    same_lp = count(i -> abs(v[(i, methods[1])][1] - v[(i, methods[2])][1]) <= 1e-4 * max(1, abs(v[(i, methods[1])][1])), both)
    same_dec = count(i -> v[(i, methods[1])][2:3] == v[(i, methods[2])][2:3], both)
    @printf("states solved by both methods: %d, same LP value (rel. 1e-4): %d, same decision: %d\n",
            length(both), same_lp, same_dec)
end
println("done")
