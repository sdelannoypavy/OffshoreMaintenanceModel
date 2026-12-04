# summarize_baselines.jl
#
# Columns of the simplified-model table of paperv2.tex for one method: mean cost, standard deviation (n − 1),
# CVaR_0.95 (mean of the 5 % worst scenarios), share of grouped maintenances (grouped_maintenance_share.jl
# definition) and mean time per decision, over the complete scenarios (120 periods) of the chunks
# <folder>/<instance>_<method>_*_periods.csv and _solves.csv. Usage:
#
#   julia --project=. paper_experiment/summarize_baselines.jl <folder> <instance> <method>

include(joinpath(@__DIR__, "instances.jl")); include(joinpath(@__DIR__, "fluid_lp_cg.jl"))
include(joinpath(@__DIR__, "simulation.jl"))
using Printf, Statistics

folder, instance, method = ARGS
fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
files(suffix) = [joinpath(folder, f) for f in readdir(folder)
                 if occursin(Regex("^" * instance * "_" * method * raw"_\d+" * suffix * "\$"), f)]
cost = Dict{Int,Float64}(); n = Dict{Int,Int}(); n_ev = 0; n_gr = 0
rows = String[]
for f in files("_periods.csv"), l in eachline(f)
    startswith(l, "method") && continue
    c = split(l, ","); s = parse(Int, c[3])
    cost[s] = get(cost, s, 0.0) + parse(Float64, c[10]) + parse(Float64, c[11]); n[s] = get(n, s, 0) + 1
    push!(rows, l)
end
done = Set(s for (s, k) in n if k == 120)
for l in rows
    c = split(l, ","); parse(Int, c[3]) in done || continue
    isempty(c[7]) && continue
    ms = parse.(Int, split(c[7], "-")); st = parse.(Int, split(c[8], "-"))
    global n_ev += length(ms)
    for i in eachindex(ms)
        a, b = st[i], st[i] + fd.d[ms[i]] - 1
        any(j != i && st[j] <= b && st[j] + fd.d[ms[j]] - 1 >= a for j in eachindex(ms)) && (global n_gr += 1)
    end
end
costs = [cost[s] for s in sort(collect(done))]
times = Float64[]; t_milp = 0.0; t_lp = 0.0
for f in files("_solves.csv"), l in eachline(f)
    startswith(l, "t0_cyc") && continue
    c = split(l, ",")
    push!(times, parse(Float64, c[3]))
    length(c) >= 5 && (global t_milp += parse(Float64, c[4]); global t_lp += parse(Float64, c[5]))
end
# split of the time of a decision: pricing MILPs (or DP), LP solves, and the rest (building the models)
if !isempty(times)
    T = sum(times)
    @printf("split: build %.0f %%, MILP %.0f %%, LP %.0f %%\n", 100 * (T - t_milp - t_lp) / T, 100 * t_milp / T, 100 * t_lp / T)
end
@printf("%s %s: %d scenarios, mean %.2f, std %.2f, CVaR %.2f, grouped %.1f %%, time %.4f s (%d decisions), se %.2f\n",
        instance, method, length(costs), mean(costs), std(costs), cvar(costs), 100 * n_gr / n_ev,
        isempty(times) ? NaN : mean(times), length(times), std(costs) / sqrt(length(costs)))
