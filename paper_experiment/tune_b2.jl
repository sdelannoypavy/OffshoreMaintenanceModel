# tune_b2.jl
#
# Tunes γ of the periodic baseline B2 (baselines_b1b2_paper.jl), as tune_gamma.jl does for the two-step baseline:
# γ only acts through the intervals T of the offline step, which change at finitely many values of γ. A grid of
# γ ∈ [0, 1] is scanned, the distinct interval vectors are kept, each is simulated on the same scenarios
# 1..n_scenarios (common random numbers), and the best one gives the recommended γ (middle of its range of γ, on the
# log scale for γ > 0). Usage:
#
#   FIRST_START_DAY=16 QUOTA_STEP=15 julia --project=. paper_experiment/tune_b2.jl <instance> [n_scenarios] [out.csv]
#   (COORD_SEARCH=1 to refine the best vector by a coordinate search by simulation, not used in the paper)

const D = @__DIR__
include(joinpath(D, "instances.jl")); include(joinpath(D, "fluid_lp_cg.jl"))
include(joinpath(D, "fluid_cg_paper.jl")); include(joinpath(D, "fluid_enum_paper.jl"))
include(joinpath(D, "baseline_greedy_paper.jl")); include(joinpath(D, "baselines_b1b2_paper.jl"))
include(joinpath(D, "simulation.jl"))
using Printf, Statistics

instance = ARGS[1]
n_scen = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 200
out = length(ARGS) >= 3 ? ARGS[3] : nothing
fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))

gammas = vcat(0.0, exp.(range(log(0.01), log(1.0); length = 100)))
groups = Dict{Vector{Int},Vector{Float64}}()
# the intervals of a component do not depend on its pole: optimize on the first pole and copy
M1 = count(==(1), fd.pole_of)
for g in gammas
    T, _ = optimize_intervals_paper(fd; gamma = g)
    push!(get!(groups, T, Float64[]), g)
end
@printf("%s: %d distinct interval vectors for γ in [0, 1]\n", instance, length(groups)); flush(stdout)

results = NamedTuple[]
for (T, gs) in sort(collect(groups); by = kv -> minimum(kv[2]))
    policy = redirect_stdout(() -> make_policy_periodic_paper(fd; T = T, gamma = gs[1]), devnull)
    costs = [simulate_scenario(fd, policy, s; method = "periodic", instance = instance, periods_file = nothing).total
             for s in 1:n_scen]
    push!(results, (T = T, gmin = minimum(gs), gmax = maximum(gs), mean = mean(costs), se = std(costs) / sqrt(n_scen)))
    @printf("γ in [%.3f, %.3f]  T = %s  mean cost %.4f (se %.4f)\n", minimum(gs), maximum(gs), string(T[1:M1]),
            results[end].mean, results[end].se)
    flush(stdout)
end
best = results[argmin([r.mean for r in results])]
γ_best = best.gmin == 0.0 ? best.gmax / 2 : sqrt(best.gmin * best.gmax)
@printf("\n%s best: T = %s, γ in [%.3f, %.3f], recommended γ = %.4f, mean cost %.4f (se %.4f)\n",
        instance, string(best.T[1:M1]), best.gmin, best.gmax, γ_best, best.mean, best.se)
isnothing(out) || open(io -> println(io, "$instance,$γ_best,$(best.mean),$(best.se)"), out, "a")

# The paper tunes the intervals as the thresholds of 2SB (γ scan above) and stops here. Optional coordinate search by
# simulation (COORD_SEARCH=1), from the best vector of the γ scan: for every component type (the poles share their
# intervals), every interval of the grid is tried, the best is kept, and the sweep is repeated until no change. Same
# scenarios 1..n_scenarios.
get(ENV, "COORD_SEARCH", "0") == "1" || exit()
grid = vcat(1:12, [15, 18, 24, 30, 36, 48, 60, 90, 121])
expand(Tc) = [Tc[(m - 1) % M1 + 1] for m in 1:fd.M]
function sim_mean(Tc)
    policy = redirect_stdout(() -> make_policy_periodic_paper(fd; T = expand(Tc)), devnull)
    mean(simulate_scenario(fd, policy, s; method = "periodic", instance = instance, periods_file = nothing).total
         for s in 1:n_scen)
end
Tc = best.T[1:M1]; cur = sim_mean(Tc)
changed = true
while changed
    global changed = false
    for c in 1:M1, v in grid
        v == Tc[c] && continue
        T2 = copy(Tc); T2[c] = v
        val = sim_mean(T2)
        if val < cur - 1e-9
            global cur = val; global Tc = T2; global changed = true
            @printf("  component %d -> T = %d, mean cost %.4f\n", c, v, cur); flush(stdout)
        end
    end
end
@printf("\n%s coordinate search: T = %s, mean cost %.4f\n", instance, string(Tc), cur)
isnothing(out) || open(io -> println(io, "$instance,coord,$(join(Tc, "-")),$cur"), out, "a")
