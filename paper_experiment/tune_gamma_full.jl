# tune_gamma_full.jl
#
# Tunes γ of the two-step baseline on the full model (baseline_greedy_paper.jl): the fraction of the
# cost of the maintenance days charged to a component alone in step 1 (paragraph "Two-step baseline"
# of paper.tex). Usage:
#
#   QUOTA_STEP=15 julia --project=. paper_experiment/tune_gamma_full.jl <instance> [n_scenarios] [out.csv]
#
# γ only acts through the thresholds θ of step 1, which change at finitely many values of γ: a fine grid
# of γ ∈ [0, 1] is scanned, the distinct threshold vectors are kept, and each of them is simulated on the
# same scenarios 1..n_scenarios (200 by default, common random numbers). The best one gives the
# recommended γ, in the middle of the range of γ that produces it (on the log scale for γ > 0).

const D = @__DIR__
include(joinpath(D, "instances.jl")); include(joinpath(D, "fluid_lp_cg.jl"))
include(joinpath(D, "fluid_cg_paper.jl")); include(joinpath(D, "fluid_enum_paper.jl"))
include(joinpath(D, "baseline_greedy_paper.jl")); include(joinpath(D, "simulation.jl"))
using Printf, Statistics

instance = ARGS[1]
n_scen = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 200
out = length(ARGS) >= 3 ? ARGS[3] : nothing
fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
fd.inst.simplified && error("tune_gamma_full.jl is for the full model")

gammas = vcat(0.0, exp.(range(log(0.01), log(1.0); length = 400)))
groups = Dict{Vector{Int},Vector{Float64}}()   # threshold vector -> values of γ that produce it
for g in gammas
    θ, _ = optimize_thresholds_paper(fd; gamma = g)
    push!(get!(groups, θ, Float64[]), g)
end
@printf("%s: %d distinct threshold vectors for γ in [0, 1]\n", instance, length(groups)); flush(stdout)

results = NamedTuple[]
for (θ, gs) in sort(collect(groups); by = kv -> minimum(kv[2]))
    policy = make_policy_baseline_greedy_paper(fd; gamma = gs[1])
    costs = [simulate_scenario(fd, policy, s; method = "baseline_greedy", instance = instance, periods_file = nothing).total
             for s in 1:n_scen]
    push!(results, (θ = θ, gmin = minimum(gs), gmax = maximum(gs), mean = mean(costs), se = std(costs) / sqrt(n_scen)))
    @printf("γ in [%.3f, %.3f]  θ = %s  mean cost %.4f (se %.4f)\n", minimum(gs), maximum(gs), string(θ),
            results[end].mean, results[end].se)
    flush(stdout)
end

best = results[argmin([r.mean for r in results])]
γ_best = best.gmin == 0.0 ? best.gmax / 2 : sqrt(best.gmin * best.gmax)
@printf("\n%s best: θ = %s, γ in [%.3f, %.3f], recommended γ = %.4f, mean cost %.4f (se %.4f)\n",
        instance, string(best.θ), best.gmin, best.gmax, γ_best, best.mean, best.se)
isnothing(out) || open(io -> println(io, "$instance,$γ_best,$(best.mean),$(best.se)"), out, "a")
