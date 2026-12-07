# dlp_full_duals.jl
#
# Value function of the information-relaxation bound of the FULL model (ir_full.jl): DLP of the paper (eq:fluid,
# fluid_cg_paper.jl, column generation) solved ONCE over the whole concession, H = T = 120 periods, from the initial
# state (every component new, full quota, first period of the year). Usage:
#
#   <environment of the simulations> julia --project=. paper_experiment/dlp_full_duals.jl <instance> <out prefix>
#
# The local state of component m is (n, k), n its degradation state and k the remaining quota of its substation, and
# the dual y_{m,t}(n, k) of its flow constraint (initial condition at t = 2, eq:fluid-flow at t ≥ 3) is the value of
# the local state at period t. V̂_t(x) = Σ_m y_{m,t}(x_m, k_{p(m)}) is the value function of the penalty.
#
# Writes <prefix>_y.jls, a named tuple (y, levels): y[m][t] is the matrix y_{m,t}(n, ℓ) (rows n, columns the quota
# levels ℓ = levels[p] of the substation p of m, levels[p] = qrange(K0_p)), for t = 1..T (y[m][1] = 0, the state of
# period 1 is fixed and V̂_1 is never used), and <prefix>_dlp.txt (value of DLP).

using Serialization
include(joinpath(@__DIR__, "instances.jl")); include(joinpath(@__DIR__, "fluid_lp_cg.jl"))
include(joinpath(@__DIR__, "fluid_cg_paper.jl")); include(joinpath(@__DIR__, "fluid_enum_paper.jl"))
using Printf

instance, prefix = ARGS[1], ARGS[2]
fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
T = fd.inst.n_years * N_PERIODS_PER_YEAR
# Early stop of the column generation (environment variables): DLP_TIME_LIMIT (seconds, the column generation stops
# after the iteration that exceeds it) and DLP_MAX_ITER (default 1000). The duals are then those of the last restricted
# master, which still give a valid information-relaxation bound (any value function does), only a weaker one.
# DLP_LP_METHOD: Gurobi method of the master LP (0 primal simplex, the default here, 1 dual simplex, 2 barrier).
# DLP_THREADS: Gurobi threads (default GUROBI_THREADS, else Gurobi's default).
threads = get(ENV, "DLP_THREADS", get(ENV, "GUROBI_THREADS", ""))
isempty(threads) || Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, threads))
time_limit = parse(Float64, get(ENV, "DLP_TIME_LIMIT", "Inf"))
max_iter = parse(Int, get(ENV, "DLP_MAX_ITER", "1000"))
lp_method = haskey(ENV, "DLP_LP_METHOD") ? parse(Int, ENV["DLP_LP_METHOD"]) : nothing
RECORD_FLOW[] = true; empty!(FLOW_REFS)
t0 = time()
_, info = solve_fluid_cg_paper(fd, ones(Int, fd.M), copy(fd.K0), 1, T; max_iter = max_iter, verbose = true,
                               total_time_limit = time_limit, lp_method = lp_method)
@printf("DLP over %d periods: value %.4f (restricted master), Lagrangian bound %.4f, converged %s, %d iterations, %.0fs\n",
        T, info.lp_value, info.lower_bound, info.converged, info.iterations, time() - t0)
info.converged || @warn "column generation not converged: the duals are those of the last master"
master = info.master
levels = [collect(qrange(fd.K0[p])) for p in 1:fd.inst.n_poles]
y = [[zeros(fd.n_states[m], length(levels[fd.pole_of[m]])) for _ in 1:T] for m in 1:fd.M]
for m in 1:fd.M, t in 2:T, n in 1:fd.n_states[m], (ℓ, k) in enumerate(levels[fd.pole_of[m]])
    y[m][t][n, ℓ] = dual(t == 2 ? master.init[(m, n, k)] : FLOW_REFS[(m, n, k, t)])
end
serialize(prefix * "_y.jls", (y = y, levels = levels))
open(io -> @printf(io, "dlp %.6f\nlagrangian_bound %.6f\nconverged %s\niterations %d\n", info.lp_value,
                   info.lower_bound, info.converged, info.iterations), prefix * "_dlp.txt", "w")
@printf("y at t = 2, new components, full quota: %s\n", string(round.([y[m][2][1, end] for m in 1:fd.M]; digits = 3)))
println("done")
