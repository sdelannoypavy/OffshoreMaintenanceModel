# ir_full.jl
#
# Information-relaxation lower bound (Brown & Smith 2022) on the FULL model (true cost with the maximum of the
# capacity losses of a substation, penalty-free days and annual quota), with the penalty built from the value
# function of DLP. Usage:
#
#   <environment of the simulations> julia --project=. paper_experiment/ir_full.jl <instance> <y.jls> <first> <last> <out.csv>
#
# Inner problem. The MILP of anticipative_full.jl (perfect information, checked against the simulated costs with
# the decisions of a policy fixed), with the penalty subtracted from its objective. The value reported is the best
# bound of the MILP (≤ its optimal value), a valid lower bound whatever the MIP gap or the time limit (IR_TIME_LIMIT,
# seconds).
#
# Value function. V̂_t(x, k) = Σ_m y_{m,t}(x_m, k_{p(m)}), with y_{m,t}(n, k) the dual of the flow constraint of the
# local state (n, k) of component m at period t in DLP over the 120 periods (dlp_full_duals.jl), k the remaining
# quota of the substation p(m) of m. The penalty of period t is
#     z_t = Σ_m [ y_{m,t+1}(x_{m,t+1}, k_{p,t+1}) − Σ_{n'} P_m(n' | s_{m,t}) y_{m,t+1}(n', k_{p,t+1}) ],
# with s_{m,t} = 1 if m is maintained in period t (MAINTAINED_AS_STATE1: it then moves like a component in state 1)
# and s_{m,t} = x_{m,t} otherwise, P_m the matrix of the simulator, and x_{m,t+1} the state drawn with U[t, 1, m] as
# in simulate_period. The quota k_{p,t+1} is a deterministic function of the decisions up to t, so that
# E[z_t | F_t] = 0 under every nonanticipative policy, and E[min(cost − z)] ≤ J*.
#
# Linearization. With the arcs of anticipative_full.jl (component new at period i, i.e. maintained in i − 1), for a
# component m and a level ℓ of the quota, the penalty of period t = τ − 1 is the linear expression
#     Z_ℓ = Σ_{i ≤ t} z_{i,ℓ} (y[m, t, i] − arc[m, i, t])  +  e_ℓ y[m, τ, τ],
#     z_{i,ℓ} = y_τ(S[i, τ], ℓ) − Σ P(n' | S[i, t]) y_τ(n', ℓ)    (not maintained in t, on the arc started at i),
#     e_ℓ     = y_τ(S[τ, τ], ℓ) − Σ P(n' | 1) y_τ(n', ℓ)          (maintained in t),
# exactly one term (or none) being active. The level of the quota of substation p at period τ is given by binaries
# L[p, τ, ℓ], Σ_ℓ L = 1, Σ_ℓ ℓ L = K0 − Δ Σ (declared slots of p since the start of the year), and the penalty is
# Σ_ℓ L_ℓ Z_ℓ. Each product w_ℓ = L_ℓ Z_ℓ is written with lo_ℓ ≤ Z_ℓ ≤ hi_ℓ as
#     w_ℓ ≤ hi_ℓ L_ℓ,   w_ℓ ≤ Z_ℓ − lo_ℓ (1 − L_ℓ),
# which is exact at the optimum since the objective contains − w_ℓ (w_ℓ = Z_ℓ if L_ℓ = 1, 0 otherwise). At the first
# period of a year the quota is full and known, and when y does not depend on the level, Z is used directly.
#
# IR_ANTICIPATIVE=1: also solves the inner problem without penalty (anticipative bound), column "anticipative".

using Serialization
include(joinpath(@__DIR__, "anticipative_full.jl"))

function add_penalty!(am::AnticipativeFull, fd::FluidData, V)
    y, levels = V.y, V.levels
    T = fd.inst.n_years * N_PERIODS_PER_YEAR; Δ = QUOTA_STEP; model = am.model
    @assert QUOTA_CYCLE == N_PERIODS_PER_YEAR "the quota of the MILP of anticipative_full.jl is annual"
    obj = copy(am.obj)
    # level of the quota of every substation at the beginning of every period τ ≥ 2: constants at the first period
    # of a year (full quota), binaries otherwise
    L = Dict{Tuple{Int,Int},Any}()
    for p in 1:fd.inst.n_poles, τ in 2:T
        lv = levels[p]; K0 = fd.K0[p]
        @assert lv[end] == K0
        if (τ - 1) % QUOTA_CYCLE == 0
            L[(p, τ)] = [ℓ == length(lv) ? 1.0 : 0.0 for ℓ in eachindex(lv)]
        else
            s0 = τ - (τ - 1) % QUOTA_CYCLE   # first period of the year of τ
            b = @variable(model, [eachindex(lv)], binary = true)
            @constraint(model, sum(b) == 1)
            @constraint(model, sum(lv[ℓ] * b[ℓ] for ℓ in eachindex(lv)) == K0 - Δ * sum(am.q[p, s] for s in s0:(τ - 1)))
            L[(p, τ)] = b
        end
    end
    n_lin = 0
    for m in 1:fd.M
        p = fd.pole_of[m]; nl = length(levels[p])
        P = fd.inst.poles[p].P_period[fd.comp_of[m]]; N = size(P, 1); S = am.S[m]
        Y(τ, n, ℓ) = y[m][τ][n, ℓ]
        EY(τ, x, ℓ) = sum(P[np, x] * y[m][τ][np, ℓ] for np in 1:N)
        for τ in 2:T
            t = τ - 1
            zs = [[Y(τ, S[i, τ], ℓ) - EY(τ, S[i, t], ℓ) for ℓ in 1:nl] for i in 1:t]
            es = [MAINTAINED_AS_STATE1 ? Y(τ, S[τ, τ], ℓ) - EY(τ, 1, ℓ) : 0.0 for ℓ in 1:nl]
            Z = ℓ -> begin
                e = AffExpr(0.0)
                for i in 1:t
                    abs(zs[i][ℓ]) > 1e-12 || continue
                    add_to_expression!(e, zs[i][ℓ], am.y[(m, t, i)]); add_to_expression!(e, -zs[i][ℓ], am.arc[(m, i, t)])
                end
                abs(es[ℓ]) > 1e-12 && add_to_expression!(e, es[ℓ], am.y[(m, τ, τ)])
                return e
            end
            Lp = L[(p, τ)]
            same = all(abs(zs[i][ℓ] - zs[i][1]) < 1e-10 for i in 1:t, ℓ in 1:nl) && all(abs(es[ℓ] - es[1]) < 1e-10 for ℓ in 1:nl)
            if Lp isa Vector{Float64}
                add_to_expression!(obj, -1.0, Z(findfirst(==(1.0), Lp)))
            elseif same
                add_to_expression!(obj, -1.0, Z(1))
            else
                for ℓ in 1:nl
                    vals = vcat([zs[i][ℓ] for i in 1:t], es[ℓ], 0.0)
                    lo, hi = minimum(vals), maximum(vals)
                    w = @variable(model)
                    @constraint(model, w <= hi * Lp[ℓ])
                    @constraint(model, w <= Z(ℓ) - lo * (1 - Lp[ℓ]))
                    add_to_expression!(obj, -1.0, w); n_lin += 1
                end
            end
        end
    end
    @objective(model, Min, obj)
    return n_lin
end

if abspath(PROGRAM_FILE) == @__FILE__
    instance, yfile = ARGS[1], ARGS[2]
    first_scen, last_scen, out = parse(Int, ARGS[3]), parse(Int, ARGS[4]), ARGS[5]
    haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))
    fd = build_fluid_data(only(filter(i -> i.name == instance, instances)))
    V = deserialize(yfile)
    # IR_QUOTA_LEVEL=full|mean (optional): value function that does not depend on the quota, y_{m,t}(n, k) replaced
    # by its value at the full quota (full) or by its mean over the levels (mean). Any value function gives a valid
    # bound, and without the dependence on the quota the inner MILP needs no product L_ℓ Z_ℓ, which makes it much
    # easier to solve (the bound may be weaker).
    qlev = get(ENV, "IR_QUOTA_LEVEL", "")
    if qlev in ("full", "mean")
        for m in eachindex(V.y), t in eachindex(V.y[m])
            Y = V.y[m][t]
            col = qlev == "full" ? Y[:, end] : vec(sum(Y; dims = 2)) ./ size(Y, 2)
            V.y[m][t] .= col
        end
        println("value function independent of the quota: $qlev")
    elseif !isempty(qlev)
        error("IR_QUOTA_LEVEL: full or mean")
    end
    @assert length(V.y) == fd.M && length(V.y[1]) == fd.inst.n_years * N_PERIODS_PER_YEAR &&
            all(size(V.y[m][2]) == (fd.n_states[m], length(V.levels[fd.pole_of[m]])) for m in 1:fd.M) "value function of another instance"
    with_antic = get(ENV, "IR_ANTICIPATIVE", "0") == "1"
    done = Set{Int}()
    isfile(out) && for l in readlines(out)[2:end]; push!(done, parse(Int, split(l, ",")[1])); end
    for s in first_scen:last_scen
        s in done && continue
        t0 = time(); am = build_anticipative_full(fd, s)
        set_optimizer_attribute(am.model, "MIPGap", 1e-4)
        haskey(ENV, "IR_TIME_LIMIT") && set_optimizer_attribute(am.model, "TimeLimit", parse(Float64, ENV["IR_TIME_LIMIT"]))
        a = NaN
        if with_antic
            optimize!(am.model); a = objective_bound(am.model)
        end
        n_lin = add_penalty!(am, fd, V); tb = time() - t0
        optimize!(am.model)
        @assert termination_status(am.model) in (MOI.OPTIMAL, MOI.TIME_LIMIT) "scenario $s: $(termination_status(am.model))"
        b = objective_bound(am.model)
        append_csv(out, "scenario,anticipative,penalized,solve_time,mip_gap",
                   @sprintf("%d,%.4f,%.4f,%.3f,%.2e", s, a, b, solve_time(am.model), relative_gap(am.model)))
        @printf("scenario %4d  anticipative %.4f  penalized %.4f  (build %.1fs, solve %.1fs, gap %.1e, %d products)\n",
                s, a, b, tb, solve_time(am.model), relative_gap(am.model), n_lin)
        flush(stdout)
    end
end
