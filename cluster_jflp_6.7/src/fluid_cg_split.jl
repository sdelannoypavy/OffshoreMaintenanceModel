# fluid_cg_split.jl
#
# Decomposed LP (DLP, eq:fluid of paper_final.tex) by column generation, with the number of declared days κ taken out
# of the columns (reformulation_kappa_fr.tex). A column of fluid_cg_paper.jl is a joint action u = (J, κ): a joint
# repair schedule J and a number of declared days κ_s for every substation s. Its cost and its local actions A_m(u)
# only depend on (J_s, κ_s) substation by substation. Here
#   λ_{J,t} ≥ 0           one variable per joint schedule J (mobilization cost; technician capacity),
#   y_{s,σ,κ,t} ≥ 0       one variable per substation s, schedule σ of s and κ (cost g_s(σ, κ)),
#   Σ_κ y_{s,σ,κ,t} = Σ_{J : J_s = σ} λ_{J,t}                      (linking rows, one per (s, σ, t)),
#   Σ_x q^m_{x,(δ,κ),t} = Σ_{σ : δ_m(σ) = δ} y_{s(m),σ,κ,t}         (consistency, replaces eq:fluid-consistency),
# and likewise at t = 1 with the true cost of every substation and the initial condition (eq:fluid-initial). The LP
# has the same optimal value as the LP of fluid_cg_paper.jl (product of the distributions of κ of the substations).
#
# Pricing: the dynamic programming of pricing_dp.jl, unchanged, with the duals of the consistency rows only (value of
# a schedule σ of a substation = min_κ (g_s(σ, κ) + duals of the consistency rows)). Pricing with the duals β of the
# linking rows (use_beta = true) is also exact but makes the column generation stall. The stopping test remains
# valid: the duals of the initial, flow, consistency and quota rows of the split master are feasible for the dual of
# the LP of fluid_cg_paper.jl. When a schedule σ enters the master, its y are added for EVERY κ.
#
# Decision: the joint schedule J of largest λ_{J,1}, and for every substation s the κ of largest y_{s,J_s,κ,1}; the
# declared days are the κ declarable days of largest penalty (same rule as the pricing of fluid_cg_paper.jl).

mutable struct SplitMaster
    base::PaperMaster                                 # q, initial condition, flow, consistency, quota copies, Σ λ1 = 1
    sc::Vector{Vector{ScheduleCost}}                  # cost g_s of the schedules of every pole (t ≥ 2)
    sc1::Vector{Vector{ScheduleCost}}                 # true cost of the schedules of every pole at x0 (t = 1)
    link1::Dict{Tuple{Int,Int},ConstraintRef}         # (p, σ) -> Σ_κ y1 − Σ_J λ1_J = 0
    y1::Dict{Tuple{Int,Int,Int},VariableRef}          # (p, σ, κ)
    link::Dict{Tuple{Int,Int,Int},ConstraintRef}      # (p, σ, t)
    y::Dict{Tuple{Int,Int,Int,Int},VariableRef}       # (p, σ, κ, t)
    J1::Vector{Vector{Int}}; λ1::Vector{VariableRef}; set1::Set{Vector{Int}}
    J::Vector{Vector{Int}}; λ::Vector{Vector{VariableRef}}; set::Set{Vector{Int}}
end

const POLE_SCHED_INDEX = Dict{Tuple{UInt,Int,Int,Int},Dict{Vector{Int},Int}}()

"Index of the schedule (start days of the components of pole p) in pole_schedules(fd, p)."
pole_sched_index(fd::FluidData, p::Int) = get!(POLE_SCHED_INDEX, (objectid(fd), p, QUOTA_STEP, FIRST_START_DAY)) do
    Dict(sch.start => i for (i, sch) in enumerate(pole_schedules(fd, p)))
end

"Joint schedule (index of the schedule of every pole) of a column, or nothing if a pole schedule is not admissible."
function joint_of(fd::FluidData, col::Column)
    J = Int[]
    for p in 1:fd.inst.n_poles
        i = get(pole_sched_index(fd, p), [col.start[m] for m in fd.comps_of_pole[p]], 0)
        i == 0 && return nothing
        push!(J, i)
    end
    return J
end

mob_of(fd::FluidData, J::Vector{Int}) =
    any(any(>(0), pole_schedules(fd, p)[J[p]].start) for p in eachindex(J)) ? MOBILIZATION_COST : 0.0

sched_cost(sc::ScheduleCost, κ::Int) = sc.base - (κ == 0 ? 0.0 : sc.prefix[κ])

function build_split_master(fd::FluidData, x0::Vector{Int}, k0::Vector{Int}, t0_cyc::Int, H::Int)
    SEASONAL && error("fluid_cg_split: seasonal production is not implemented")
    base = build_master_paper(fd, x0, k0, t0_cyc, H; lp_method = 0)
    K = fd.inst.n_poles
    return SplitMaster(base, [schedule_costs(fd, p, nothing) for p in 1:K], [schedule_costs(fd, p, x0) for p in 1:K],
                       Dict(), Dict(), Dict(), Dict(), Vector{Int}[], VariableRef[], Set{Vector{Int}}(),
                       Vector{Int}[], Vector{VariableRef}[], Set{Vector{Int}}())
end

"Linking row and variables y1 of the schedule σ of pole p at t = 1 (added once)."
function ensure_sigma1!(fd::FluidData, sm::SplitMaster, p::Int, σ::Int)
    haskey(sm.link1, (p, σ)) && return sm.link1[(p, σ)]
    mb = sm.base; model = mb.model
    con = @constraint(model, AffExpr(0.0) == 0.0); sm.link1[(p, σ)] = con
    sch = pole_schedules(fd, p)[σ]; comps = fd.comps_of_pole[p]
    for κ in qrange(mb.k0[p])
        v = @variable(model, lower_bound = 0); sm.y1[(p, σ, κ)] = v
        set_objective_coefficient(model, v, sched_cost(sm.sc1[p][σ], κ))
        set_normalized_coefficient(con, v, 1.0)
        mb.H >= 2 || continue
        k_next = quota_next(1, mb.t0_cyc, mb.k0[p], κ, fd.K0[p])
        for (i, m) in enumerate(comps)
            mode = sch.start[i] > 0 ? 2 : 1
            for n in 1:fd.n_states[m]
                prob = trans_prob(fd, m, n, mb.x0[m], mode)
                (prob == 0.0 || !haskey(mb.init, (m, n, k_next))) && continue
                set_normalized_coefficient(mb.init[(m, n, k_next)], v, -prob)
            end
        end
    end
    return con
end

"Linking row and variables y of the schedule σ of pole p at stage t ≥ 2 (added once)."
function ensure_sigma!(fd::FluidData, sm::SplitMaster, p::Int, σ::Int, t::Int)
    haskey(sm.link, (p, σ, t)) && return sm.link[(p, σ, t)]
    mb = sm.base; model = mb.model
    con = @constraint(model, AffExpr(0.0) == 0.0); sm.link[(p, σ, t)] = con
    sch = pole_schedules(fd, p)[σ]; comps = fd.comps_of_pole[p]
    for κ in qrange(fd.K0[p])
        v = @variable(model, lower_bound = 0); sm.y[(p, σ, κ, t)] = v
        set_objective_coefficient(model, v, sched_cost(sm.sc[p][σ], κ))
        set_normalized_coefficient(con, v, 1.0)
        for (i, m) in enumerate(comps)
            key = (m, sch.start[i] > 0 ? 2 : 1, κ, t)
            haskey(mb.cons, key) && set_normalized_coefficient(mb.cons[key], v, -1.0)
        end
    end
    return con
end

function add_joint1!(fd::FluidData, sm::SplitMaster, J::Vector{Int})
    J in sm.set1 && return false
    model = sm.base.model
    v = @variable(model, lower_bound = 0)
    set_objective_coefficient(model, v, mob_of(fd, J))
    set_normalized_coefficient(sm.base.first, v, 1.0)
    for p in eachindex(J)
        set_normalized_coefficient(ensure_sigma1!(fd, sm, p, J[p]), v, -1.0)
    end
    push!(sm.J1, J); push!(sm.λ1, v); push!(sm.set1, J)
    return true
end

function add_joint!(fd::FluidData, sm::SplitMaster, J::Vector{Int})
    (sm.base.H >= 2 && !(J in sm.set)) || return false
    model = sm.base.model; vars = VariableRef[]
    for t in 2:sm.base.H
        v = @variable(model, lower_bound = 0)
        set_objective_coefficient(model, v, mob_of(fd, J))
        for p in eachindex(J)
            set_normalized_coefficient(ensure_sigma!(fd, sm, p, J[p], t), v, -1.0)
        end
        push!(vars, v)
    end
    push!(sm.J, J); push!(sm.λ, vars); push!(sm.set, J)
    return true
end

"""
Dynamic programming over the poles (as solve_pricing_dp, pricing_dp.jl), the value of the schedule i of pole p being
`val(p, i)`: best joint schedules, sorted by value (mobilization included), at most n_pool of them.
"""
function split_pricing_dp(fd::FluidData, val::Function; n_pool::Int = 1)
    K = fd.inst.n_poles; R = fd.inst.R
    key(load) = Tuple(round.(Int, load .* 1000))
    nd = length(check_days(fd))
    states = Dict{Tuple{Tuple,Bool},Tuple{Float64,Vector{Float64},Vector{Int}}}((key(zeros(nd)), false) => (0.0, zeros(nd), Int[]))
    for p in 1:K
        scheds = pole_schedules(fd, p)
        vals = [val(p, i) for i in eachindex(scheds)]
        bestp = Dict{Tuple{Tuple,Bool},Int}()
        for (i, sch) in enumerate(scheds)
            k = (key(sch.load), any(>(0), sch.start))
            (haskey(bestp, k) && vals[bestp[k]] <= vals[i]) || (bestp[k] = i)
        end
        new = Dict{Tuple{Tuple,Bool},Tuple{Float64,Vector{Float64},Vector{Int}}}()
        for ((_, flag), (v0, load, ch)) in states, i in values(bestp)
            sch = scheds[i]
            nl = load .+ sch.load
            all(nl .<= R + 1e-9) || continue
            k = (key(nl), flag || any(>(0), sch.start))
            nv = v0 + vals[i]
            (haskey(new, k) && new[k][1] <= nv) && continue
            new[k] = (nv, nl, vcat(ch, i))
        end
        states = new
    end
    finals = sort([(v + (flag && MOBILIZATION_COST > 0 ? MOBILIZATION_COST : 0.0), ch) for ((_, flag), (v, _, ch)) in states];
                  by = f -> f[1])
    return finals[1:min(n_pool, length(finals))]
end

"Value min_κ (cost + dual terms) of the schedule σ of pole p, with the dual term dualf(m, mode, κ)."
function sigma_value(fd::FluidData, p::Int, σ::Int, sc::ScheduleCost, kappas, dualf)
    sch = pole_schedules(fd, p)[σ]; comps = fd.comps_of_pole[p]
    best = Inf
    for κ in kappas
        v = sched_cost(sc, κ)
        for (i, m) in enumerate(comps)
            v += dualf(m, sch.start[i] > 0 ? 2 : 1, κ)
        end
        best = min(best, v)
    end
    return best
end

"""
    solve_fluid_cg_split(fd, x0, k0, t0_cyc, H; pool1, pool, max_iter, tol, n_pool, verbose)

DLP by column generation with κ out of the columns. `pool1` and `pool` are joint schedules (vectors of pole schedule
indices) found for other states. Returns the decision (Column) and statistics, as solve_fluid_cg_paper.
"""
function solve_fluid_cg_split(fd::FluidData, x0::Vector{Int}, k0::Vector{Int}, t0_cyc::Int, H::Int;
                              pool1::Vector{Vector{Int}} = Vector{Int}[], pool::Vector{Vector{Int}} = Vector{Int}[],
                              max_iter::Int = 200, tol::Float64 = 1e-6, n_pool::Int = 10, use_beta::Bool = false,
                              verbose::Bool = false)
    t_begin = time()
    K = fd.inst.n_poles
    sm = build_split_master(fd, x0, k0, t0_cyc, H)
    mb = sm.base
    empty = joint_of(fd, empty_column(fd))
    add_joint1!(fd, sm, empty); foreach(J -> add_joint1!(fd, sm, J), pool1)
    if H >= 2
        add_joint!(fd, sm, empty)
        for m in 1:fd.M
            FIRST_START_DAY + fd.d[m] - 1 <= fd.inst.T_period || continue
            J = joint_of(fd, singleton_column(fd, m, FIRST_START_DAY))
            isnothing(J) || add_joint!(fd, sm, J)
        end
        foreach(J -> add_joint!(fd, sm, J), pool)
    end
    iterations = 0; converged = false; t_master = 0.0; t_pricing = 0.0; lpv = NaN
    for iter in 1:max_iter
        iterations += 1
        t_m = time(); solve_master!(mb); t_m = time() - t_m; t_master += t_m
        lpv = objective_value(mb.model)
        η = dual(mb.first)
        ν = Dict(k => dual(c) for (k, c) in mb.init)
        α = Dict(k => dual(c) for (k, c) in mb.cons)
        β1 = Dict(k => dual(c) for (k, c) in sm.link1)
        β = Dict(k => dual(c) for (k, c) in sm.link)
        t0 = time(); n_new = 0
        # t = 1
        dual1(m, mode, κ) = H >= 2 ?
            sum(get(ν, (m, n, quota_next(1, t0_cyc, k0[fd.pole_of[m]], κ, fd.K0[fd.pole_of[m]])), 0.0) *
                trans_prob(fd, m, n, x0[m], mode) for n in 1:fd.n_states[m]) : 0.0
        val1(p, σ) = use_beta && haskey(β1, (p, σ)) ? β1[(p, σ)] : sigma_value(fd, p, σ, sm.sc1[p][σ], qrange(k0[p]), dual1)
        for (v, J) in split_pricing_dp(fd, val1; n_pool = n_pool)
            v - η < -tol && add_joint1!(fd, sm, J) && (n_new += 1)
        end
        # t ≥ 2
        for t in 2:H
            dualt(m, mode, κ) = get(α, (m, mode, κ, t), 0.0)
            valt(p, σ) = use_beta && haskey(β, (p, σ, t)) ? β[(p, σ, t)] : sigma_value(fd, p, σ, sm.sc[p][σ], qrange(fd.K0[p]), dualt)
            for (v, J) in split_pricing_dp(fd, valt; n_pool = n_pool)
                v < -tol && add_joint!(fd, sm, J) && (n_new += 1)
            end
        end
        t_pricing += time() - t0
        verbose && (@printf("    iter %3d  master %.2fs  pricing %.2fs  new %3d  LP %.6f\n", iterations, t_m, time() - t0, n_new, lpv); flush(stdout))
        if n_new == 0
            converged = true; break
        end
    end
    converged || (t_m = time(); solve_master!(mb); t_master += time() - t_m; lpv = objective_value(mb.model))
    # decision: joint schedule of largest λ1, then the κ of largest y1 in every pole
    w = value.(sm.λ1); J = sm.J1[argmax(w)]
    start = zeros(Int, fd.M); free_days = Vector{Vector{Int}}(undef, K)
    for p in 1:K
        sch = pole_schedules(fd, p)[J[p]]
        for (i, m) in enumerate(fd.comps_of_pole[p]); start[m] = sch.start[i]; end
        κs = collect(qrange(k0[p])); ys = [value(sm.y1[(p, J[p], κ)]) for κ in κs]
        κ = κs[argmax(ys)]
        free_days[p] = sort(sm.sc1[p][J[p]].order[1:κ])
    end
    used1 = [Jc for (Jc, v) in zip(sm.J1, w) if v > 1e-9]
    used = [Jc for (Jc, vars) in zip(sm.J, sm.λ) if any(value(v) > 1e-9 for v in vars)]
    return Column(start, free_days), (time = time() - t_begin, lp_value = lpv, t_master = t_master, t_pricing = t_pricing,
            iterations = iterations, converged = converged, n_columns = length(sm.J1) + length(sm.J),
            J1 = sm.J1, J = sm.J, used1 = used1, used = used)
end

"Policy of DLP with κ out of the columns, with pools of joint schedules (as make_policy_fluid_cg_paper)."
function make_policy_fluid_cg_split(fd::FluidData; H::Int = 6, cache_file::Union{String,Nothing} = nothing,
                                    log_solve::Function = info -> nothing, max_iter::Int = 200)
    T_total = fd.inst.n_years * N_PERIODS_PER_YEAR
    cache, next_cache_id = load_cache(cache_file)
    pools1 = Dict{Tuple{Int,Int},Vector{Vector{Int}}}(); pools = Dict{Tuple{Int,Int},Vector{Vector{Int}}}()
    function policy(x::Vector{Int}, k::Vector{Int}, t_global::Int)
        t0_cyc = (t_global - 1) % QUOTA_CYCLE + 1
        H_eff = min(H, T_total - t_global + 1)
        key = (Tuple(x), Tuple(k), t0_cyc, H_eff)
        if !haskey(cache, key)
            pk = (t0_cyc, H_eff)
            col, info = solve_fluid_cg_split(fd, x, k, t0_cyc, H_eff; pool1 = get(pools1, pk, Vector{Int}[]),
                                             pool = get(pools, pk, Vector{Int}[]), max_iter = max_iter)
            if isnothing(COLUMN_POOL_MAX)
                pools1[pk] = unique(vcat(get(pools1, pk, Vector{Int}[]), info.J1))
                pools[pk] = unique(vcat(get(pools, pk, Vector{Int}[]), info.J))
            else
                pools1[pk] = Base.first(unique(vcat(info.used1, get(pools1, pk, Vector{Int}[]))), COLUMN_POOL_MAX)
                pools[pk] = Base.first(unique(vcat(info.used, get(pools, pk, Vector{Int}[]))), COLUMN_POOL_MAX)
            end
            cache[key] = (col.start, col.free_days, info.time, info.lp_value, info.iterations, info.n_columns, info.converged)
            log_solve((key = key, time = info.time, lp_value = info.lp_value, iterations = info.iterations,
                       n_columns = info.n_columns, converged = info.converged, t_milp = info.t_pricing, t_lp = info.t_master))
            append_cache_entry!(cache_file, next_cache_id, key, cache[key])
            return col, info.time
        end
        start, free_days = cache[key][1], cache[key][2]
        return Column(start, free_days), 0.0
    end
    return policy
end
