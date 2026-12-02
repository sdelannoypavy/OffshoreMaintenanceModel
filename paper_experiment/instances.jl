# instances.jl
#
# Instances of the numerical experiments of the paper (Section 5).
# Three instances: one, two and three poles (K = 1, 2, 3).
# Each pole is a copy of the simple pole built in create_simple_pole.jl (7 components).
# On top of the simple pole data, every component has:
#   - a technician requirement (fraction of the total workforce R used per maintenance),
#   - a replacement cost.
# Each pole has its own quota of penalty-free maintenance days and its own daily penalties.
# The penalties of an instance are the sum of the penalties of each pole, incurred
# when the capacity of the pole is reduced.
#
# NOTE: technician shares, replacement costs (in M) and MTBF are the data of the paper.
# The quota of free days and the daily penalty are fixed placeholders, to be replaced by
# the real data (penalties must be in the same unit as the replacement costs): quota = 2
# free days/year, penalty = 1 per unit of capacity loss and per day, comparable in scale to
# the replacement costs (0.125 to 10).

include(joinpath(@__DIR__, "..", "create_simple_pole.jl"))
# provides: C, n, d, P_evac, P_daily, P_period, Capacity, ...

const T_PERIOD = 60          # days in a two-month period
const N_PERIODS_PER_YEAR = 6
# QUOTA_RENEWAL_YEARS=<n> ... the quota K0 of penalty-free days of every pole is renewed every n years instead of every
# year (default 1). QUOTA_CYCLE is the number of periods between two renewals.
const QUOTA_RENEWAL_YEARS = parse(Int, get(ENV, "QUOTA_RENEWAL_YEARS", "1"))
const QUOTA_CYCLE = N_PERIODS_PER_YEAR * QUOTA_RENEWAL_YEARS
const MARGIN = 0             # no maintenance may start during the last MARGIN days of the period
const LEAD_MARGIN = 15       # lead time L of paper.tex: it takes L days after a maintenance is
                              # planned before it can actually start (e.g. ordering parts).
# The start days are τ_start ∈ {L + 1, ..., 60} as in paper.tex: the first L days of the period are
# the lead time, and the earliest admissible start day of any component is FIRST_START_DAY = L + 1.
# With L = 15, a period of 60 days is then split exactly into 4 blocks of 15 days (the lead time and
# the 3 slots of the start-day grid 16, 31, 46 when QUOTA_STEP = 15), so that every part of a period
# on which the capacity loss of a pole is constant lasts a multiple of 15 days.
# The environment variable FIRST_START_DAY overrides it (e.g. FIRST_START_DAY=15 reproduces the former
# model, in which the repairs could start on day L).
# Since 2026-11-27 the default is FIRST_START_DAY = 1: the repairs may start from the first day of the period (start
# grid 1, 16, 31, 46), while the penalty-free days still cannot be declared during the lead time (days 1..L,
# is_declarable_day below). FIRST_START_DAY=16 gives back the model of paper.tex.
const FIRST_START_DAY = parse(Int, get(ENV, "FIRST_START_DAY", "1"))

# The producers must be notified of the penalty-free days in advance, so that the first L =
# LEAD_MARGIN days of a period cannot be declared penalty-free (paper.tex, Section "Problem
# statement": Free^s ⊆ {L + 1, ..., 60}).
"True iff day τ of a period can be declared penalty-free."
is_declarable_day(τ::Int) = τ > LEAD_MARGIN
"Days of a period of T days that can be declared penalty-free."
declarable_days(T::Int) = (LEAD_MARGIN + 1):T

struct Pole
    n::Vector{Int}                       # number of degradation states of each component
    d::Vector{Int}                       # repair duration (working days) of each component
    P_daily::Vector{Matrix{Float64}}     # daily degradation transition matrix of each component
    P_period::Vector{Matrix{Float64}}    # transition matrix over one period (60 days) if not maintained
    P_evac::Matrix{Float64}              # P_evac[c, x]: capacity (%) when component c is in state x
    technician_share::Vector{Float64}    # share of the workforce R needed by each maintenance
    replacement_cost::Vector{Float64}    # cost of replacing each component
    free_quota::Int                      # annual quota of penalty-free maintenance days
    daily_penalty::Vector{Float64}       # penalty per day and per unit of capacity loss, for each day of the period
end

struct Instance
    name::String
    n_poles::Int
    poles::Vector{Pole}
    R::Float64                           # total workforce available each day, shared by all poles (1.0 = 100%)
    T_period::Int
    margin::Int
    n_years::Int
    simplified::Bool                     # true for the *_simple instances: no within-period
                                          # degradation (a component that is not maintained
                                          # stays in its entering state for the whole period;
                                          # it only transitions, via P_period, between periods)
end

# Data of the paper (table of the components). Components:
# converter, water circuit, fans, pumps, transformers, converter cooling, busbar (output).
# MTBF are those of create_simple_pole.jl (transformers: 2222).
# Technician shares and repair durations: every component needs half the workforce (50%)
# and 15 workdays to repair, except the converter and the transformer, which need the
# whole workforce (100%) -- the converter's repair additionally takes 30 workdays (twice
# as long as every other component, including the transformer).
const TECHNICIAN_SHARE = [1.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5]   # share of the total number of technicians
const REPAIR_DURATION  = [30, 15, 15, 15, 15, 15, 15]          # workdays, overrides create_simple_pole.jl's d
const REPLACEMENT_COST = [5.0, 0.25, 0.125, 0.25, 10.0, 0.5, 0.25]   # in M

# placeholder value (free days per year, per pole), overridden by the environment variable FREE_QUOTA (e.g. FREE_QUOTA=15)
const FREE_QUOTA = parse(Int, get(ENV, "FREE_QUOTA", "30"))
# CORRECTIVE_ONLY=1 (environment variable): the replacement cost of a component is only paid when it is maintained
# in its most degraded state (corrective maintenance), a preventive maintenance costing no replacement
# (rep_cost, fluid_lp_cg.jl). By default, the replacement cost is paid at every maintenance.
const CORRECTIVE_ONLY = get(ENV, "CORRECTIVE_ONLY", "0") == "1"
# Common mobilization cost (vessel, crew): paid once per period as soon as at least one component
# of the region is maintained, whatever the number of components and of poles maintained. It
# couples the poles by rewarding the grouping of their maintenances in the same period. Default 0
# (no mobilization cost), environment variable MOBILIZATION_COST to override.
const MOBILIZATION_COST = parse(Float64, get(ENV, "MOBILIZATION_COST", "0.0"))
# SEQUENTIAL_POLE=1 (environment variable): two components of a same pole can never be under repair on the same day
# (their repair days must be disjoint), while components of different poles can. Checked in the enumeration of the
# schedules (fluid_enum_paper.jl), the pricing problems (pricing_dp.jl, fluid_cg_paper.jl) and the simulation.
const SEQUENTIAL_POLE = get(ENV, "SEQUENTIAL_POLE", "0") == "1"
# MAINTAINED_AS_STATE1=1 (environment variable): a maintained component does not return to the new state 1
# deterministically at the end of the period, it makes the transition of a component in state 1 that is not
# maintained (so it may already be in state 2 at the next period). Used by the LPs (trans_prob, fluid_cg_paper.jl) and
# the simulation (simulation.jl). Default 0: deterministic return to state 1, as in the paper.
const MAINTAINED_AS_STATE1 = get(ENV, "MAINTAINED_AS_STATE1", "0") == "1"
# FIRE_PROTECTION_COST (environment variable): replacement cost of the fire protection, the last component of the
# full model (default 0, as in table 7 of the paper).
const FIRE_PROTECTION_COST = parse(Float64, get(ENV, "FIRE_PROTECTION_COST", "0.0"))
const DAILY_PENALTY = fill(1.0, T_PERIOD)     # placeholder value (constant over the period)

# Seasonal production. The penalty of a day is the fraction of the electricity produced that is not
# evacuated, the production being equal to the capacity, except in July-August (period 4 of the year,
# days 181-240, the year starting in January) where it is SUMMER_PRODUCTION times the capacity. A loss ℓ of
# evacuable capacity then costs max(0, ℓ - (1 - production)) per day (times DAILY_PENALTY): with
# SUMMER_PRODUCTION = 0.5, a loss of at most 50% costs nothing in July-August, a shutdown costs 0.5.
# Default 1 (no seasonality, the cost of the paper), environment variable SUMMER_PRODUCTION to override.
const SUMMER_PRODUCTION = parse(Float64, get(ENV, "SUMMER_PRODUCTION", "1.0"))
const SUMMER_PERIODS = (4,)
const SEASONAL = SUMMER_PRODUCTION != 1.0

"Production of period `cyc` of the year, as a fraction of the capacity (cyc = 0: no seasonality, only allowed if not SEASONAL)."
function production(cyc::Int)
    cyc == 0 && (SEASONAL ? error("seasonal production: the period of the year is required") : return 1.0)
    return cyc in SUMMER_PERIODS ? SUMMER_PRODUCTION : 1.0
end

"Penalty factor of a loss ℓ ∈ [0, 1] of evacuable capacity in period `cyc` of the year: fraction of the production not evacuated."
seasonal_loss(ℓ::Real, cyc::Int) = max(0.0, ℓ - (1.0 - production(cyc)))

# The remaining quota k, the free days used in a period κ and the start days of the repairs
# are tracked in steps of QUOTA_STEP days. With QUOTA_STEP = 1 (default), k, κ ∈ [0:K0] and
# every start day in {FIRST_START_DAY, ..., T − d_m + 1} is allowed: this is exactly the model of
# paper.tex. QUOTA_STEP = 15 (environment variable, e.g. `QUOTA_STEP=15 julia ...`) gives the
# former discretised model (k, κ ∈ {0, 15, 30}, start days on the grid 16, 31, 46), whose
# (k,κ) part of the state/action space is much smaller. qrange(top) is the resulting set of
# admissible values up to `top` (both k and top are always themselves multiples of
# QUOTA_STEP by construction, so this also correctly enumerates the admissible κ <= k for a
# given k).
const QUOTA_STEP = parse(Int, get(ENV, "QUOTA_STEP", "1"))
qrange(top::Int) = 0:QUOTA_STEP:top

# Data of the *_simple instances ONLY (the original instances keep the paper's TECHNICIAN_SHARE
# and MTBFs above): 0.3 instead of 0.5 for the half-workforce components, so that up to three of
# them (3 x 0.3 = 0.9 <= R) can be maintained simultaneously; and lower MTBFs (in years, same
# order: converter, water circuit, fans, pumps, transformer, cooling, busbar) so that several
# components are simultaneously worth maintaining (the paper's MTBFs make the converter,
# transformer and busbar essentially never fail over the horizon).
const TECHNICIAN_SHARE_SIMPLE = [1.0, 0.3, 0.3, 0.3, 1.0, 0.3, 0.3]
const MTBF_SIMPLE = [10.0, 4.0, 4.0, 4.0, 12.0, 6.0, 15.0]

# Fast degradation in state 2 (environment variable STATE1_SHARE, e.g. STATE1_SHARE=0.9): the water circuit, the
# pumps and the fire protection (3-state components 1 -> 2 -> 3) spend on average the share STATE1_SHARE of their MTBF
# in state 1 and the rest in state 2, with the same MTBF as by default. The daily transition probabilities are
# a = 1 / (STATE1_SHARE * 365 * MTBF) from 1 to 2 and b = 1 / ((1 - STATE1_SHARE) * 365 * MTBF) from 2 to 3, so that
# 1/a + 1/b = 365 * MTBF. A share close to 1 makes state 2 short, so that postponing the maintenance of a component
# in state 2 is costly. By default (variable unset), the matrices are unchanged (share 1/2 for the water circuit and
# the fire protection, about 1/3 for the redundant pumps).
const STATE1_SHARE = haskey(ENV, "STATE1_SHARE") ? parse(Float64, ENV["STATE1_SHARE"]) : nothing
function three_state_matrix(MTBF_years::Float64, share::Float64)
    a = 1 / (share * 365 * MTBF_years); b = 1 / ((1 - share) * 365 * MTBF_years)
    return [1-a 0 0; a 1-b 0; 0 b 1]
end
"Matrix `default` unless STATE1_SHARE is set, in which case the 3-state matrix with that share and the same MTBF."
fast_or(default, MTBF_years) = isnothing(STATE1_SHARE) ? default : three_state_matrix(Float64(MTBF_years), STATE1_SHARE)

"Daily transition matrices of the *_simple instances: same constructors as build_MC_utils.jl, with MTBF_SIMPLE."
function daily_matrices_simple()
    p_pump_s = 9.55e-5 * 43 / MTBF_SIMPLE[4]     # 9.55e-5 gives MTBF 43 (build_MC_utils.jl)
    p_trans_s = 1 / (365 * MTBF_SIMPLE[5])
    P_pump_s = [1 - 2*p_pump_s*(1 - p_pump_s)  0                 0
                2*p_pump_s*(1 - p_pump_s)      1 - p_pump_s      0
                0                              p_pump_s          1]
    P_trans_s = [1 - 2*p_trans_s*(1 - p_trans_s)  0                 0
                 2*p_trans_s*(1 - p_trans_s)      1 - p_trans_s     0
                 0                                p_trans_s         1]
    return [build_P_converter(MTBF_SIMPLE[1], n[1]), fast_or(build_P_linear_daily(n[2], MTBF_SIMPLE[2]), MTBF_SIMPLE[2]),
            build_P_fan(MTBF_SIMPLE[3]), fast_or(P_pump_s, MTBF_SIMPLE[4]), P_trans_s,
            build_P_linear_daily(n[6], MTBF_SIMPLE[6]), build_P_linear_daily(n[7], MTBF_SIMPLE[7])]
end

"""
    build_simple_pole(; free_quota=FREE_QUOTA, simplified=false)

Copy of the pole of create_simple_pole.jl with the data of the paper (technician shares,
replacement costs), completed with the (possibly overridden) quota of free days and the
placeholder daily penalty. `simplified = true` uses `TECHNICIAN_SHARE_SIMPLE` and `MTBF_SIMPLE`
instead of the paper's technician shares and MTBFs.
"""
function build_simple_pole(; free_quota::Int = FREE_QUOTA, simplified::Bool = false)
    # MTBF_FROM_SIMPLE=1 (environment variable): the original instances use MTBF_SIMPLE too, with
    # the rest of their data (quota, technician shares) unchanged
    simple_mtbf = simplified || get(ENV, "MTBF_FROM_SIMPLE", "0") == "1"
    Pd = simple_mtbf ? daily_matrices_simple() : deepcopy(P_daily)
    Pp = simple_mtbf ? [Pc^T_PERIOD for Pc in Pd] : deepcopy(P_period)
    share = simplified ? TECHNICIAN_SHARE_SIMPLE : TECHNICIAN_SHARE
    # SIMPLE_DURATIONS (environment variable, 7 comma-separated values in days, e.g. 30,30,30,30,15,15,15): repair
    # durations of the *_simple instances instead of REPAIR_DURATION
    dur = simplified && haskey(ENV, "SIMPLE_DURATIONS") ? parse.(Int, split(ENV["SIMPLE_DURATIONS"], ",")) : copy(REPAIR_DURATION)
    length(dur) == length(n) || error("SIMPLE_DURATIONS must give $(length(n)) durations")
    all(d -> FIRST_START_DAY + d - 1 <= T_PERIOD, dur) || error("a repair of SIMPLE_DURATIONS does not fit in a period")
    return Pole(copy(n), dur, Pd, Pp, copy(P_evac),
                copy(share), copy(REPLACEMENT_COST), free_quota, copy(DAILY_PENALTY))
end

"""
    full_model_pole(; free_quota = FREE_QUOTA)

Substation of the full model, with the 9 components of Table "tab:component-parameters" of paper.tex,
in its order: converter, water circuit, fans, pump system 1, pump system 2, transformers, cooling
system, busbar, fire protection. MTBF in years (not scaled by MTBF_SCALE), repair durations in days,
replacement costs in M. The two pump systems deliver 90% of the power in their intermediate state 2.
If the environment variable MID_CAPACITY is set (e.g. MID_CAPACITY=50), the two pump systems, the
water circuit, the cooling system and the busbar deliver MID_CAPACITY % of the power in their
intermediate state 2 (instead of 90% for the pumps and 100% for the others).
"""
const MID_CAPACITY = haskey(ENV, "MID_CAPACITY") ? parse(Float64, ENV["MID_CAPACITY"]) : nothing
function full_model_pole(; free_quota::Int = FREE_QUOTA)
    redundant_pair(q) = [1-2q*(1-q) 0 0; 2q*(1-q) 1-q 0; 0 q 1]   # two units, one of them redundant
    pumps(MTBF) = fast_or(redundant_pair(9.55e-5 * 43 / MTBF), MTBF)   # 9.55e-5 gives MTBF 43 (build_MC_utils.jl)
    transformers(MTBF) = redundant_pair(1 / (365 * MTBF))
    full_capacity(N) = [x < N ? 100.0 : 0.0 for x in 1:N]          # 100% until the last state, 0% in it
    fans = [100.0, 100.0, 100.0, 80.0, 60.0, 40.0, 20.0, 0.0]
    mid(default) = isnothing(MID_CAPACITY) ? default : [100.0, MID_CAPACITY, 0.0]   # capacity of the 3 states
    # (daily transition matrix, capacity (%) per state, technician share ρ_m, duration d_m, replacement cost)
    # MTBF (years) of the 9 components, in the order below. The environment variable MTBF_FULL (e.g.
    # MTBF_FULL=100,43,43,43,10,100,100,100,10) overrides them.
    mt = haskey(ENV, "MTBF_FULL") ? parse.(Float64, split(ENV["MTBF_FULL"], ",")) :
                                    [588.0, 43.0, 43.0, 43.0, 20.0, 3333.0, 122.0, 4762.0, 20.0]
    length(mt) == 9 || error("MTBF_FULL must give 9 MTBFs")
    comps = [
        (build_P_converter(mt[1], 12),      full_capacity(12),  1.0, 30, 2.0),    # converter
        (fast_or(build_P_linear_daily(3, mt[2]), mt[2]), mid(full_capacity(3)), 0.5, 15, 0.25),   # water circuit
        (build_P_fan(mt[3]),                fans,               0.5, 15, 0.125),  # fans
        (pumps(mt[4]),                      mid([100.0, 90.0, 0.0]), 1.0, 30, 0.25),   # pump system 1
        (pumps(mt[5]),                      mid([100.0, 90.0, 0.0]), 1.0, 30, 0.25),   # pump system 2
        (transformers(mt[6]),               full_capacity(3),   1.0, 15, 3.0),    # transformers
        (build_P_linear_daily(3, mt[7]),    mid(full_capacity(3)), 0.5, 15, 0.5),    # cooling system
        (build_P_linear_daily(3, mt[8]),    mid(full_capacity(3)), 0.5, 15, 0.25),   # busbar
        (fast_or(build_P_linear_daily(3, mt[9]), mt[9]), full_capacity(3), 0.5, 15, FIRE_PROTECTION_COST),    # fire protection
    ]
    N = [size(c[1], 1) for c in comps]
    P_evac9 = zeros(length(comps), maximum(N))
    for (i, c) in enumerate(comps)
        P_evac9[i, 1:N[i]] .= c[2]
    end
    # REPAIR_DURATIONS (environment variable, e.g. REPAIR_DURATIONS=30,30,30,30,30,30,30,30,15): repair durations
    # (days) of the 9 components, in the order above, instead of the default ones
    dur = haskey(ENV, "REPAIR_DURATIONS") ? parse.(Int, split(ENV["REPAIR_DURATIONS"], ",")) : [c[4] for c in comps]
    length(dur) == length(comps) || error("REPAIR_DURATIONS must give $(length(comps)) durations")
    all(d -> FIRST_START_DAY + d - 1 <= T_PERIOD, dur) || error("a repair of REPAIR_DURATIONS does not fit in a period")
    # MAX_MTBF (environment variable, e.g. MAX_MTBF=100): only the components of MTBF at most MAX_MTBF are kept
    keep = haskey(ENV, "MAX_MTBF") ? findall(mt .<= parse(Float64, ENV["MAX_MTBF"])) : collect(eachindex(comps))
    # DROP_COMPONENTS (environment variable, e.g. DROP_COMPONENTS=6,8): indices (order of the table above) of the
    # components removed from the pole
    haskey(ENV, "DROP_COMPONENTS") && (keep = setdiff(keep, parse.(Int, split(ENV["DROP_COMPONENTS"], ","))))
    comps = comps[keep]; N = N[keep]; dur = dur[keep]; P_evac9 = P_evac9[keep, 1:maximum(N)]
    return Pole(N, dur, [c[1] for c in comps], [c[1]^T_PERIOD for c in comps], P_evac9,
                [c[3] for c in comps], [c[5] for c in comps], free_quota, copy(DAILY_PENALTY))
end

"""
    build_instance(n_poles; n_years=20, free_quota=FREE_QUOTA, name_suffix="")

Instance with `n_poles` poles, each being a copy of the simple pole. `free_quota = 0`
gives the simplified problem of `implemented_formulations.tex` (Section "Simplified
problem: no free-day quota"): `qrange(0) = 0:QUOTA_STEP:0 = {0}` collapses every pole's
(k, κ) to the single value 0, so no free day can ever be declared and `pole_penalty`'s
`free_day` branch is never taken -- the joint cost becomes exactly one unit of penalty per
day of ongoing maintenance per pole (since DAILY_PENALTY is uniformly 1), i.e. the sum,
over poles, of the number of days that pole is under maintenance. No change to the LP/MILP
code of fluid_lp_cg.jl, compact_lp.jl, fluid_cg_light.jl, fluid_cg_order2.jl or
lift_project.jl is needed to run this simplified problem: every method already runs on it
unchanged (this instance just makes their (k, κ) bookkeeping trivial), and it can be
selected by name exactly like the original instances.
"""
function build_instance(n_poles::Int; n_years::Int=20, free_quota::Int = FREE_QUOTA,
                        name_suffix::String = "", simplified::Bool = false)
    # full model: the 9 components of Table "tab:component-parameters"; simplified model: the 7 components above
    poles = simplified ? [build_simple_pole(; free_quota = free_quota, simplified = true) for _ in 1:n_poles] :
                         [full_model_pole(; free_quota = free_quota) for _ in 1:n_poles]
    names = Dict(1 => "one_pole", 2 => "two_poles", 3 => "three_poles")
    return Instance(get(names, n_poles, "$(n_poles)_poles") * name_suffix, n_poles, poles,
                    1.0, T_PERIOD, MARGIN, n_years, simplified)
end

instance_one_pole    = build_instance(1)
instance_two_poles   = build_instance(2)
instance_three_poles = build_instance(3)

# Simplified problem (Section "Simplified problem: no free-day quota" of
# implemented_formulations.tex): same poles/components/technician shares/repair
# durations/replacement costs, no free-day quota (free_quota = 0). Cost = Σ_m c_m(x_m, a_m)
# (failure penalties + replacement costs, unchanged) + Σ_p (number of days pole p is under
# maintenance) -- exactly the decomposable-MDP formalism of Section 2 of the paper, with no
# (k, κ) wrinkle. `simplified = true` additionally removes within-period degradation (Section
# "Simplified problem: no within-period transition" of implemented_formulations.tex): a
# component that is not maintained keeps its entering state for the whole period (no more
# day-by-day P_daily sampling in simulation.jl), and only transitions between periods, via
# P_period, exactly as the fluid LP itself already assumed. failure_cost_simplified
# (fluid_lp_cg.jl) computes δ_m(x) to match: the cost of staying in state x for the whole
# period, instead of failure_cost's day-by-day expectation.
instance_one_pole_simple    = build_instance(1; free_quota = 0, name_suffix = "_simple", simplified = true)
instance_two_poles_simple   = build_instance(2; free_quota = 0, name_suffix = "_simple", simplified = true)
instance_three_poles_simple = build_instance(3; free_quota = 0, name_suffix = "_simple", simplified = true)

instance_four_poles  = build_instance(4)    # named "4_poles"
instance_five_poles  = build_instance(5)    # named "5_poles"
instance_ten_poles   = build_instance(10)   # named "10_poles"

instances = [instance_one_pole, instance_two_poles, instance_three_poles, instance_four_poles, instance_five_poles, instance_ten_poles,
             instance_one_pole_simple, instance_two_poles_simple, instance_three_poles_simple]

"""
    pole_penalty(pole, state, ongoing_maintenance, free_day, τ)

Penalty of one pole on day τ of a period, due to the capacity reduction.
`state[c]` is the degradation state of component c, `ongoing_maintenance[c]` is true if
c is under maintenance on day τ, and `free_day` is true if τ is a penalty-free day.
"""
function pole_penalty(pole::Pole, state, ongoing_maintenance, free_day::Bool, τ::Int)
    C_pole = length(pole.n)
    if any(ongoing_maintenance)
        capacity_loss = 100.0                # the pole is shut down during maintenance
        return free_day ? 0.0 : pole.daily_penalty[τ] * capacity_loss / 100
    end
    capacity = minimum(pole.P_evac[c, state[c]] for c in 1:C_pole)
    return pole.daily_penalty[τ] * (100.0 - capacity) / 100    # failures reduce capacity, never free
end

"""
    instance_penalty(inst, states, ongoing_maintenance, free_days, τ)

Total penalty on day τ: sum over poles of the pole penalties.
"""
function instance_penalty(inst::Instance, states, ongoing_maintenance, free_days, τ::Int)
    return sum(pole_penalty(inst.poles[k], states[k], ongoing_maintenance[k], free_days[k], τ)
               for k in 1:inst.n_poles)
end
