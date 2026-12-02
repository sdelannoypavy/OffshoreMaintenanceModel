# horizon_test.jl
#
# Is a fluid horizon of 12 periods long enough? Decision of JFLP (argmax of the weights of the first-step columns,
# i.e. the decision of the fluid policy) from a sample of representative states, for several horizons H, with the
# parameters of section 6.7 of coupling_analysis.tex (repairs from day 1, quota renewed every 2 years).
#
#   sample : julia --project=. paper_experiment/horizon_test.jl sample <campaign dir> <n per position, one pole>
#            <n per position, three poles> <out dir>
#   solve  : julia --project=. paper_experiment/horizon_test.jl solve <one_pole|three_poles> <sample.csv> <first> <last>
#            <H list, e.g. 12,18,24,36> <out.csv>
#
# Sample. The states are drawn from the periods actually visited in the one-pole campaign of section 6.7 (periods.csv
# files, one row per period of a simulated scenario), stratified over the position in the quota cycle (12 periods), at
# periods t <= 84 so that a horizon of 36 periods stays inside the 120 periods. A three-pole state is made of the
# states of three one-pole scenarios at the same period (the poles are coupled only by the technicians).
# Solve. One pole by enumeration (solve_fluid_enum_paper), three poles by column generation (solve_fluid_cg_paper),
# as in the campaign, every decision from scratch (no pool of columns), one Gurobi thread (GUROBI_THREADS=1).

const D = "C:/Users/sodel/MultiHorizonMaintenanceModel/paper_experiment"
using Printf, Random

if ARGS[1] == "sample"
    dir, n1, n3, out = ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4]), ARGS[5]
    mkpath(out)
    rows = Dict{Int,Vector{Tuple{Int,String,String}}}()   # period -> (scenario, states, quota)
    for f in readdir(dir)
        occursin(r"^one_pole_fluid_enum_\d+_periods\.csv$", f) || continue
        for l in readlines(joinpath(dir, f))[2:end]
            c = split(l, ","); length(c) >= 13 || continue
            t = parse(Int, c[4]); t <= 84 || continue
            push!(get!(rows, t, Tuple{Int,String,String}[]), (parse(Int, c[3]), c[5], c[6]))
        end
    end
    rng = MersenneTwister(2026)
    open(joinpath(out, "sample_one_pole.csv"), "w") do io
        println(io, "i,period,t0_cyc,state,quota,scenario")
        i = 0
        for pos in 1:12
            pool = [(t, r) for t in pos:12:84 for r in rows[t]]
            for (t, r) in pool[randperm(rng, length(pool))[1:n1]]
                i += 1; @printf(io, "%d,%d,%d,%s,%s,%d\n", i, t, pos, r[2], r[3], r[1])
            end
        end
    end
    open(joinpath(out, "sample_three_poles.csv"), "w") do io
        println(io, "i,period,t0_cyc,state,quota,scenario")
        i = 0
        for pos in 1:12, _ in 1:n3
            t = rand(rng, pos:12:84)
            rs = rows[t][randperm(rng, length(rows[t]))[1:3]]   # three different scenarios
            i += 1
            @printf(io, "%d,%d,%d,%s,%s,%s\n", i, t, pos, join([r[2] for r in rs], "-"), join([r[3] for r in rs], "-"),
                    join([r[1] for r in rs], "/"))
        end
    end
    println("done")
    exit()
end

include(joinpath(D, "instances.jl")); include(joinpath(D, "fluid_lp_cg.jl"))
include(joinpath(D, "fluid_cg_paper.jl")); include(joinpath(D, "fluid_enum_paper.jl")); include(joinpath(D, "simulation.jl"))
haskey(ENV, "GUROBI_THREADS") && Gurobi.GRBsetintparam(GRB_ENV, "Threads", parse(Int, ENV["GUROBI_THREADS"]))

name, src, first_i, last_i, out = ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]), ARGS[7]
Hs = parse.(Int, split(ARGS[6], ","))
fd = build_fluid_data(Dict(i.name => i for i in instances)[name])
# components ordered by pole (the three-pole states are concatenations of one-pole states)
@assert issorted(fd.pole_of)
solve(x, k, t0, H) = name == "one_pole" ? solve_fluid_enum_paper(fd, x, k, t0, H) : solve_fluid_cg_paper(fd, x, k, t0, H)
rows = [split(l, ",") for l in readlines(src)[2:end]]
rows = [r for r in rows if first_i <= parse(Int, r[1]) <= last_i]
let r = rows[1]   # warm-up (compilation), not recorded
    solve(parse.(Int, split(r[4], "-")), parse.(Int, split(r[5], "-")), parse(Int, r[3]), 2)
end
done = Set{Tuple{Int,Int}}()
isfile(out) && for l in readlines(out)[2:end]; c = split(l, ","); push!(done, (parse(Int, c[1]), parse(Int, c[2]))); end
for H in Hs, r in rows   # horizon first, so that the short horizons are complete first
    i = parse(Int, r[1]); (i, H) in done && continue
    x = parse.(Int, split(r[4], "-")); k = parse.(Int, split(r[5], "-")); t0 = parse(Int, r[3])
    col, info = solve(x, k, t0, H)
    append_csv(out, "i,H,time,lp_value,start,free_days",
               @sprintf("%d,%d,%.3f,%.8f,%s,%s", i, H, info.time, info.lp_value, join(col.start, "-"),
                        join([join(f, " ") for f in col.free_days], "/")))
    @printf("state %d H %d  %.1fs  LP %.4f  start %s\n", i, H, info.time, info.lp_value, join(col.start, "-")); flush(stdout)
end
println("done")
