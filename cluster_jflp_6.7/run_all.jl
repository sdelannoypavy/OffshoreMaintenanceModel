# Runs all the chunks of scenarios 1..1000 of a test, <n> chunks at a time (one process and one Gurobi thread per
# chunk).
#   from a terminal :  julia run_all.jl <test> <n> [one_pole] [two_poles] [three_poles] [5_poles]
#   e.g. five substations only: julia run_all.jl 6.6 20 5_poles
#   e.g. simplified model of Section 5.2, one substation: julia run_all.jl paper 10 one_pole_simplified
#   e.g. horizon of 12 periods, three substations, scenarios 1..200: N_SCEN=200 julia run_all.jl 6.6H12 20 three_poles
#   from Julia      :  include("run_all.jl"); run_all("6.6", <n>)
# test = paper (model of paper_final.tex), paperR1.5 (paper with a workforce of 1.5), paperK0 (paper without quota), paperK15 (paper with K0 = 15), paperK45 (paper with K0 = 45),
# paperH9, paperH12 (paper with a fluid horizon of 9 or 12 periods), 6.6, 6.6H12 or 6.7 (parameters in run_chunk.sh). Without instances: three_poles, two_poles and one_pole, the
# longest first. A chunk already finished ("done" in its .out) is skipped, an interrupted chunk resumes.
# Scenarios 1..N_SCEN, 1000 by default (environment variable N_SCEN).
const N_SCEN = parse(Int, get(ENV, "N_SCEN", "1000"))
const METHOD0 = Dict("one_pole" => "fluid_enum", "two_poles" => "fluid_cg", "three_poles" => "fluid_cg", "5_poles" => "fluid_cg")
# the simplified instances (suffix _simplified, Section 5.2 of the paper) use the method and the chunks of their
# full-model counterpart
base(i) = replace(i, "_simplified" => "")
const METHOD = merge(METHOD0, Dict(k * "_simplified" => v for (k, v) in METHOD0))
# scenarios per chunk: with the horizon of 12 periods of 6.7, a three-substation decision takes about a minute,
# with the horizon of 6 periods of 6.6 a few seconds
const CHUNK = Dict("paper" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "paperR1.5" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "paperK0" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "paperK15" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "paperK45" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "paperH9" => Dict("one_pole" => 50, "two_poles" => 10, "three_poles" => 10, "5_poles" => 5),
                   "paperH12" => Dict("one_pole" => 50, "two_poles" => 10, "three_poles" => 10, "5_poles" => 5),
                   "6.6" => Dict("one_pole" => 50, "two_poles" => 25, "three_poles" => 20, "5_poles" => 10),
                   "6.6H12" => Dict("one_pole" => 50, "two_poles" => 10, "three_poles" => 10, "5_poles" => 5),
                   "6.7" => Dict("one_pole" => 50, "two_poles" => 10, "three_poles" => 10, "5_poles" => 5))
const FOLDER = Dict("paper" => "results_paper", "paperR1.5" => "results_paper_R1.5", "paperK0" => "results_paper_K0", "paperK15" => "results_paper_K15", "paperK45" => "results_paper_K45", "paperH9" => "results_paper_H9", "paperH12" => "results_paper_H12", "6.6" => "results_6.6", "6.6H12" => "results_6.6_H12", "6.7" => "results")

function run_all(test::String, n::Int; instances = ["three_poles", "two_poles", "one_pole"])
    haskey(CHUNK, test) || error("test: paper, paperR1.5, paperK0, paperK15, paperK45, paperH9, paperH12, 6.6, 6.6H12 or 6.7")
    dir = @__DIR__
    out(i, f) = joinpath(dir, FOLDER[test], "$(i)_$(METHOD[i])_$(f).out")
    finished(i, f) = isfile(out(i, f)) && any(==("done"), readlines(out(i, f)))
    jobs = [(i, f, min(f + CHUNK[test][base(i)] - 1, N_SCEN)) for i in instances for f in 1:CHUNK[test][base(i)]:N_SCEN
            if !finished(i, f)]
    println("test $test: $(length(jobs)) chunks to run, $n at a time"); flush(stdout)
    asyncmap(jobs; ntasks = n) do (i, f, l)
        t = time()
        ok = success(`sh $(joinpath(dir, "run_chunk.sh")) $test $i $f $l`)
        println("$(i) $(f)..$(l) ", ok ? "done" : "FAILED (see $(FOLDER[test])/$(i)_$(METHOD[i])_$(f).err)",
                " after $(round((time() - t) / 3600, digits = 2)) h"); flush(stdout)
    end
    println("all chunks finished")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_all(ARGS[1], parse(Int, ARGS[2]);
            instances = length(ARGS) > 2 ? ARGS[3:end] : ["three_poles", "two_poles", "one_pole"])
end
