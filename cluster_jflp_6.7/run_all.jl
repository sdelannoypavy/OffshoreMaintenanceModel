# Runs all the chunks of scenarios 1..1000, <n> chunks at a time (one process and one Gurobi thread per chunk).
#   from a terminal :  julia run_all.jl <n> [one_pole] [three_poles]
#   from Julia      :  include("run_all.jl"); run_all(<n>)
# Chunks of 50 scenarios for one_pole (20 chunks) and of 10 for three_poles (100 chunks), three_poles first since
# they are the longest. A chunk already finished ("done" in its .out) is skipped, an interrupted chunk resumes.
const N_SCEN = 1000
const CHUNK = Dict("one_pole" => 50, "three_poles" => 10)
const METHOD = Dict("one_pole" => "fluid_enum", "three_poles" => "fluid_cg")

function run_all(n::Int; instances = ["three_poles", "one_pole"])
    dir = @__DIR__
    finished(i, f) = (o = joinpath(dir, "results", "$(i)_$(METHOD[i])_$(f).out");
                      isfile(o) && any(==("done"), readlines(o)))
    jobs = [(i, f, min(f + CHUNK[i] - 1, N_SCEN)) for i in instances for f in 1:CHUNK[i]:N_SCEN if !finished(i, f)]
    println("$(length(jobs)) chunks to run, $n at a time"); flush(stdout)
    asyncmap(jobs; ntasks = n) do (i, f, l)
        t = time()
        ok = success(`sh $(joinpath(dir, "run_chunk.sh")) $i $f $l`)
        println("$(i) $(f)..$(l) ", ok ? "done" : "FAILED (see results/$(i)_$(METHOD[i])_$(f).err)",
                " after $(round((time() - t) / 3600, digits = 2)) h"); flush(stdout)
    end
    println("all chunks finished")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_all(parse(Int, ARGS[1]); instances = length(ARGS) > 1 ? ARGS[2:end] : ["three_poles", "one_pole"])
end
