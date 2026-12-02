# Histograms of the tests of section 6 of coupling_analysis.tex, for one and three substations:
#   (a) penalty-free days declared, by period of the year (mean number of days per substation and per year);
#   (b) size of the groups of repairs carried out on overlapping days on the same substation (share of the repairs
#       in a group of each size);
#   (c) number of repairs in the same period, on any substation (share of the periods with at least one repair).
#
# Usage:
#   julia paper_experiment/group_histograms.jl <results folder> <output.pdf> [title]
# e.g.
#   julia paper_experiment/group_histograms.jl paper_experiment/results/coupling_test/par7 plots/histograms/par7.pdf
#
# Reads <folder>/one_pole_fluid_enum_*_periods.csv and <folder>/three_poles_fluid_cg_*_periods.csv. Only the
# complete scenarios (120 periods) are counted. Writes a standalone pgfplots file next to the output and compiles it.
# Assumes the 7-component substation of the tests (repair durations below).

const DUR = [30, 15, 15, 30, 30, 15, 15]   # repair duration d_m (days) of the 7 components
const M = length(DUR)
const PERIODS_PER_YEAR = 6
const T = 120

length(ARGS) >= 2 || error("usage: group_histograms.jl <folder> <output.pdf> [title]")
folder = ARGS[1]; out_pdf = abspath(ARGS[2]); title = length(ARGS) >= 3 ? ARGS[3] : ""

splitints(s) = isempty(s) ? Int[] : parse.(Int, split(s, "-"))

"Rows (scenario, period) => columns of the complete scenarios of an instance and method."
function load(instance, method)
    rows = Dict{Tuple{Int,Int},Vector{String}}()
    for f in readdir(folder)
        (startswith(f, "$(instance)_$(method)_") && endswith(f, "_periods.csv")) || continue
        for line in eachline(joinpath(folder, f))
            occursin('\0', line) && continue
            c = split(line, ",")
            (length(c) < 13 || c[1] == "method") && continue
            key = (parse(Int, c[3]), parse(Int, c[4]))
            haskey(rows, key) || (rows[key] = String.(c))
        end
    end
    n = Dict{Int,Int}()
    for (s, _) in keys(rows); n[s] = get(n, s, 0) + 1; end
    complete = Set(s for (s, k) in n if k == T)
    return Dict(k => v for (k, v) in rows if k[1] in complete), length(complete)
end

"Sizes of the groups of overlapping repairs (intervals [a, b]): connected components of the overlap graph."
function overlap_groups(iv::Vector{Tuple{Int,Int}})
    isempty(iv) && return Int[]
    sort!(iv)
    sizes = Int[]; size = 1; reach = iv[1][2]
    for (a, b) in iv[2:end]
        if a <= reach
            size += 1; reach = max(reach, b)
        else
            push!(sizes, size); size = 1; reach = b
        end
    end
    push!(sizes, size)
    return sizes
end

function stats(instance, method)
    rows, ns = load(instance, method)
    free = zeros(PERIODS_PER_YEAR)
    same_days = Dict{Int,Int}(); same_period = Dict{Int,Int}()
    n_poles = 0
    for ((s, t), r) in rows
        nfree = splitints(r[9]); n_poles = length(nfree)
        free[(t - 1) % PERIODS_PER_YEAR + 1] += sum(nfree)
        maint = splitints(r[7]); starts = splitints(r[8])
        isempty(maint) && continue
        same_period[length(maint)] = get(same_period, length(maint), 0) + 1
        for p in 1:n_poles
            iv = [(starts[i], starts[i] + DUR[(m - 1) % M + 1] - 1) for (i, m) in enumerate(maint) if (m - 1) ÷ M + 1 == p]
            for g in overlap_groups(iv)
                same_days[g] = get(same_days, g, 0) + g   # weighted by the size: share of the repairs
            end
        end
    end
    years = T / PERIODS_PER_YEAR
    free ./= ns * n_poles * years
    share(d) = (tot = sum(values(d)); Dict(k => 100 * v / tot for (k, v) in d))
    return (ns = ns, free = free, same_days = share(same_days), same_period = share(same_period))
end

one = stats("one_pole", "fluid_enum")
three = stats("three_poles", "fluid_cg")
println("$(folder): $(one.ns) scenarios with one substation, $(three.ns) with three")
println("  free days per substation and per year, by period: one ", round.(one.free; digits = 2), "  three ", round.(three.free; digits = 2))
for (name, k) in (("same days, same substation", :same_days), ("same period", :same_period))
    d1 = getfield(one, k); d3 = getfield(three, k)
    ks = sort(collect(union(keys(d1), keys(d3))))
    println("  $name (% of repairs or periods): ", join(["$k: $(round(get(d1, k, 0.0); digits = 1)) / $(round(get(d3, k, 0.0); digits = 1))" for k in ks], "  "))
end

# ---------------------------------------------------------------- pgfplots
coords(v::Vector) = join(["($i,$(round(x; digits = 3)))" for (i, x) in enumerate(v)], " ")
coords(d::Dict, ks) = join(["($k,$(round(get(d, k, 0.0); digits = 3)))" for k in ks], " ")
kmax_days = max(3, maximum(union(keys(one.same_days), keys(three.same_days))))
kmax_period = max(4, maximum(union(keys(one.same_period), keys(three.same_period))))
months = "{Jan--Feb},{Mar--Apr},{May--Jun},{Jul--Aug},{Sep--Oct},{Nov--Dec}"

tex = """
\\documentclass[border=4pt]{standalone}
\\usepackage[T1]{fontenc}
\\usepackage{lmodern}
\\usepackage{pgfplots}
\\usepgfplotslibrary{groupplots}
\\pgfplotsset{compat=1.17}
\\definecolor{onecol}{RGB}{140,200,235}
\\definecolor{threecol}{RGB}{250,170,100}
\\begin{document}
\\begin{tikzpicture}
\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.6cm}, width=6cm, height=4.6cm, ybar,
  ymin=0, enlarge x limits=0.12, tick label style={font=\\scriptsize}, label style={font=\\small},
  title style={font=\\small}, area legend, legend style={font=\\scriptsize, at={(0.97,0.97)}, anchor=north east},
  /pgf/bar width=5pt, ymajorgrids, grid style={gray!25}]
\\nextgroupplot[title={Penalty-free days declared}, ylabel={days per substation and year},
  xtick={1,...,6}, xticklabels={$months}, x tick label style={rotate=45, anchor=east}]
\\addplot[fill=onecol, draw=black, line width=0.3pt] coordinates {$(coords(one.free))};
\\addplot[fill=threecol, draw=black, line width=0.3pt] coordinates {$(coords(three.free))};
\\nextgroupplot[title={Repairs on the same days}, ylabel={\\% of the repairs}, xlabel={group size (same substation)},
  xtick={1,...,$kmax_days}, xmin=0.5, xmax=$(kmax_days + 0.5), enlarge x limits=false]
\\addplot[fill=onecol, draw=black, line width=0.3pt] coordinates {$(coords(one.same_days, 1:kmax_days))};
\\addplot[fill=threecol, draw=black, line width=0.3pt] coordinates {$(coords(three.same_days, 1:kmax_days))};
\\legend{one substation, three substations}
\\nextgroupplot[title={Repairs in the same period}, ylabel={\\% of the periods with a repair},
  xlabel={repairs in the period (all substations)}, xtick={1,...,$kmax_period}, xmin=0.5, xmax=$(kmax_period + 0.5), enlarge x limits=false]
\\addplot[fill=onecol, draw=black, line width=0.3pt] coordinates {$(coords(one.same_period, 1:kmax_period))};
\\addplot[fill=threecol, draw=black, line width=0.3pt] coordinates {$(coords(three.same_period, 1:kmax_period))};
\\end{groupplot}
\\end{tikzpicture}
\\end{document}
"""
mkpath(dirname(out_pdf))
texfile = splitext(out_pdf)[1] * ".tex"
write(texfile, tex)
cd(dirname(texfile)) do
    run(pipeline(`pdflatex -interaction=nonstopmode $(basename(texfile))`, stdout = devnull))
    for ext in (".aux", ".log"); rm(splitext(basename(texfile))[1] * ext; force = true); end
end
println("written $out_pdf")
