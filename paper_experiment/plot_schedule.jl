# Maintenance schedule of one simulated scenario over the whole horizon, in the spirit of Figure 1b of paper.tex.
#
# Usage:
#   julia paper_experiment/plot_schedule.jl <results folder> <instance> <method> <scenario> <output.pdf> [years per panel]
# e.g.
#   julia paper_experiment/plot_schedule.jl paper_experiment/results/coupling_test/par7 one_pole fluid_enum 1 schedule.pdf
#
# Reads <folder>/<instance>_<method>_*_periods.csv (one row per period: states, quota, maintained components, start
# days, number of declared free days, ...) and, for the position of the declared penalty-free days, which are not in
# the periods file, the policy caches <folder>/<instance>_<method>_*_policy.csv (key: state, quota, t0_cyc,
# horizon). Writes a standalone TikZ file next to the output and compiles it with pdflatex.
#
# For every pole, one row per component. On each row:
#   - background: degradation level of the component at the start of the period, from white (state 1) to dark gray
#     (state N_m - 1), red in the failed state N_m;
#   - bar: repair of the component, from its start day, for d_m days, blue if all its days are declared
#     penalty-free, orange otherwise;
#   - light blue band across the rows of a pole: days declared penalty-free on that pole.
# The time axis is split into panels of `years per panel` years (default 5).
#
# Assumes the 7-component substation of the tests of coupling_analysis.tex (DROP_COMPONENTS=6,8): N_m, d_m and the
# capacity of each state below. Change COMPONENTS for another configuration.

const T_PERIOD = 60
const PERIODS_PER_YEAR = 6
const LEAD = 15

# (name, number of states, repair duration in days, capacities (%) per state)
full_cap(N) = [x < N ? 100.0 : 0.0 for x in 1:N]
const COMPONENTS = [
    ("Converter",            12, 30, full_cap(12)),
    ("Water circuit",         3, 15, full_cap(3)),
    ("Fans",                  8, 15, [100.0, 100.0, 100.0, 80.0, 60.0, 40.0, 20.0, 0.0]),
    ("Pump system 1",            3, 30, [100.0, 90.0, 0.0]),
    ("Pump system 2",            3, 30, [100.0, 90.0, 0.0]),
    ("Cooling system",       3, 15, full_cap(3)),
    ("Fire protection",       3, 15, full_cap(3)),
]

length(ARGS) >= 5 || error("usage: plot_schedule.jl <folder> <instance> <method> <scenario> <output.pdf> [years per panel]")
folder, instance, method = ARGS[1], ARGS[2], ARGS[3]
scenario = parse(Int, ARGS[4])
out_pdf = abspath(ARGS[5])
years_per_panel = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 5
H = parse(Int, get(ENV, "FLUID_H", "6"))
QUOTA_CYCLE = PERIODS_PER_YEAR * parse(Int, get(ENV, "QUOTA_RENEWAL_YEARS", "1"))

# ---------------------------------------------------------------- data
splitints(s) = isempty(s) ? Int[] : parse.(Int, split(s, "-"))
files(suffix) = [joinpath(folder, f) for f in readdir(folder)
                 if startswith(f, "$(instance)_$(method)_") && endswith(f, suffix)]

rows = Dict{Int,Vector{String}}()
for f in files("_periods.csv"), line in eachline(f)
    occursin('\0', line) && continue
    c = split(line, ",")
    (length(c) < 13 || c[1] == "method" || parse(Int, c[3]) != scenario) && continue
    rows[parse(Int, c[4])] = String.(c)
end
T = maximum(keys(rows); init = 0)
T == 0 && error("scenario $scenario not found")
all(t -> haskey(rows, t), 1:T) || error("scenario $scenario is incomplete")

policy = Dict{String,String}()   # "state,quota,t0_cyc,horizon,start" => free days
for f in files("_policy.csv"), line in eachline(f)
    occursin('\0', line) && continue
    c = split(line, ",")
    (length(c) < 6 || c[1] == "state") && continue
    policy[join(c[1:5], ",")] = c[6]
end

n_poles = length(splitints(rows[1][6]))
M = length(splitints(rows[1][5])) ÷ n_poles
M == length(COMPONENTS) || error("$M components per pole, COMPONENTS describes $(length(COMPONENTS))")

quota = Dict{Int,Vector{Int}}()
state = Dict{Int,Vector{Int}}(); repairs = []; free = Dict{Tuple{Int,Int},Vector{Int}}()  # (t, pole) => days
n_missing = 0
for t in 1:T
    r = rows[t]
    state[t] = splitints(r[5]); quota[t] = splitints(r[6])
    maint = splitints(r[7]); starts = splitints(r[8]); nfree = splitints(r[9])
    # position of the declared days, from the policy cache
    start_vec = zeros(Int, n_poles * M); start_vec[maint] .= starts
    key = join([r[5], r[6], string((t - 1) % QUOTA_CYCLE + 1), string(min(H, T - t + 1)), join(start_vec, "-")], ",")
    fd = get(policy, key, nothing)
    if isnothing(fd) && any(>(0), nfree)
        global n_missing += 1
    end
    # Without the policy cache, the declared days of pole p are drawn as one block starting at the earliest repair of p
    # that starts after the lead time (or at day LEAD+1 if there is none), shifted back to end by day T_PERIOD: the
    # periods file gives only their number, and a block placed before the repairs would wrongly look wasted.
    function guess(p, n)
        s = [starts[i] for (i, m) in enumerate(maint) if (m - 1) ÷ M + 1 == p && starts[i] > LEAD]
        s0 = min(isempty(s) ? LEAD + 1 : minimum(s), T_PERIOD - n + 1)
        return collect(max(s0, LEAD + 1):max(s0, LEAD + 1) + n - 1)
    end
    days_p = isnothing(fd) ? [guess(p, nfree[p]) for p in 1:n_poles] :
             [isempty(strip(s)) ? Int[] : parse.(Int, split(strip(s))) for s in split(fd, "/"; keepempty = true)]
    length(days_p) == n_poles || (days_p = [guess(p, nfree[p]) for p in 1:n_poles])
    for p in 1:n_poles
        length(days_p[p]) == nfree[p] || (days_p[p] = guess(p, nfree[p]))
        free[(t, p)] = days_p[p]
    end
    for (i, m) in enumerate(maint)
        p = (m - 1) ÷ M + 1; c = (m - 1) % M + 1
        d = COMPONENTS[c][3]
        covered = all(τ -> τ in free[(t, p)], starts[i]:starts[i]+d-1)
        push!(repairs, (t, p, c, starts[i], d, covered))
    end
end
n_missing > 0 && @warn "$n_missing periods: free days not found in the policy cache, drawn from the first repair of the pole after the lead time"

# ---------------------------------------------------------------- TikZ
panel_periods = years_per_panel * PERIODS_PER_YEAR
n_panels = cld(T, panel_periods)
W = 17.0                                   # panel width (cm)
dx = W / (panel_periods * T_PERIOD)        # cm per day
rh = 0.32                                  # row height (cm)
pole_gap = 0.25
qh = 2 * rh                               # height of the quota row
pole_h = M * rh + qh
panel_h = n_poles * pole_h + (n_poles - 1) * pole_gap
panel_gap = 1.0
fmt(x) = string(round(x; digits = 4))

io = IOBuffer()
println(io, raw"""\documentclass[tikz,border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\definecolor{freeblue}{RGB}{200,235,250}
\definecolor{repblue}{RGB}{140,200,235}
\definecolor{reporange}{RGB}{250,200,150}
\definecolor{quotacol}{RGB}{255,230,170}
\definecolor{quotaline}{RGB}{200,130,0}
\definecolor{failed}{RGB}{230,90,90}
\begin{document}
\begin{tikzpicture}[every node/.style={font=\scriptsize}]""")

for k in 1:n_panels
    t0 = (k - 1) * panel_periods            # periods t0+1 .. t0+panel_periods
    y0 = -(k - 1) * (panel_h + panel_gap)   # top of the panel
    tmax = min(T, t0 + panel_periods)
    x(t, τ) = ((t - t0 - 1) * T_PERIOD + τ - 1) * dx
    for p in 1:n_poles
        ytop = y0 - (p - 1) * (pole_h + pole_gap)
        ybot = ytop - pole_h
        yrow(c) = ytop - c * rh            # bottom of row c
        # degradation level of each component at the start of each period: state 1 (new) white, then darker and
        # darker gray up to state N-1, failed state N red. A repaired component is as good as new once its repair
        # ends: the background of a component maintained from a degraded state goes on until the end of its repair
        # (it shows around the repair bar), then the row is white.
        repair_end = Dict((t, c) => st + d for (t, pp, c, st, d, cov) in repairs if pp == p)
        for t in t0+1:tmax, c in 1:M
            s = state[t][(p - 1) * M + c]
            N = COMPONENTS[c][2]
            s == 1 && continue
            col = s == N ? "failed" : "black!$(round(Int, 10 + 50 * (s - 2) / max(N - 3, 1)))"
            τend = get(repair_end, (t, c), T_PERIOD + 1)
            println(io, "\\fill[$col] ($(fmt(x(t,1))),$(fmt(yrow(c)))) rectangle ($(fmt(x(t,τend))),$(fmt(yrow(c)+rh)));")
        end
        # declared penalty-free days, as maximal runs of consecutive days
        for t in t0+1:tmax
            days = sort(free[(t, p)]); isempty(days) && continue
            a = days[1]
            for i in 2:length(days)+1
                if i > length(days) || days[i] != days[i-1] + 1
                    println(io, "\\fill[freeblue, opacity=0.8] ($(fmt(x(t,a))),$(fmt(yrow(M)))) rectangle ($(fmt(x(t,days[i-1]+1))),$(fmt(ytop)));")
                    i <= length(days) && (a = days[i])
                end
            end
        end
        # grid: periods (dotted), years (solid)
        for t in t0+1:t0+panel_periods+1
            style = (t - 1) % PERIODS_PER_YEAR == 0 ? "gray!70" : "gray!40, densely dotted"
            println(io, "\\draw[$style] ($(fmt(x(t,1))),$(fmt(ybot))) -- ($(fmt(x(t,1))),$(fmt(ytop)));")
        end
        for c in 1:M-1
            println(io, "\\draw[gray!25] (0,$(fmt(yrow(c)))) -- ($(fmt(W)),$(fmt(yrow(c))));")
        end
        # repairs
        for (t, pp, c, st, d, covered) in repairs
            (pp == p && t0 < t <= tmax) || continue
            col = covered ? "repblue" : "reporange"
            println(io, "\\filldraw[fill=$col, draw=black, line width=0.3pt] ($(fmt(x(t,st))),$(fmt(yrow(c)+0.09))) rectangle ($(fmt(x(t,st+d))),$(fmt(yrow(c)+rh-0.09)));")
        end
        # remaining quota: quota at the start of the period, minus the declared days already passed, day by day
        K0 = maximum(quota[t][p] for t in 1:T)
        yq(v) = ybot + 0.04 + (qh - 0.1) * v / max(K0, 1)
        pts = String[]; vcur = nothing
        for t in t0+1:tmax
            q = quota[t][p]; fdays = free[(t, p)]
            for τ in 1:T_PERIOD
                v = q - count(d -> d < τ, fdays)                # remaining at the start of day τ
                v == vcur && continue
                isnothing(vcur) || push!(pts, "($(fmt(x(t,τ))),$(fmt(yq(vcur))))")   # horizontal step
                push!(pts, "($(fmt(x(t,τ))),$(fmt(yq(v))))")
                vcur = v
            end
        end
        if !isempty(pts)
            xend = fmt(x(tmax, T_PERIOD + 1))
            line = join(pts, " -- ") * " -- ($xend,$(fmt(yq(vcur))))"
            println(io, "\\fill[quotacol] ($(fmt(x(t0+1,1))),$(fmt(yq(0)))) -- $line -- ($xend,$(fmt(yq(0)))) -- cycle;")
            println(io, "\\draw[quotaline, line width=0.5pt] $line;")
        end
        println(io, "\\draw[gray!70] (0,$(fmt(yrow(M)))) -- ($(fmt(W)),$(fmt(yrow(M))));")
        for v in (0, K0)
            println(io, "\\node[anchor=west, font=\\tiny] at ($(fmt(W)),$(fmt(yq(v)))) {$v};")
        end
        println(io, "\\draw (0,$(fmt(ybot))) rectangle ($(fmt(W)),$(fmt(ytop)));")
        for c in 1:M
            println(io, "\\node[anchor=east, font=\\tiny] at (-0.05,$(fmt(yrow(c)+rh/2))) {$(COMPONENTS[c][1])};")
        end
        println(io, "\\node[anchor=east, font=\\tiny, align=right] at (-0.05,$(fmt(ybot+qh/2))) {Remaining quota\\\\(days)};")
        n_poles > 1 && println(io, "\\node[anchor=east] at (-2.3,$(fmt((ytop+ybot)/2))) {\$s=$p\$};")
    end
    # year labels below the panel
    ybot_panel = y0 - panel_h
    for yr in 0:years_per_panel
        t = t0 + yr * PERIODS_PER_YEAR + 1
        println(io, "\\node[below] at ($(fmt(x(t,1))),$(fmt(ybot_panel))) {$((k - 1) * years_per_panel + yr)};")
    end
end
ylast = -(n_panels - 1) * (panel_h + panel_gap) - panel_h - 0.45
println(io, "\\node[below] at ($(fmt(W/2)),$(fmt(ylast))) {years};")
yl = ylast - 0.6
println(io, """\\begin{scope}[shift={(0,$(fmt(yl)))}]
\\filldraw[fill=repblue, line width=0.3pt] (0,0) rectangle (0.5,0.2); \\node[anchor=west] at (0.55,0.1) {repair, no penalty};
\\filldraw[fill=reporange, line width=0.3pt] (3.9,0) rectangle (4.4,0.2); \\node[anchor=west] at (4.45,0.1) {repair with penalty};
\\fill[freeblue] (7.8,0) rectangle (8.3,0.2); \\node[anchor=west] at (8.35,0.1) {declared penalty-free days};
\\shade[left color=black!10, right color=black!60] (0,-0.45) rectangle (1.2,-0.25); \\node[anchor=west] at (1.25,-0.35) {degraded, state \$2\$ to \$N_m - 1\$, until the end of the repair};
\\fill[failed] (10.6,-0.45) rectangle (11.1,-0.25); \\node[anchor=west] at (11.15,-0.35) {failed};
\\fill[quotacol] (12.8,-0.45) rectangle (13.3,-0.25); \\draw[quotaline] (12.8,-0.25) -- (13.3,-0.25); \\node[anchor=west] at (13.35,-0.35) {remaining quota};
\\end{scope}""")
println(io, raw"\end{tikzpicture}")
println(io, raw"\end{document}")

tex = splitext(out_pdf)[1] * ".tex"
write(tex, String(take!(io)))
cd(dirname(tex)) do
    run(pipeline(`pdflatex -interaction=nonstopmode $(basename(tex))`, stdout = devnull))
end
cost = sum(parse(Float64, rows[t][10]) + parse(Float64, rows[t][11]) for t in 1:T)
println("scenario $scenario: $(length(repairs)) repairs ($(count(r -> !r[6], repairs)) with penalties), cost $(round(cost; digits = 2))")
println("written $out_pdf")
