#!/bin/sh
# Simulates scenarios <first>..<last> of JFLP on <instance> with the parameters of section <test> of
# coupling_analysis.tex. Usage: ./run_chunk.sh <test> <instance> <first> <last>
#   test     : paper (model of paper_final.tex), paperR<w> (paper with a workforce R = <w>, e.g. paperR2), paperK0 (paper
#              without quota of penalty-free days, K0 = 0), paperK15 (paper with K0 = 15), paperK45 (paper with K0 = 45), paperH9, paperH12 (paper with a fluid horizon of 9 or 12
#              periods), paperMTBF<f> (paper with every MTBF multiplied by <f>, e.g. paperMTBF0.75), 6.6, 6.6H12
#              (parameters of 6.6 with a fluid horizon of 12 periods) or 6.7
#   instance : one_pole (enumeration, fluid_enum), two_poles, three_poles or 5_poles (column generation, fluid_cg),
#              or the same names with the suffix _simplified for the simplified model of Section 5.2 of the paper
#              (parameters of the full model, no quota, separable cost), e.g. one_pole_simplified
# Results of 6.7 in results/, of 6.6 in results_6.6/ (separate folders: the decisions stored in the policy files
# depend on the parameters and must never be shared between the two tests), as
# <instance>_<method>_<first>_{periods,solves,policy}.csv, log in .out/.err.
# A chunk that is run again keeps its finished scenarios and its decisions already computed. The chunks of the same
# test and instance share their decisions through the policy files of their folder.
cd "$(dirname "$0")" || exit 1
TEST=$1; INSTANCE=$2; FIRST=$3; LAST=$4
# METHOD=fluid_cg_split (environment variable) for DLP (CG) with κ out of the columns (src/fluid_cg_split.jl, faster
# with K0 = 45, same LP). METHOD=compact (environment variable) for CDLP, with the schedule of least true cost (COMPACT_SCHEDULE=best) as in
# the paper. Otherwise fluid_enum on one substation and fluid_cg on more.
if [ -z "$METHOD" ]; then
case $INSTANCE in one_pole|one_pole_simplified) METHOD=fluid_enum ;;
  two_poles|three_poles|5_poles|two_poles_simplified|three_poles_simplified|5_poles_simplified) METHOD=fluid_cg ;;
  *) echo "instance: one_pole, two_poles, three_poles or 5_poles, possibly with the suffix _simplified"; exit 1 ;; esac
fi
[ "$METHOD" = compact ] && export COMPACT_SCHEDULE=${COMPACT_SCHEDULE:-best}
# at most 200 columns kept in every pool of columns between two decisions (as in the HPC runs of the paper), so that
# the restricted master problem does not grow over the run, unless COLUMN_POOL_MAX is already set
export COLUMN_POOL_MAX=${COLUMN_POOL_MAX:-200}
# common to both tests: repairs from day 1 (penalty-free days only from day 16), steps of 15 days, a maintained
# component then moves like a component in state 1 without maintenance, fire protection cost 0.1, no ban on
# simultaneous repairs on a substation, 7 components (6 and 8 dropped), one Gurobi thread per simulation
export FIRST_START_DAY=1 MAINTAINED_AS_STATE1=1 FIRE_PROTECTION_COST=0.1 GUROBI_THREADS=1 QUOTA_STEP=15 \
       SEQUENTIAL_POLE=0 DROP_COMPONENTS=6,8 MTBF_FULL=59,21.5,21.5,21.5,10,3333,61,4762,10
case $TEST in
  # model of paper_final.tex since 2026-12-04 (parameters of 6.6, local cost (60 - max(kappa, d)) l, binomial fans)
  paper) export QUOTA_RENEWAL_YEARS=1 FLUID_H=6; R=results_paper ;;
  # as paper, with a workforce of <w> instead of 1 (more technicians shared by the region), e.g. paperR1.5, paperR2
  paperR*) W=${TEST#paperR}; export QUOTA_RENEWAL_YEARS=1 FLUID_H=6 WORKFORCE=$W; R=results_paper_R$W ;;
  # as paper, without quota of penalty-free days (K0 = 0)
  paperK0) export QUOTA_RENEWAL_YEARS=1 FLUID_H=6 FREE_QUOTA=0; R=results_paper_K0 ;;
  # as paper, with an annual quota of 15 penalty-free days (K0 = 15)
  paperK15) export QUOTA_RENEWAL_YEARS=1 FLUID_H=6 FREE_QUOTA=15; R=results_paper_K15 ;;
  # as paper, with an annual quota of 45 penalty-free days (K0 = 45, all the declarable days 16 to 60)
  paperK45) export QUOTA_RENEWAL_YEARS=1 FLUID_H=6 FREE_QUOTA=45; R=results_paper_K45 ;;
  # as paper, with a fluid horizon of 12 periods (two years) instead of 6
  paperH12) export QUOTA_RENEWAL_YEARS=1 FLUID_H=12; R=results_paper_H12 ;;
  # as paper, with a fluid horizon of 9 periods
  paperH9) export QUOTA_RENEWAL_YEARS=1 FLUID_H=9; R=results_paper_H9 ;;
  # as paper, with every MTBF multiplied by <f> (paperMTBF0.75: MTBFs lowered by 25 %)
  paperMTBF*) F=${TEST#paperMTBF}
    export QUOTA_RENEWAL_YEARS=1 FLUID_H=6 MTBF_FULL=$(echo 59,21.5,21.5,21.5,10,3333,61,4762,10 | awk -F, -v f=$F '{for (i = 1; i <= NF; i++) printf "%s%g", (i > 1 ? "," : ""), $i * f}')
    R=results_paper_MTBF$F ;;
  6.6) export QUOTA_RENEWAL_YEARS=1 FLUID_H=6;  R=results_6.6 ;;   # quota renewed every year, horizon of one year
  6.6H12) export QUOTA_RENEWAL_YEARS=1 FLUID_H=12; R=results_6.6_H12 ;;   # as 6.6, with a horizon of two years
  6.7) export QUOTA_RENEWAL_YEARS=2 FLUID_H=12; R=results ;;       # quota renewed every 2 years, horizon of 2 years
  *) echo "test: paper, paperR<w>, paperK0, paperK15, paperK45, paperH9, paperH12, paperMTBF<f>, 6.6, 6.6H12 or 6.7"; exit 1 ;;
esac
# five substations: no sharing of the decisions between chunks (a state almost never comes back, and the policy files
# would grow to the decisions of all the chunks), unless SHARE_POLICY is already set
case $INSTANCE in 5_poles*) export SHARE_POLICY=${SHARE_POLICY:-0} ;; esac
# Julia installed with juliaup in the home (HPC cluster without a Julia module): make it visible to the SLURM tasks,
# which do not always read ~/.bashrc
[ -d "$HOME/.juliaup/bin" ] && export PATH="$HOME/.juliaup/bin:$PATH"
# personal Gurobi license (academic named-user license), if present
# license of this machine first (home shared by the clustern machines, licenses tied to a host): ~/gurobi_<host>.lic
if [ -f "$HOME/gurobi_$(hostname -s).lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi_$(hostname -s).lic
elif [ -f "$HOME/gurobi.lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi.lic; fi
mkdir -p $R
P=$R/${INSTANCE}_${METHOD}_${FIRST}
rm -f ${P}_solving.txt
julia --project=. src/sim_range.jl $METHOD $INSTANCE $FIRST $LAST $P >> $P.out 2>> $P.err
