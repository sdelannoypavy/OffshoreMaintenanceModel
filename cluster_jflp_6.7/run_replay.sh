#!/bin/sh
# Computing time of the first <n> decisions of a chunk of the simulations of test paper, replayed with four settings in
# parallel (four processes, one Gurobi thread each), see src/replay_policy.jl. Usage:
#   ./run_replay.sh <instance> <policy file> <n>
# e.g. ./run_replay.sh 5_poles results_paper/5_poles_fluid_cg_1_policy.csv 100
# Settings: pool  = pools of columns as in the simulations (unbounded),
#           pool200 = pools bounded to 200 columns (COLUMN_POOL_MAX=200),
#           nopool  = every decision from scratch,
#           pool200_milp = pools bounded to 200 columns, pricing by MILP.
# Results in replay/<instance>_<setting>.csv, summary at the end of replay/<instance>_<setting>.out.
# For R = 1.5, run it with WORKFORCE=1.5 and a policy file of results_paper_R1.5.
cd "$(dirname "$0")" || exit 1
INSTANCE=$1; POLICY=$2; N=$3
export FIRST_START_DAY=1 MAINTAINED_AS_STATE1=1 FIRE_PROTECTION_COST=0.1 GUROBI_THREADS=1 QUOTA_STEP=15 \
       SEQUENTIAL_POLE=0 DROP_COMPONENTS=6,8 MTBF_FULL=59,21.5,21.5,21.5,10,3333,61,4762,10 \
       QUOTA_RENEWAL_YEARS=1 FLUID_H=6
[ -d "$HOME/.juliaup/bin" ] && export PATH="$HOME/.juliaup/bin:$PATH"
if [ -f "$HOME/gurobi_$(hostname -s).lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi_$(hostname -s).lic
elif [ -f "$HOME/gurobi.lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi.lic; fi
mkdir -p replay
run() {  # <setting> <environment variables>
  S=$1; shift
  env "$@" julia --project=. src/replay_policy.jl $INSTANCE $POLICY $N replay/${INSTANCE}_$S.csv \
      > replay/${INSTANCE}_$S.out 2> replay/${INSTANCE}_$S.err &
}
run pool         POOL=1
run pool200      POOL=1 COLUMN_POOL_MAX=200
run nopool       POOL=0
run pool200_milp POOL=1 COLUMN_POOL_MAX=200 PRICING=milp
wait
tail -n 1 replay/${INSTANCE}_*.out
