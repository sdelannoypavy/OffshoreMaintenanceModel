#!/bin/sh
# Information-relaxation lower bound (IR) of the FULL model, parameters of the test paper of run_chunk.sh (model of
# paper_final.tex, workforce R = WORKFORCE, 1 by default), on the scenarios of the simulations. Results in
# results_ir_paper/ (environment variable IR_DIR to change it). Usage:
#
#   ./run_ir.sh duals <instance>                 DLP of the full model (quotas, approximated cost) over the 120
#                                                periods, solved once from the initial state: value (<instance>_dlp.txt)
#                                                and value function of the penalty, its duals (<instance>_y.jls).
#                                                To run first.
#   ./run_ir.sh bound <instance> <first> <last>  IR on the scenarios first..last: <instance>_<first>.csv, one row per
#                                                scenario (column "penalized" = value of the inner problem, which uses
#                                                the true cost).
#   ./run_ir.sh all <instance> <n_parallel> [chunk]
#                                                duals, then the 1000 scenarios in chunks of <chunk> scenarios (default
#                                                50), <n_parallel> chunks at a time (machine without scheduler).
# On the HPC, see submit_ir.slurm.
#
# instance: one_pole, two_poles, three_poles or 5_poles. A chunk that is run again keeps its finished scenarios.
# IR_TIME_LIMIT (seconds, optional): time limit of the MILP of a scenario. The best bound of the MILP is then reported,
# which is still a valid lower bound.
cd "$(dirname "$0")" || exit 1
export FIRST_START_DAY=1 MAINTAINED_AS_STATE1=1 FIRE_PROTECTION_COST=0.1 GUROBI_THREADS=1 QUOTA_STEP=15 \
       SEQUENTIAL_POLE=0 DROP_COMPONENTS=6,8 MTBF_FULL=59,21.5,21.5,21.5,10,3333,61,4762,10 QUOTA_RENEWAL_YEARS=1
[ -d "$HOME/.juliaup/bin" ] && export PATH="$HOME/.juliaup/bin:$PATH"
# license of this machine first (home shared by the clustern machines, licenses tied to a host): ~/gurobi_<host>.lic
if [ -f "$HOME/gurobi_$(hostname -s).lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi_$(hostname -s).lic
elif [ -f "$HOME/gurobi.lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi.lic; fi
R=${IR_DIR:-results_ir_paper}; mkdir -p $R
MODE=$1; INSTANCE=$2
case $INSTANCE in one_pole|two_poles|three_poles|5_poles) ;; *) echo "instance: one_pole, two_poles, three_poles or 5_poles"; exit 1 ;; esac
case $MODE in
  duals)
    julia --project=. src/dlp_full_duals.jl $INSTANCE $R/$INSTANCE > $R/${INSTANCE}_duals.out 2> $R/${INSTANCE}_duals.err ;;
  bound)
    FIRST=$3; LAST=$4
    [ -f $R/${INSTANCE}_y.jls ] || { echo "run ./run_ir.sh duals $INSTANCE first"; exit 1; }
    julia --project=. src/ir_full.jl $INSTANCE $R/${INSTANCE}_y.jls $FIRST $LAST $R/${INSTANCE}_$FIRST.csv \
      >> $R/${INSTANCE}_$FIRST.out 2>> $R/${INSTANCE}_$FIRST.err ;;
  all)
    NPAR=${3:-10}; CHUNK=${4:-50}
    [ -f $R/${INSTANCE}_y.jls ] || ./run_ir.sh duals $INSTANCE
    [ -f $R/${INSTANCE}_y.jls ] || { echo "duals failed, see $R/${INSTANCE}_duals.err"; exit 1; }
    seq 1 $CHUNK 1000 | xargs -P $NPAR -I{} sh -c "./run_ir.sh bound $INSTANCE {} \$(( {} + $CHUNK - 1 ))"
    echo "done: $(cat $R/${INSTANCE}_*.csv | grep -vc scenario) scenarios" ;;
  *) echo "mode: duals, bound or all"; exit 1 ;;
esac
