#!/bin/sh
# Computing time of a decision of DLP by enumeration and by column generation, on a sample of states of the
# simulations of test 6.6 (results_6.6/), with the parameters of test 6.6. Usage:
#   ./run_timing.sh <instance> <n_states> [methods]
# e.g. ./run_timing.sh one_pole 300   ./run_timing.sh two_poles 300   ./run_timing.sh three_poles 300
# Run it alone on the machine (no other simulation of yours at the same time), one Gurobi thread, so that both methods
# are timed in the same conditions. Results in timing_6.6/<instance>.csv, summary at the end of timing_6.6/<instance>.out.
#
# Watchdog: as soon as a decision of a method lasts more than TIME_LIMIT seconds (600 by default, environment
# variable), the computation is killed, the method is marked as stopped (timing_6.6/<instance>.csv.stopped) and the
# script is restarted for the other method only. The decisions already timed are kept.
cd "$(dirname "$0")" || exit 1
INSTANCE=$1; N=$2; METHODS=${3:-fluid_enum,fluid_cg}
LIMIT=${TIME_LIMIT:-600}
export FIRST_START_DAY=1 MAINTAINED_AS_STATE1=1 FIRE_PROTECTION_COST=0.1 GUROBI_THREADS=1 QUOTA_STEP=15 \
       SEQUENTIAL_POLE=0 DROP_COMPONENTS=6,8 MTBF_FULL=59,21.5,21.5,21.5,10,3333,61,4762,10 \
       QUOTA_RENEWAL_YEARS=1 FLUID_H=6
# license of this machine first (home shared by the clustern machines, licenses tied to a host): ~/gurobi_<host>.lic
if [ -f "$HOME/gurobi_$(hostname -s).lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi_$(hostname -s).lic
elif [ -f "$HOME/gurobi.lic" ]; then export GRB_LICENSE_FILE=$HOME/gurobi.lic; fi
mkdir -p timing_6.6
OUT=timing_6.6/$INSTANCE.csv; LOG=timing_6.6/$INSTANCE.out; SOLVING=$OUT.solving; STOPPED=$OUT.stopped
rm -f $SOLVING
while :; do
  julia --project=. src/time_compare.jl $INSTANCE $N results_6.6 $OUT $METHODS >> $LOG 2>> timing_6.6/$INSTANCE.err &
  PID=$!
  KILLED=0
  while kill -0 $PID 2>/dev/null; do
    sleep 20
    if [ -f $SOLVING ] && [ $(( $(date +%s) - $(stat -c %Y $SOLVING) )) -gt $LIMIT ]; then
      I=$(cut -d, -f1 $SOLVING); M=$(cut -d, -f2 $SOLVING)
      echo "$M,$I" >> $STOPPED
      echo "$(date) $M stopped: decision of state $I over $LIMIT s" >> $LOG
      pkill -u "$(id -un)" -f "src/time_compare.jl $INSTANCE " 2>/dev/null || kill $PID
      sleep 5
      kill -9 $PID 2>/dev/null
      rm -f $SOLVING
      KILLED=1
    fi
  done
  wait $PID 2>/dev/null
  [ $KILLED = 1 ] || break   # finished normally (or failed for another reason, see the .err file)
done
tail -n 8 $LOG
