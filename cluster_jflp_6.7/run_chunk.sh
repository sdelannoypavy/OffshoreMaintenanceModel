#!/bin/sh
# Simulates scenarios <first>..<last> of JFLP on <instance> (one_pole or three_poles) with the parameters of
# section 6.7 of coupling_analysis.tex. Usage: ./run_chunk.sh <instance> <first> <last>
# one_pole is solved by enumeration (fluid_enum), three_poles by column generation (fluid_cg), as in section 6.7.
# Results in results/<instance>_<method>_<first>_{periods,solves,policy}.csv, log in .out/.err.
# A chunk that is run again keeps its finished scenarios and its decisions already computed. The chunks of the same
# instance share their decisions through the policy files of results/ (the folder must be on a shared file system).
cd "$(dirname "$0")" || exit 1
INSTANCE=$1; FIRST=$2; LAST=$3
case $INSTANCE in one_pole) METHOD=fluid_enum ;; three_poles) METHOD=fluid_cg ;; *) echo "instance: one_pole or three_poles"; exit 1 ;; esac
# parameters of section 6.7: repairs from day 1 (penalty-free days from day 16), quota renewed every 2 years,
# fluid horizon of 12 periods, steps of 15 days, maintained component moves like a component in state 1,
# fire protection cost 0.1, no ban on simultaneous repairs on a substation, 7 components (6 and 8 dropped),
# one Gurobi thread per simulation (same for both methods)
export FIRST_START_DAY=1 QUOTA_RENEWAL_YEARS=2 FLUID_H=12 MAINTAINED_AS_STATE1=1 FIRE_PROTECTION_COST=0.1 \
       GUROBI_THREADS=1 QUOTA_STEP=15 SEQUENTIAL_POLE=0 DROP_COMPONENTS=6,8 \
       MTBF_FULL=59,21.5,21.5,21.5,10,3333,61,4762,10
mkdir -p results
P=results/${INSTANCE}_${METHOD}_${FIRST}
rm -f ${P}_solving.txt
julia --project=. src/sim_range.jl $METHOD $INSTANCE $FIRST $LAST $P >> $P.out 2>> $P.err
