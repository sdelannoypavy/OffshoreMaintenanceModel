#!/bin/bash
# Job array for the HPC cluster of the school (SLURM): one task per chunk of scenarios, each task running
# run_chunk.sh on one core with one Gurobi thread. Default: test 6.6, five substations, chunks of 10 scenarios,
# 1000 scenarios = tasks 0 to 99, at most 20 at the same time. Submit from this folder:
#   mkdir -p logs
#   sbatch submit_hpc.slurm
# Other test, instance or chunk size (keep the chunk size of a run that has already started):
#   sbatch --array=0-49%20 --export=ALL,TEST=6.6H12,INSTANCE=three_poles,CHUNK=20 submit_hpc.slurm
# A task stopped by the time limit resumes where it stopped when it is submitted again, e.g.
#   sbatch --array=7 submit_hpc.slurm
#SBATCH --job-name=jflp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=24:00:00
#SBATCH --array=0-99%20
#SBATCH --output=logs/jflp_%A_%a.out
#SBATCH --error=logs/jflp_%A_%a.err

TEST=${TEST:-6.6}
INSTANCE=${INSTANCE:-5_poles}
CHUNK=${CHUNK:-10}
N_SCEN=${N_SCEN:-1000}
FIRST=$((SLURM_ARRAY_TASK_ID * CHUNK + 1))
LAST=$((FIRST + CHUNK - 1)); [ $LAST -gt $N_SCEN ] && LAST=$N_SCEN
[ $FIRST -gt $N_SCEN ] && exit 0
echo "$(date) task $SLURM_ARRAY_TASK_ID on $(hostname): test $TEST, $INSTANCE, scenarios $FIRST..$LAST"
srun ./run_chunk.sh $TEST $INSTANCE $FIRST $LAST
echo "$(date) task $SLURM_ARRAY_TASK_ID finished"
