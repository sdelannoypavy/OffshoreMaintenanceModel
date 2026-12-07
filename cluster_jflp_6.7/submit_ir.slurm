#!/bin/bash
# Information-relaxation bound of the full model on the HPC (SLURM), see run_ir.sh. Two steps, submitted from this
# folder (mkdir -p logs first):
#   1. duals, one task:
#        sbatch --array=0 --nodelist=<node> --mem=16G --export=ALL,MODE=duals,INSTANCE=5_poles submit_ir.slurm
#   2. bounds, one task per chunk of scenarios, once the duals are written (or with --dependency=afterok:<job of 1>):
#        sbatch --array=0-99%6 --nodelist=<node> --mem=4G \
#               --export=ALL,MODE=bound,INSTANCE=5_poles,CHUNK=10,IR_TIME_LIMIT=1800 submit_ir.slurm
# A task stopped by the time limit resumes where it stopped when it is submitted again. The exit code of the task is
# that of Julia, so that a failed task is reported as FAILED by sacct.
#SBATCH --job-name=ir
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --array=0
#SBATCH --output=logs/ir_%A_%a.out
#SBATCH --error=logs/ir_%A_%a.err

MODE=${MODE:-bound}
INSTANCE=${INSTANCE:-one_pole}
CHUNK=${CHUNK:-50}
N_SCEN=${N_SCEN:-1000}
echo "$(date) task $SLURM_ARRAY_TASK_ID on $(hostname): IR $MODE $INSTANCE"
if [ "$MODE" = duals ]; then
  srun ./run_ir.sh duals $INSTANCE
else
  FIRST=$((SLURM_ARRAY_TASK_ID * CHUNK + 1))
  LAST=$((FIRST + CHUNK - 1)); [ $LAST -gt $N_SCEN ] && LAST=$N_SCEN
  [ $FIRST -gt $N_SCEN ] && exit 0
  echo "scenarios $FIRST..$LAST"
  srun ./run_ir.sh bound $INSTANCE $FIRST $LAST
fi
STATUS=$?
echo "$(date) task $SLURM_ARRAY_TASK_ID finished with status $STATUS"
exit $STATUS
