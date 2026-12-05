#!/bin/bash
# Amendment 10 exploratory mechanism probe. Tasks: 0 = C arm (whole image, BN frozen, 214 steps), 1 = U arm with BN train (600 steps)
#SBATCH --job-name=mech_probe
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/mech_probe-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/mech_probe-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
TP="python $HOME/research_lab/cs230_final/code/train_patches.py --seed 1 --lr 1e-5 --workers $SLURM_CPUS_PER_TASK"
R=/scratch/users/pavijain/cs230_final/runs
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name --format=csv
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  $TP --arm C --steps 214 --eval_every 107 --bn frozen --out $R/mech_C214_bnfrozen_s1
else
  $TP --arm U --steps 600 --eval_every 300 --batch 8 --patch 512 --bn train --out $R/mech_U600_bntrain_s1
fi
