#!/bin/bash
# Amendment 10b: tasks 0,1 = C arm s1,s2 (log_every 107); 2 = U600 BN train s2
#SBATCH --job-name=mech_probe
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --array=0-2
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/mech_probe-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/mech_probe-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
TP="python $HOME/research_lab/cs230_final/code/train_patches.py --lr 1e-5 --workers $SLURM_CPUS_PER_TASK"
R=/scratch/users/pavijain/cs230_final/runs
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name --format=csv
case "$SLURM_ARRAY_TASK_ID" in
  0) $TP --seed 1 --arm C --steps 214 --eval_every 107 --log_every 107 --bn frozen --out $R/mech_C214_bnfrozen_s1 ;;
  1) $TP --seed 2 --arm C --steps 214 --eval_every 107 --log_every 107 --bn frozen --out $R/mech_C214_bnfrozen_s2 ;;
  2) $TP --seed 2 --arm U --steps 600 --eval_every 300 --batch 8 --patch 512 --bn train --out $R/mech_U600_bntrain_s2 ;;
esac
