#!/bin/bash
# Amendment 9: frozen heads on ft_R600_s1/last.pt. Tasks: 0 a3 s1, 1 k3_a3 s1, 2 a3 s2, 3 k3_a3 s2, 4 k2 s1
#SBATCH --job-name=heads_ft
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --array=0-4
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/heads_ft-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/heads_ft-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
HEADS=(a3 k3_a3 a3 k3_a3 k2); SEEDS=(1 1 2 2 1)
i=$SLURM_ARRAY_TASK_ID; H=${HEADS[$i]}; S=${SEEDS[$i]}
BB=/scratch/users/pavijain/cs230_final/runs/ft_R600_s1/last.pt
G=$(awk -F, '$1=="600"{print $3}' /scratch/users/pavijain/cs230_final/runs/ft_R600_s1/evals.csv | tail -1)
[ -n "$G" ] || { echo "no step-600 gate value"; exit 5; }
ROOT=/scratch/users/pavijain/cs230_final/runs/heads_ft/${H}_s${S}
echo "host $(hostname) job ${SLURM_ARRAY_JOB_ID}_$i head=$H seed=$S gate=$G"; nvidia-smi --query-gpu=name --format=csv
CODE=$HOME/research_lab/cs230_final/code
python $CODE/train_heads.py --stage mcheck --root $ROOT --backbone $BB --gate_miou $G
python $CODE/train_heads.py --stage F --head $H --seed $S --root $ROOT --backbone $BB --gate_miou $G
