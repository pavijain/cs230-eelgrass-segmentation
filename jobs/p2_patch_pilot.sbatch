#!/bin/bash
# CS230 final / worker2: 1-task PILOT (R arm, seed 0, 600 steps, evals at 0/300/600). PREPARED, NOT SUBMITTED.
# Purpose: measure s/step, eval s, load s, GPU memory on a real GPU before fixing --steps for the array.
# Outputs go to runs/pilot_R_s0 (never mixed with main runs; pilot val numbers are not used for any decision).
#SBATCH --job-name=p2_pilot
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/p2_pilot-%j.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/p2_pilot-%j.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv
python $HOME/research_lab/cs230_final/code/train_patches.py \
  --arm R --seed 0 --steps 600 --eval_every 300 --batch 8 --patch 512 \
  --lr 1e-5 --uniform_frac 0.4 --bn frozen --workers $SLURM_CPUS_PER_TASK \
  --out /scratch/users/pavijain/cs230_final/runs/pilot_R_s0
