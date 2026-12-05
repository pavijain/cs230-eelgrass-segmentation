#!/bin/bash
# CS230 final / worker2: native-res patch fine-tuning, arms {U,R} x seeds {0,1}. PREPARED, NOT SUBMITTED.
# Submit only after human approval (via PI):  sbatch /scratch/users/pavijain/cs230_final/jobs/p2_patch.sbatch
# task 0: U s0 | 1: R s0 | 2: U s1 | 3: R s1   (matched: 6000 steps x 8 x 512^2, 8 candidate evals + step-0 reference)
#SBATCH --job-name=p2_patch
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/p2_patch-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/p2_patch-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ARMS=(U R U R); SEEDS=(0 0 1 1)
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}; SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID arm $ARM seed $SEED"; nvidia-smi --query-gpu=name,memory.total --format=csv
python $HOME/research_lab/cs230_final/code/train_patches.py \
  --arm $ARM --seed $SEED --steps 6000 --eval_every 750 --batch 8 --patch 512 \
  --lr 1e-5 --uniform_frac 0.4 --bn frozen --workers $SLURM_CPUS_PER_TASK \
  --out /scratch/users/pavijain/cs230_final/runs/${ARM}_s${SEED}
