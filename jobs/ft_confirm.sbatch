#!/bin/bash
# Amendment 8 FT-confirm (PI). Array tasks: 0 R600s1, 1 R600s2, 2 U600s0, 3 U600s1, 4 U600s2, 5 R2400s1, 6 R2400s2
#SBATCH --job-name=ft_confirm
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-6
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/ft_confirm-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/ft_confirm-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
ARMS=(R R U U U R R); SEEDS=(1 2 0 1 2 1 2); STEPS=(600 600 600 600 600 2400 2400); EVERY=(300 300 300 300 300 600 600)
i=$SLURM_ARRAY_TASK_ID; A=${ARMS[$i]}; S=${SEEDS[$i]}; N=${STEPS[$i]}; E=${EVERY[$i]}
echo "host $(hostname) job ${SLURM_ARRAY_JOB_ID}_$i arm=$A seed=$S steps=$N"; nvidia-smi --query-gpu=name,memory.total --format=csv
python $HOME/research_lab/cs230_final/code/train_patches.py \
  --arm $A --seed $S --steps $N --eval_every $E --batch 8 --patch 512 \
  --lr 1e-5 --uniform_frac 0.4 --bn frozen --workers $SLURM_CPUS_PER_TASK \
  --out /scratch/users/pavijain/cs230_final/runs/ft_${A}${N}_s${S}
