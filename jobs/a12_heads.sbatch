#!/bin/bash
# Amendment 12 (a),(b): tasks 0 a3 on K0, 1 k3_a3 on K0, 2 a3_gate1 on FT; seed 1; margin 128; Stage F
#SBATCH --job-name=a12_heads
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-2
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/a12_heads-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/a12_heads-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
K0=$HOME/eelgrass-unet/unet_higher_resolution_model/best.pt
FT=/scratch/users/pavijain/cs230_final/runs/ft_R600_s1/last.pt
HEADS=(a3 k3_a3 a3_gate1); BBS=($K0 $K0 $FT); GATES=(0.82421 0.82421 0.861837); ROOTS=(heads_k0/a3_s1 heads_k0/k3_a3_s1 heads_ft/a3_gate1_s1)
i=$SLURM_ARRAY_TASK_ID
echo "host $(hostname) task $i ${HEADS[$i]}"; nvidia-smi --query-gpu=name --format=csv
python $HOME/research_lab/cs230_final/code/train_heads.py --stage F --head ${HEADS[$i]} --seed 1 --margin 128 \
  --root /scratch/users/pavijain/cs230_final/runs/${ROOTS[$i]} --backbone ${BBS[$i]} --gate_miou ${GATES[$i]}
