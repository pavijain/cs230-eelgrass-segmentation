#!/bin/bash
# Amendment 11 (a) heads_test (post-hoc supplementary test-78) and (b) bn_diag (val). Task 0 = heads_test, 1 = bn_diag
#SBATCH --job-name=supp_a12
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -C "GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB"
#SBATCH --time=00:20:00
#SBATCH --array=0
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/supp_a12-%A_%a.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/supp_a12-%A_%a.err
set -euo pipefail
module load python/3.12.1
source $HOME/eelgrass-unet/.venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
M=(bn_m1)
echo "host $(hostname) task $SLURM_ARRAY_TASK_ID"; nvidia-smi --query-gpu=name --format=csv
python -u $HOME/research_lab/cs230_final/code/supp_eval.py --out /scratch/users/pavijain/cs230_final/results/supp_a12 --mode ${M[$SLURM_ARRAY_TASK_ID]}
