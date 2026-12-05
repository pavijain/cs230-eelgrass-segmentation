#!/bin/bash
# worker3 job W3-G1: high-res model at 0.5x, 0.75x, 1.25x input scale (PI GO with 3 scales), val-94 only, cache for fusion candidate G.
# NOT submitted by worker3 until the PI replies "GO W3-G1". Never touches test-78 (script hard-codes val).
#SBATCH --job-name=cs230-w3-ms
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH -C "GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/w3_multiscale-%j.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/w3_multiscale-%j.err
set -euo pipefail
module load python/3.12.1
source "$HOME/eelgrass-unet/.venv/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
python -u "$HOME/research_lab/cs230_final/code/infer_multiscale.py" --model highres --scales 0.5 0.75 1.25 --device cuda \
    --workers 3 --cache --cache-dir /scratch/users/pavijain/cs230_final/cache \
    --out /scratch/users/pavijain/cs230_final/results/w3_multiscale
DEST="$HOME/research_lab/cs230_final/agent_reports/worker3/w3_multiscale"; mkdir -p "$DEST"
for d in /scratch/users/pavijain/cs230_final/results/w3_multiscale/*/; do mkdir -p "$DEST/$(basename $d)"; cp "$d/summary.json" "$d/per_image.csv" "$DEST/$(basename $d)/"; done 2>/dev/null || true
du -sh /scratch/users/pavijain/cs230_final/cache/highres_scale*
echo "end=$(date -Is)"
