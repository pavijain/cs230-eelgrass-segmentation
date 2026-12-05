#!/bin/bash
# P0a-v2 (PI fix 2026-12-04: split.csv has CRLF line endings -> 0 images staged in 54775523; strip \r)
# P0a (worker1): acceptance tests + priority caches. Card: ~/research_lab/cs230_final/experiments/jobs/worker1_P0.md
# Order (PI): high-res native val cache + acceptance -> 512 baseline (+acceptance) -> unet_40ep_anygpu
#             -> high-res flip views (cached) -> high-res TRAIN cache.  Aborts (exit 3) if an acceptance test fails.
#SBATCH --job-name=cs230-p0a-eval
#SBATCH --partition=serc,gpu
#SBATCH -G 1
#SBATCH -C "GPU_MEM:11GB|GPU_MEM:12GB|GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/p0a_eval-%j.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/p0a_eval-%j.err

set -euo pipefail
module load python/3.12.1
source "$HOME/eelgrass-unet/.venv/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CODE="$HOME/research_lab/cs230_final/code"
OUT=/scratch/users/pavijain/cs230_final/results/p0_eval
CACHE=/scratch/users/pavijain/cs230_final/cache
EEL="$HOME/eelgrass-unet"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv

# Stage val-94 images+masks (6.0 GB) to node-local SSD once (read by 6 passes).
DATA="$L_SCRATCH_JOB/data"; mkdir -p "$DATA/images" "$DATA/masks"
df -h "$L_SCRATCH_JOB" | tail -1
tr -d '\r' < "$EEL/runs/unet_40ep_anygpu/split.csv" | awk -F, '$4=="val"{print $1}' > "$DATA/val.txt"
rsync -a --files-from="$DATA/val.txt" "$EEL/images/" "$DATA/images/"
sed 's/\.png$/_mask.tif/' "$DATA/val.txt" | rsync -a --files-from=- "$EEL/masks/" "$DATA/masks/"
[ "$(ls "$DATA/images" | wc -l)" -eq 94 ] || { echo "STAGING FAILED"; exit 4; }
echo "staged $(ls "$DATA/images" | wc -l) images, $(ls "$DATA/masks" | wc -l) masks at $(date -Is)"

EV="python -u $CODE/evaluate.py --device cuda --workers 3 --out $OUT --cache-dir $CACHE"
# 1. High-res, original procedure (full image, pad /16, fp16 autocast) + tiled==full check + cache. ACCEPTANCE.
$EV --data-root "$DATA" --models highres --modes native --cache \
    --check-tiled 1024x2048x128 512x512x64 --accept 0.82421 1e-4 native
# 2. 512 baseline (historical 512-grid definition). ACCEPTANCE.
$EV --data-root "$DATA" --models baseline512 --modes 512squash --cache --accept 0.793667 2e-3 grid512
# 3. Original 512-only CS230 U-Net
$EV --data-root "$DATA" --models unet40any --modes 512squash --cache
# 4. High-res flip views (single views, flipped back; worker3 candidate F)
$EV --data-root "$DATA" --models highres --modes native_hflip native_vflip native_hvflip --cache
# 5. High-res TRAIN-379 cache (adversary-b correction head). One sequential read from $HOME; confusion-only metrics.
$EV --data-root "$EEL" --split train --metrics conf --models highres --modes native --cache

DEST="$HOME/research_lab/cs230_final/agent_reports/worker1/p0_eval"; mkdir -p "$DEST"
for d in "$OUT"/*/; do t=$(basename "$d"); mkdir -p "$DEST/$t"; cp "$d/summary.json" "$d/per_image.csv" "$DEST/$t/" 2>/dev/null || true; done
grep -h "^RESULT\|^ACCEPTANCE" /scratch/users/pavijain/cs230_final/logs/p0a_eval-$SLURM_JOB_ID.out > "$DEST/RESULTS_p0a.txt" || true
du -sh "$CACHE"/hires_* "$CACHE"/baseline512_up "$CACHE"/unet_40ep_anygpu "$OUT" || true
echo "end=$(date -Is)"
