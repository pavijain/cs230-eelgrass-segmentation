#!/bin/bash
# P0b (worker1): remaining checkpoints + labelled diagnostics. Submit with --dependency=afterok:<P0a id> --kill-on-invalid-dep=yes
#SBATCH --job-name=cs230-p0b-eval
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH -C "GPU_MEM:11GB|GPU_MEM:12GB|GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/p0b_eval-%j.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/p0b_eval-%j.err

set -euo pipefail
module load python/3.12.1
source "$HOME/eelgrass-unet/.venv/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CODE="$HOME/research_lab/cs230_final/code"
OUT=/scratch/users/pavijain/cs230_final/results/p0_eval
EEL="$HOME/eelgrass-unet"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
DATA="$L_SCRATCH_JOB/data"; mkdir -p "$DATA/images" "$DATA/masks"
awk -F, '$4=="val"{print $1}' "$EEL/runs/unet_40ep_anygpu/split.csv" > "$DATA/val.txt"
rsync -a --files-from="$DATA/val.txt" "$EEL/images/" "$DATA/images/"
sed 's/\.png$/_mask.tif/' "$DATA/val.txt" | rsync -a --files-from=- "$EEL/masks/" "$DATA/masks/"

EV="python -u $CODE/evaluate.py --device cuda --workers 3 --out $OUT --data-root $DATA"
set +e
# Remaining checkpoints, 512squash only (all trained at 512; no cache)
$EV --models unet40 unet2h unetweighted40 resnet34_40 bnd_aux bnd_guided bnd_multiscale bndw0p5 bndw1p0 bndw2p0 \
    dgm_disagree dgm_multiscale dgm2_control dgm2_guided detail uncert --modes 512squash
# Explicitly labelled SCALE-MISMATCH diagnostics (512-trained weights run at native res)
$EV --models baseline512 unet40any --modes native --allow-scale-mismatch
# 512 baseline with hflip+vflip TTA (high-res TTA is built from the cached views by worker3)
$EV --models baseline512 --modes 512squash --tta
set -e
DEST="$HOME/research_lab/cs230_final/agent_reports/worker1/p0_eval"; mkdir -p "$DEST"
for d in "$OUT"/*/; do t=$(basename "$d"); mkdir -p "$DEST/$t"; cp "$d/summary.json" "$d/per_image.csv" "$DEST/$t/" 2>/dev/null || true; done
grep -h "^RESULT" /scratch/users/pavijain/cs230_final/logs/p0b_eval-$SLURM_JOB_ID.out > "$DEST/RESULTS_p0b.txt" || true
echo "end=$(date -Is)"
