#!/bin/bash
# P0c (worker1): selection-optimism check — high-res native fine-tune LAST epoch (50) on val-94, native, no cache.
# Card: ~/research_lab/cs230_final/experiments/jobs/worker1_P0c.md
#SBATCH --job-name=cs230-p0c-last
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH -C "GPU_MEM:11GB|GPU_MEM:12GB|GPU_MEM:16GB|GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/users/pavijain/cs230_final/logs/p0c_last-%j.out
#SBATCH --error=/scratch/users/pavijain/cs230_final/logs/p0c_last-%j.err

set -euo pipefail
module load python/3.12.1
source "$HOME/eelgrass-unet/.venv/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CODE="$HOME/research_lab/cs230_final/code"
EEL="$HOME/eelgrass-unet"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv
md5sum "$CODE"/evaluate.py "$CODE"/metrics.py "$CODE"/models_registry.py "$EEL"/runs/unet_finetuned_fullres_50ep/last.pt
DATA="$L_SCRATCH_JOB/data"; mkdir -p "$DATA/images" "$DATA/masks"
awk -F, '$4=="val"{print $1}' "$EEL/runs/unet_40ep_anygpu/split.csv" > "$DATA/val.txt"
rsync -a --files-from="$DATA/val.txt" "$EEL/images/" "$DATA/images/"
sed 's/\.png$/_mask.tif/' "$DATA/val.txt" | rsync -a --files-from=- "$EEL/masks/" "$DATA/masks/"
python -u "$CODE/evaluate.py" --device cuda --workers 3 --data-root "$DATA" \
    --out /scratch/users/pavijain/cs230_final/results/p0_eval --models highres_last --modes native
DEST="$HOME/research_lab/cs230_final/agent_reports/worker1/p0_eval/highres_last_native"; mkdir -p "$DEST"
cp /scratch/users/pavijain/cs230_final/results/p0_eval/highres_last_native/{summary.json,per_image.csv} "$DEST/"
echo "end=$(date -Is)"
