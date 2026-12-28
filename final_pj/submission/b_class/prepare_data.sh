set -euo pipefail
source "$(dirname "$0")/../../scripts/env.sh"
export CUDA_VISIBLE_DEVICES=''
ulimit -n 20000
cd "$INTACT_ROOT"
"$ML_WORKSPACE/uvs/final-pj-train/.venv/bin/python" scripts/dataset/modify_rlds_dataset.py \
  --dataset bridge_dataset --data_dir "$ML_WORKSPACE/data/bridge_raw" \
  --target_dir "$ML_WORKSPACE/data/bridge_224" --mods resize_and_jpeg_encode \
  --n_workers 8 --max_episodes_in_memory 32
