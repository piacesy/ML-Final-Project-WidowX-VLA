export ML_WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export SUBMISSION_DIR="$ML_WORKSPACE/final_pj/submission/b_class"
export INTACT_ROOT="$ML_WORKSPACE/final_pj/third_party/INT-ACT"
export UV_PYTHON_INSTALL_DIR="$ML_WORKSPACE/uvs/pythons"
export UV_CACHE_DIR="$ML_WORKSPACE/uvs/cache"
export UV_LINK_MODE=copy
export HF_HOME="$ML_WORKSPACE/checkpoints/hf-cache"
export HF_HUB_DISABLE_XET=1
export PI0_TOKENIZER_PATH="$ML_WORKSPACE/checkpoints/paligemma-tokenizer"
export VLA_DATA_DIR="$ML_WORKSPACE/data"
export VLA_LOG_DIR="$ML_WORKSPACE/final_pj/logs"
export MS2_REAL2SIM_ASSET_DIR="$ML_WORKSPACE/data/simpler-assets"
export MS_ASSET_DIR="$ML_WORKSPACE/data/maniskill-assets"
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$INTACT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ML_WORKSPACE/uvs:$PATH"
# Use direct connections for downloads.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'

export OMP_NUM_THREADS=4 TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=3
export TRAIN_PY="$ML_WORKSPACE/uvs/final-pj-train/.venv/bin/python"
export SIM_PY="$ML_WORKSPACE/uvs/final-pj-sim/.venv/bin/python"
export OPENVLA_PY="$ML_WORKSPACE/uvs/final-pj-openvla/.venv/bin/python"
