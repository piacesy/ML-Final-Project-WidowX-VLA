set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH
source final_pj/scripts/env.sh
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=3
exec uvs/final-pj-sim/.venv/bin/python final_pj/stage2/run_widowx_replicates.py "$@"
