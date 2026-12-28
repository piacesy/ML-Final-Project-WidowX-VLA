set -euo pipefail
cd "$(dirname "$0")/../.."
source final_pj/scripts/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run=final_pj/results/stage2/openvla_full_matched_v1
weights=checkpoints/openvla_full_matched_v1
mkdir -p "$run"
exec 9>"$run/queue.lock"
flock -n 9 || exit 0
[[ ! -e "$run/STOP" ]] || exit 0
py=uvs/final-pj-openvla/.venv/bin/python
status() { date -u "+%FT%TZ $*" > "$run/queue.state.tmp"; mv "$run/queue.state.tmp" "$run/queue.state"; }
trap 'status "ERROR in ${group:-setup}, line $LINENO"; touch "$run/FAILED"' ERR
launch() {
    status "TRAINING $*"
    "$py" -m torch.distributed.run --standalone --nproc-per-node=4 final_pj/stage2/train_openvla_full.py "$@" >> "$run/$group.log" 2>&1
}
for group in smoke F4 F1 F2 F3; do
    [[ ! -e "$run/STOP" ]] || { status STOPPED; exit 0; }
    if [[ ! -f "$weights/$group/COMPLETE.json" ]]; then
        if [[ "$group" == smoke && ! -f "$weights/smoke/recovery/step_000010/COMPLETE.json" ]]; then
            launch smoke --until 10
        fi
        if [[ "$group" != smoke && "$group" != F4 ]]; then
            status "WAITING_FOR_DATA $group"
            while [[ ! -f "data/openvla_full_matched_v1/$group.json" ]]; do
                [[ ! -e "$run/STOP" ]] || exit 0
                [[ ! -e "$run/DATA_FAILED" ]]
                sleep 30
            done
        fi
        launch "$group"
    fi
    status "VERIFYING $group"
    "$py" - "$weights/$group" "$group" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); name=sys.argv[2]; obj=json.loads((p/'COMPLETE.json').read_text())
assert obj['config']['group']==name and obj['counts'][0]==obj['config']['total']*obj['config']['batch']
if name=='smoke':
    assert obj['resumed_from']>=10
else:
    index=json.loads((p/'full_model/model.safetensors.index.json').read_text())
    assert {'full_model/'+v for v in index['weight_map'].values()}==set(obj['weight_sha256'])
    for f,sha in obj['weight_sha256'].items():
        with (p/f).open('rb') as stream:
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(8<<20), b''):h.update(block)
        assert h.hexdigest()==sha,f
PY
done
status COMPLETE
touch "$run/COMPLETE"
