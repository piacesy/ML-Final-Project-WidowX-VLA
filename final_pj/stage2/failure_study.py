"""Shared paths, stage definitions and immutable inputs for the WidowX supplement."""
from pathlib import Path
import json
from common import PROJECT, ROOT, TASKS, atomic_json, digest

HERE = PROJECT / 'stage2'
RUN = PROJECT / 'results/stage2/failure_study_v1'
RAW = ROOT / 'data/widowx_teacher_stage2_v2'
DATA = ROOT / 'data/widowx_failure_study_v1'
WEIGHTS = ROOT / 'checkpoints/widowx_failure_study_v1'
STATE = HERE/'manifests/states_v2.json'
MODELS = PROJECT/'results/stage2/formal_pi0/input_plan.json'
TRAIN_PY = ROOT/'uvs/final-pj-train/.venv/bin/python'
SIM_PY = ROOT/'uvs/final-pj-sim/.venv/bin/python'
GROUPS = ('E1R', 'E2', 'E3', 'M50', 'E4')
LEVELS = ('success', 'never', 'brief', 'stable_fail')


def read(path):
    return json.loads(Path(path).read_text())


def freeze(path, obj):
    if path.is_file():
        if read(path) != obj:
            raise RuntimeError(f'Cannot mix different inputs in {path}')
    else:
        atomic_json(path, obj)


def label(row):
    stats = row['final_info']['episode_stats']
    if row['success']:
        return 'success'
    if stats['consecutive_grasp']:
        return 'stable_fail'
    return 'brief' if stats['is_src_obj_grasped'] else 'never'


def states(split):
    assert digest(STATE) == STATE.with_suffix('.sha256').read_text().split()[0]
    rows = read(STATE)['partitions'][split]
    if split == 'formal':
        assert len(rows) == 120
        return rows
    records = []
    by_id = {x['state_id']: x for x in rows}
    parent = read(MODELS)['settings']['P1']['sha256']
    for path in sorted(RAW.glob(f'widowx*/*_{split}_*.json')):
        data = read(path)
        state = by_id.pop(data['state_id'])
        assert all(data[k] == v for k, v in state.items())
        assert not data['exception'] and data['checkpoint_sha256'] == parent
        assert data['control_steps'] == data['max_steps']
        assert data['success'] == int(data['final_info']['success'])
        records.append(dict(state, teacher_stage=label(data), raw_record_sha256=digest(path)))
    assert len(records) == {'val':374,'train':958}[split]
    assert sum(r['teacher_stage']=='success' for r in records) == {'val':80,'train':320}[split]
    return records
