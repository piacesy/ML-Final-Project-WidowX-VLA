"""Render portable configs. Running training is always an explicit choice."""
import argparse
import os
import re
import subprocess
from pathlib import Path

from common import PROJECT, ROOT, TEACHER, digest
from failure_study import HERE, MODELS, TRAIN_PY, freeze

B = PROJECT / 'submission/b_class'
LOGS = PROJECT / 'results/pi0'
CHECKPOINTS = ROOT / 'checkpoints'
PI = {
    'P0': CHECKPOINTS / 'pi0-official-intact-init',
    'P1': TEACHER,
    'P2': CHECKPOINTS / 'stage2-P2',
    'P3': CHECKPOINTS / 'course-a-pi0-stage2-P3',
    'P4': CHECKPOINTS / 'stage2-P4',
}


def render(group):
    if group == 'P1':
        template = B / 'configs/train_epoch1.template.yaml'
        target = LOGS / 'P1.yaml'
    else:
        template = HERE / 'templates' / (group + '.yaml')
        target = HERE / 'configs' / (group + '.yaml')
    text = template.read_text().replace('${ML_WORKSPACE}', str(ROOT))
    text = text.replace('${SUBMISSION_DIR}', str(B))
    if '${' in text:
        raise ValueError('Unresolved template token')
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.is_file() and target.read_text() != text:
        raise RuntimeError(f'Existing config differs from the template: {target}')
    target.write_text(text)
    return target


def pin_supplement():
    # Require the same P1 path for both the teacher and the train config.
    settings = {k: dict(path=str(PI[k]), sha256=digest(PI[k]/'model.safetensors'))
                for k in ('P1', 'P2', 'P3')}
    freeze(MODELS, {'settings':settings})
    print('Registered P1, P2 and P3 for the failure study')


def train(group, config):
    out = LOGS / group
    out.mkdir(exist_ok=True, parents=True)
    text = config.read_text()
    name = re.search(r'^name: (.+)$', text, re.M)[1]
    steps = int(re.search(r'^n_updates: (\d+)$', text, re.M)[1])
    parent = PI['P1' if group in ('P2', 'P3') else 'P0']
    if not (parent/'model.safetensors').is_file():
        raise FileNotFoundError(parent/'model.safetensors')
    if PI[group].exists() or PI[group].is_symlink() or (out/'train'/name).exists():
        raise FileExistsError(f'{group} already has outputs. Use a clean run directory.')
    source = ROOT / 'final_pj/third_party/INT-ACT'
    entry = source/'src/agent/run.py' if group == 'P1' else HERE/(
        'train_p4_entry.py' if group == 'P4' else 'train_entry.py')
    cmd = [TRAIN_PY, '-m', 'torch.distributed.run', '--standalone',
           '--nnodes=1', '--nproc_per_node=4', entry, '--config_path', config]
    env = dict(os.environ, VLA_LOG_DIR=str(out), VLA_WANDB_ENTITY='disabled',
               VLA_DATA_DIR=str(ROOT/'data/bridge_224' if group=='P1' else ROOT/'data'),
               TORCHINDUCTOR_CACHE_DIR=str(ROOT/'uvs/cache/inductor'/group),
               OMP_NUM_THREADS='8', PYTHONUNBUFFERED='1')
    subprocess.run(cmd, env=env, cwd=source if group=='P1' else ROOT, check=True)
    markers = list((out/'train'/name).glob(f'*/checkpoint/step_{steps}/COMPLETE.json'))
    if len(markers) != 1 or not (markers[0].parent/'model.safetensors').is_file():
        raise RuntimeError(f'Expected one completed step_{steps} in {out}')
    PI[group].parent.mkdir(exist_ok=True, parents=True)
    PI[group].symlink_to(os.path.relpath(markers[0].parent, PI[group].parent),
                         target_is_directory=True)
    print('Checkpoint registered', group, digest(PI[group]/'model.safetensors'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='*', metavar='P1..P4')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Train selected groups, in order')
    mode.add_argument('--register', action='store_true', help='Pin P1/P2/P3 for the supplement')
    args = parser.parse_args()
    if any(g not in ('P1','P2','P3','P4') for g in args.groups):
        parser.error('Groups must be P1, P2, P3 or P4')
    if args.run and not args.groups:
        parser.error('Specify at least one group to start training')
    if args.register and args.groups:
        parser.error('--register takes no groups')
    if args.register:
        pin_supplement()
    else:
        for group in args.groups or ['P1','P2','P3','P4']:
            cfg = render(group)
            print('Rendered', cfg.relative_to(ROOT))
            if args.run:
                train(group, cfg)
