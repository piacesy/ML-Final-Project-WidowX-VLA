"""Six bounded, independent runs of the original paired training and formal evaluation.

Run in the sim uv environment. Both protocols and data are checked
before allocating memory. No validation rollouts or earlier 42 runs are repeated.
"""
import argparse
import fcntl
from pathlib import Path
import shutil

import failure_eval
import failure_queue as queue
import failure_report
from common import revision
from failure_study import (DATA, HERE, MODELS, ROOT, RUN, STATE, WEIGHTS, atomic_json,
                           digest, freeze, read)
from prepare_widowx_replicates import GROUPS, SEEDS, verify_pairing

OUT = RUN/'replicates'
BASE = RUN/'queue.json'
MANIFEST = OUT/'widowx_replicates.json'


def inputs():
    first = dict(queue=read(BASE), queue_sha256=digest(BASE))
    assert first['queue'] == queue.validate()
    queue.check_files(first['queue'])
    files = [BASE, STATE, RUN/'formal/states.json', HERE/'prepare_widowx_replicates.py',
             HERE/'run_widowx_replicates.py', HERE/'common.py', MODELS,
             HERE/'run_widowx_replicates.sh', HERE/'data_extension.py', HERE/'rollout.py',
             HERE/'collect_teacher.py', HERE.parent/'submission/b_class/configs/model.json',
             HERE.parent/'submission/b_class/configs/bridge_statistics.json']
    parent = first['queue']['initial']
    assert parent == read(MODELS)['settings']['P1']
    # The full digest is checked on the GPU host, too.
    assert digest(Path(parent['path'])/'model.safetensors') == parent['sha256']
    rows = read(RUN/'formal/states.json')['states']
    assert len(rows) == 120 and len({r['state_id'] for r in rows}) == 120
    seeds = {}
    for seed in SEEDS:
        folder = OUT/f'seed_{seed}'
        index = DATA/f'seed_{seed}'
        proof = read(folder/f'preflight_{seed}.json')
        pairing = verify_pairing(seed)
        assert proof['passed'] and proof['seed'] == seed and list(proof['groups']) == list(GROUPS)
        assert pairing == read(folder/'pairing.json')
        for group in GROUPS:
            item = proof['groups'][group]
            assert item['config'] == digest(index/f'{group}.yaml')
            assert item['plan'] == digest(index/f'{group}.npy')
            assert item['checked_slots'] == 64
            assert item['total_actions'] == proof['groups']['E1R']['total_actions']
            assert item['sim_actions'] == pairing['valid_sim_actions']
            files.extend(index/f'{group}.{ext}' for ext in ('json','yaml','npy'))
        files.extend([folder/'pairing.json',folder/f'preflight_{seed}.json'])
        seeds[str(seed)] = dict(proof=proof, pairing=pairing)
    return dict(groups=list(GROUPS), seeds=seeds, initial=parent, reference_seed=42,
                primary='E3 - E2, paired per seed on 30 carrot and 30 cube states',
                secondary=['E2 - E1R','E3 - E1R'], seed_42_queue=first['queue_sha256'],
                updates=500, batch=256, episodes_per_model=120, model_seeds_fixed=True,
                files={str(p.relative_to(ROOT)):digest(p) for p in files})


def configure(seed):
    # Reuse the seed-42 queue's exact train(), latest(), evaluate() and report().
    # Bind only this sequential driver's module variables, never alter frozen sources.
    folder = OUT/f'seed_{seed}'
    queue.SEED = seed
    queue.INDEX = DATA/f'seed_{seed}'
    queue.WEIGHTS = failure_eval.WEIGHTS = WEIGHTS/f'seed_{seed}'
    queue.RUN = failure_eval.RUN = failure_report.RUN = folder
    assert queue.STOP == RUN/'STOP'
    return folder


def run(plan):
    assert read(RUN/'COMPLETE.json')['order'] == read(BASE)['order'], 'Seed 42 not complete'
    assert read(RUN/'status.json')['state'] == 'COMPLETE'
    reference = read(RUN/'formal/states.json')
    original = failure_report.episodes(RUN/'formal', 'E1R', reference['states'], False)
    summary = {}
    for seed in SEEDS:
        folder = configure(seed)
        done = []
        for group in GROUPS:
            queue.check_stop()
            queue.check_files(plan)
            queue.check_files(read(BASE))
            assert read(MANIFEST) == plan
            finished = (queue.WEIGHTS/group/'completed.json').exists()
            phase = 'VERIFYING' if finished else 'TRAINING'
            atomic_json(OUT/'status.json',dict(seed=seed,group=group,state=phase))
            if not finished:
                # Three retained checkpoints plus one atomic write use roughly 45 GiB.
                if shutil.disk_usage(WEIGHTS).free < 48*1024**3:
                    raise RuntimeError('Insufficient free space for atomic checkpoint writes')
                print(f'Training seed {seed}, group {group}',flush=True)
                queue.check_memory()
            queue.train(group)
            runtime = read(queue.WEIGHTS/group/f'supplement_{group}_runtime.json')
            assert runtime['source_sample_counts'] == read(queue.INDEX/f'{group}.json')['sources']
            assert runtime['final_update'] == 500 and runtime['actual_global_batch'] == 256
            freeze(folder/'training'/group/'runtime.json',runtime)
            queue.check_stop()
            atomic_json(OUT/'status.json',dict(seed=seed,group=group,state='EVALUATING'))
            queue.status('EVALUATING',seed=seed,group=group,target=120)
            failure_eval.evaluate('formal',[group])
            assert read(folder/'formal/states.json') == reference
            observed = failure_report.episodes(folder/'formal',group,reference['states'],False)
            assert observed.keys() == original.keys()
            for sid, rec in observed.items():
                assert all(rec[k] == original[sid][k] for k in ('initial_crop','reset','model_seed','env_seed')),sid
            done.append(group)
            results = failure_report.report('formal',done)
        assert set(done) == set(GROUPS)
        summary[str(seed)] = dict(groups=done, scores=results['scores'], primary=results['paired']['E2->E3']['primary'])
        freeze(folder/'COMPLETE.json',summary[str(seed)])
        queue.status('COMPLETE',seed=seed,groups=done)
    atomic_json(OUT/'COMPLETE.json',dict(manifest=digest(MANIFEST),commit=revision(),results=summary))
    atomic_json(OUT/'status.json',dict(state='COMPLETE',seeds=list(SEEDS),groups=list(GROUPS)))


def main():
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--freeze',action='store_true',help='Record the exact new run inputs')
    modes.add_argument('--check',action='store_true',help='Verify six pinned plans and parent, no GPU work')
    modes.add_argument('--run',action='store_true',help='Train and evaluate after the first seven arms finish')
    args = p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = inputs()
        if args.freeze:
            freeze(MANIFEST, plan)
        assert read(MANIFEST) == plan
        print('Verified',str(MANIFEST),digest(MANIFEST),flush=True)
        if args.run:
            with (RUN/'queue.lock').open('a') as shared:
                fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not (OUT/'COMPLETE.json').exists():
                    try:
                        run(plan)
                    except Exception as exc:
                        atomic_json(OUT/'error.json',dict(error=repr(exc)))
                        raise


if __name__=='__main__':
    main()
