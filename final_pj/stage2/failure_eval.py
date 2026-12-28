"""One job per GPU. Numeric model seeds and reset poses come from the frozen manifest."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from failure_study import HERE, MODELS, RUN, STATE, TASKS, WEIGHTS, states, freeze, read, digest, atomic_json
from matched_eval_queue import worker, signature


def weights(model):
    if model in ('P2', 'P3'):
        spec = read(MODELS)['settings'][model]
        path, sha = Path(spec['path']), spec['sha256']
    else:
        spec = read(WEIGHTS/model/'completed.json')
        path, sha = Path(spec['path']), spec['sha256']
    if digest(path/'model.safetensors') != sha:
        raise RuntimeError(f'Checkpoint mismatch for {model}')
    return dict(checkpoint=str(path), checkpoint_sha256=sha)


def evaluate(split, models):
    root = RUN/split
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = states(split)
    # Interleave each task across workers. Start with the two target tasks.
    order = TASKS[2:]+TASKS[:2]
    rows.sort(key=lambda r:(order.index(r['task']), r['episode_id']))
    assert len(models) in (1, 2)
    protocol = dict(split=split, states=rows, manifest_sha256=digest(STATE),
                    scripts={p:digest(HERE/p) for p in ['matched_eval_client.py', 'pi0_server.py', 'matched_eval_queue.py']})
    freeze(root/'states.json',protocol)
    width = 4//len(models)
    jobs = []
    for i, name in enumerate(models):
        out = root/name
        out.mkdir(exist_ok=True)
        if (out/'complete.json').is_file():
            assert read(out/'complete.json')['protocol']==signature(protocol)
            continue
        identity = weights(name)
        print('Verified',name,identity['checkpoint_sha256'],flush=True)
        for j in range(width):
            gpu = i*width+j
            job = dict(**identity, model=name if name.startswith('P') else 'P_'+name,
                       suite='failure_'+split, manifest_sha256=digest(STATE), record_outcomes=True,
                       protocol_id=signature(dict(protocol=protocol,model=name,**identity)),states=rows[j::width])
            jobs.append((out,job,gpu))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(worker,*args) for args in jobs]
        for f in futures:
            f.result()
    for name in models:
        out=root/name
        logs=[read(out/r['task']/(r['state_id']+'.json')) for r in rows]
        for r, log in zip(rows, logs):
            assert r['state_id']==log['state_id'] and len(log['outcomes'])==log['control_steps']
            if not log['exception']:
                assert log['control_steps']==r['max_steps'] and log['outcomes'][-1]['success']==bool(log['success'])
        freeze(out/'complete.json',dict(protocol=signature(protocol),episodes=len(rows),
              success=sum(r['success'] for r in logs),errors=sum(bool(r['exception']) for r in logs),
              weight=logs[0]['checkpoint_sha256']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',nargs='?',default='val')
    group=parser.parse_args().group
    if group=='val':
        evaluate('val',['P2','P3'])
    else:
        evaluate('formal',[group])
