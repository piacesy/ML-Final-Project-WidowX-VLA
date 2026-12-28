"""Bounded queue for the single-seed WidowX supplement."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import time

from failure_study import (DATA, HERE, MODELS, ROOT, RUN, TRAIN_PY, WEIGHTS,
                           atomic_json, digest, freeze, read)
from failure_eval import evaluate
from failure_report import report
from common import revision

SEED=42
INDEX=DATA/f'seed_{SEED}'
ORDER=['E1R','E2','E3','M50','E4','D10','D50']
STOP=RUN/'STOP'


def status(state,**fields):
    row=dict(state=state,at=time.strftime('%FT%TZ',time.gmtime()),**fields)
    atomic_json(RUN/'status.json',row)
    print(row,flush=True)


def check_stop():
    if STOP.exists():
        status('STOPPED')
        raise SystemExit(0)


def validate():
    proof=read(RUN/'preflight_42.json')
    assert proof['passed'] and proof['seed']==SEED
    files=list(HERE.glob('failure_*.py'))+[HERE/x for x in ('matched_eval_client.py','matched_eval_queue.py',
           'train_entry.py','pi0_server.py','configs/pi0_stage2_model.json')]
    files += [ROOT/'final_pj/third_party/INT-ACT/src/agent/trainer.py',
              DATA/'train.json',DATA/'triples.json',DATA/'cuts.json',RUN/'preflight_42.json']
    for group in ORDER:
        entry=proof['groups'][group]
        assert entry['config']==digest(INDEX/f'{group}.yaml')
        assert entry['plan']==digest(INDEX/f'{group}.npy')==read(INDEX/f'{group}.json')['sha256']
        assert entry['checked_slots']==64 and entry['total_actions']==proof['groups']['E1R']['total_actions']
        files.extend(INDEX/f'{group}.{suffix}' for suffix in ('yaml','npy','json'))
    p1=read(MODELS)['settings']['P1']
    assert digest(Path(p1['path'])/'model.safetensors')==p1['sha256']
    return dict(seed=SEED,order=ORDER,initial=p1,updates=500,global_batch=256,
                files={str(p.relative_to(ROOT)):digest(p) for p in files})


def check_files(plan):
    for name,expected in plan['files'].items():
        if digest(ROOT/name)!=expected:
            raise RuntimeError('Frozen input changed: '+name)


def latest(folder):
    candidates=[]
    for marker in (folder/'train').glob('*/*/checkpoint/**/COMPLETE.json'):
        cp=marker.parent
        if not re.fullmatch(r'step_\d+',cp.name):
            continue
        meta=read(marker)
        step=int(cp.name[5:])
        assert step==meta['update'] and step in (100,200,300,400,500)
        assert all((cp/k).stat().st_size==size for k,size in meta['files'].items())
        candidates.append((step,cp))
    return max(candidates,default=(0,None))


def train(group):
    folder=WEIGHTS/group
    folder.mkdir(exist_ok=True,parents=True)
    logdir=RUN/'training'/group
    logdir.mkdir(exist_ok=True,parents=True)
    config=INDEX/f'{group}.yaml'
    spec=read(INDEX/f'{group}.json')
    start,checkpoint=latest(folder)
    if (folder/'completed.json').exists():
        assert read(folder/'completed.json')['plan']==spec['sha256'] and start==500
        return
    if start:
        text=config.read_text().replace('resume_run: false','resume_run: true')
        text=re.sub(r'^load_from_checkpoint:.*$',f'load_from_checkpoint: {checkpoint}',text,flags=re.M)
        config=logdir/f'resume_{start}.yaml'
        config.write_text(text)
    status('TRAINING',group=group,start=start,log=str(logdir/'train.log'))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='8',
             STUDY_GROUP=group,STUDY_SEED=str(SEED),STUDY_START=str(start*256),
             VLA_LOG_DIR=str(folder),PYTHONUNBUFFERED='1',TF_NUM_INTRAOP_THREADS='4',
             TF_NUM_INTEROP_THREADS='2',TORCHINDUCTOR_CACHE_DIR=str(ROOT/'uvs/cache/torchinductor-stage2'))
    runtime=folder/f'supplement_{group}_runtime.json'
    # In case of interruption after saving step 500 but before counts were
    # flushed, loading that checkpoint reconstructs counters with zero updates.
    if start<500 or not runtime.exists():
        cmd=[TRAIN_PY,'-m','torch.distributed.run','--standalone','--nproc_per_node=4',
             HERE/'failure_train.py','--config_path',config]
        with (logdir/'train.log').open('a') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    state=read(runtime)
    assert state['completed'] and state['sample_presentations']==128000
    assert state['actual_global_batch']==256 and state['world_size']==4
    assert state['source_sample_counts']==spec['sources'],(state['source_sample_counts'],spec['sources'])
    last,path=latest(folder)
    assert last==500
    freeze(folder/'completed.json',dict(path=str(path),sha256=digest(path/'model.safetensors'),
                group=group,plan=spec['sha256'],counts=state['source_sample_counts']))
    atomic_json(logdir/'runtime.json',state)


def ready_validation():
    return all((RUN/'val'/g/'complete.json').is_file() for g in ['P2','P3'])


def check_memory():
    # Keep memory headroom above the observed training peak.
    while True:
        check_stop()
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'],text=True)
        free=[int(n) for n in raw.split()]
        if len(free)>=4 and min(free[:4])>=46000:
            return
        status('WAITING_FOR_GPU_MEMORY',free_mib=free)
        time.sleep(60)


def validation():
    status('VALIDATING',suite='val',groups=['P2','P3'],target=748)
    # The original validation workers may already own this lock. Wait instead of
    # allocating another model; recover uncommitted episodes after a restart.
    (RUN/'val').mkdir(exist_ok=True)
    while not ready_validation():
        check_stop()
        with (RUN/'val/evaluation.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                counts={g:len(list((RUN/'val'/g).glob('widowx*/*_val_*.json'))) for g in ('P2','P3')}
                status('VALIDATING',episodes=counts,target=748)
                time.sleep(30)
                continue
        if not ready_validation():
            evaluate('val',['P2','P3'])
    report('val',['P2','P3'])


def main(dry):
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_stop()
        if (RUN/'COMPLETE.json').exists():
            return
        plan=validate()
        if dry:
            print('Checked all plans, configs and parent weight',flush=True)
            return
        freeze(RUN/'queue.json',plan)
        validation()
        done=[]
        for group in ORDER:
            check_stop()
            check_files(plan)
            check_memory()
            train(group)
            check_stop()
            status('EVALUATING',group=group,target=120)
            evaluate('formal',[group])
            done.append(group)
            results=report('formal',done)
        atomic_json(RUN/'COMPLETE.json',dict(order=done,commit=revision(),scores=results['scores']))
        status('COMPLETE',groups=done)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    try:
        main(args.check)
    except BlockingIOError:
        raise
    except Exception as exc:
        if not args.check:
            status('ERROR',error=repr(exc))
        raise
