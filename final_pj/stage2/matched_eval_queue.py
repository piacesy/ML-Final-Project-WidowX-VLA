"""Evaluate a named subset or the full paired protocol on the current machine."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import PROJECT, ROOT, TASKS, atomic_json, digest

HERE = PROJECT / 'stage2'
OUT = PROJECT / 'results/stage2/openvla_full_matched_eval_v1'
WEIGHTS = ROOT / 'checkpoints/openvla_full_matched_v1'
B = PROJECT / 'submission/b_class'
SIM = ROOT / 'uvs/final-pj-sim/.venv/bin/python'
SCRIPT = Path(__file__).resolve()
MANIFESTS = {'stage2': HERE/'manifests/states_v2.json', 'course': B/'configs/formal_states.json'}
ORDER = ['P4','F4','P0','O0','P1','F1','P2','F2','P3','F3']
COURSE = ['P0','O0','P1','F1']
SMOKE = ['P4','F4','F1']


def read(path):
    return json.loads(path.read_text())


def report(file, state, **fields):
    atomic_json(OUT/file, dict(state=state, utc=time.strftime('%FT%TZ', time.gmtime()), **fields))


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Evaluation inputs changed: {path}')
    else:
        atomic_json(path, value)


def states():
    for path in MANIFESTS.values():
        assert digest(path) == path.with_suffix('.sha256').read_text().split()[0]
    stage = read(MANIFESTS['stage2'])['partitions']
    course = read(MANIFESTS['course'])
    groups = dict(stage2=stage['formal'], course=[dict(r, model_seed=course['model_seed']) for r in course['episodes']],
                  smoke=[next(r for r in stage['development'] if r['task'] == TASKS[0])])
    for suite, counts in [('stage2',[30,30,30,30]), ('course',[10,10,0,0]), ('smoke',[1,0,0,0])]:
        rows = groups[suite]
        assert [sum(r['task']==t for r in rows) for t in TASKS] == counts
        assert len({r['state_id'] for r in rows}) == len(rows)
    assert not {r['state_id'] for r in groups['smoke']} & {r['state_id'] for r in groups['stage2']}
    return groups


def checkpoints(models):
    from pi0_runs import PI
    paths = {**PI, 'O0': ROOT/'checkpoints/openvla-7b',
             **{g:WEIGHTS/g for g in ('F1','F2','F3','F4')}}
    paths = {m:paths[m] for m in models}
    expected = {'P0': '229db1ecbab7025e02a6bc7e251dce6ca2a8102351b78ada462d2a5a46440b72'}
    identities = {}
    for name, p in paths.items():
        if name.startswith('P'):
            file = p/'model.safetensors'
        elif name == 'O0':
            file = p/'DOWNLOAD_COMPLETE.json'
            meta = read(file)
            assert meta['revision'] == read(HERE/'manifests/openvla_model.json')['revision']
            assert meta['sha256'] and all(digest(p/k) == sha for k, sha in meta['sha256'].items())
        else:
            file = p/'COMPLETE.json'
            info = read(file)
            assert info['config']['group']==name and (p/'action_statistics.json').is_file()
            index = read(p/'full_model/model.safetensors.index.json')
            assert {'full_model/'+v for v in index['weight_map'].values()} == set(info['weight_sha256'])
            assert all(digest(p/key)==sha for key,sha in info['weight_sha256'].items())
        identity = digest(file)
        if name in expected:
            assert identity==expected[name], f'Wrong frozen weight: {name}'
        identities[name] = dict(checkpoint=str(p), checkpoint_sha256=identity)
        if name.startswith('F'):
            identities[name]['action_stats_sha256'] = digest(p/'action_statistics.json')
    return identities


def job_for(plan, model, suite, rows):
    meta = dict(model=model, suite=suite, **plan['models'][model], protocol_id=signature(plan),
                manifest_sha256=plan['manifests']['course' if suite=='course' else 'stage2'])
    return dict(meta, states=rows)


def worker(output, job, gpu):
    import yaml
    source = output/f'job_{gpu}.json'
    freeze(source, job)
    finished = output/f'worker_{gpu}_complete.json'
    if finished.is_file():
        assert read(finished)['job_sha256']==digest(source)
        for row in job['states']:
            marker = output / row['task'] / (row['state_id']+'.json')
            assert read(marker)['protocol_id']==job['protocol_id'] and marker.with_suffix('.mp4').is_file()
        return
    with socket.socket() as sock:
        sock.bind(('localhost',0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               VLA_LOG_DIR=str(output), OMP_NUM_THREADS='4')
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','GROUP_RANK','LOCAL_WORLD_SIZE'):
        env.pop(key,None)
    if job['model'].startswith('P'):
        cfg = dict(name='matched_eval',seed=42,use_torch_compile=False,use_amp=False,use_bf16=False,
                   pi0_native_mixed_precision=True,freeze_lm_head=True,freeze_vlm=False,use_wandb=False,
                   global_batch_size=1,per_device_batch_size=1,
                   eval_cfg=dict(simulator_name='simpler',env_adapter='BridgeSimplerAdapter',host='localhost',port=port,
                                 task_list=list(dict.fromkeys(r['task'] for r in job['states'])),n_eval_episode=1,
                                 recording=False,action_step=4,pretrained_model_path=job['checkpoint']),
                   env=dict(dataset_statistics_path=str(B/'configs/bridge_statistics.json')))
        cfgfile = output/f'config_{gpu}.yaml'
        model_config = B/'configs/model.json'
        cfgfile.write_text(yaml.safe_dump(cfg)+f'\nmodel_cfg: !include {model_config}\n')
        cmd = [ROOT/'uvs/final-pj-train/.venv/bin/python',HERE/'pi0_server.py','--config_path',cfgfile]
    else:
        cmd = [ROOT/'uvs/final-pj-openvla/.venv/bin/python',HERE/'openvla_server.py','--checkpoint',job['checkpoint'],
               '--port',str(port),'--metadata',output/f'policy_{gpu}.json']
    with (output/f'server_{gpu}.log').open('a') as sl, (output/f'client_{gpu}.log').open('a') as cl:
        server = subprocess.Popen(cmd,env=env,stdout=sl,stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+600
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy server exited: {sl.name}')
                try:
                    with socket.create_connection(('localhost',port),timeout=1): break
                except OSError:
                    if time.monotonic()>deadline: raise TimeoutError(sl.name)
                    time.sleep(1)
            subprocess.run([SIM,HERE/'matched_eval_client.py',source,str(port)],env=env,
                           check=True,stdout=cl,stderr=subprocess.STDOUT)
        finally:
            server.terminate()
            try: server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    atomic_json(finished,dict(job_sha256=digest(source),episodes=len(job['states'])))


def selected(groups, args):
    choices = {'smoke':SMOKE, 'stage2':ORDER, 'course':COURSE}
    for suite in (choices if args.suite == 'all' else [args.suite]):
        allowed = choices[suite]
        models = args.models or allowed
        for model in models:
            if suite == 'course' and model not in allowed:
                if args.suite == 'all':
                    continue
                raise ValueError('The two-task protocol only includes P0, O0, P1, F1')
            yield suite, model, groups[suite]


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(args):
    groups = states()
    blocks = list(selected(groups, args))
    models = list(dict.fromkeys(m for _,m,_ in blocks))
    total = sum(len(rows) for suite,m,rows in blocks if suite != 'smoke')
    for suite, name, rows in blocks:
        print(suite, name, len(rows), flush=True)
    print('Scored episodes', total, flush=True)
    if args.check:
        return
    from numpy import percentile
    plan = dict(models=checkpoints(models), manifests={k:digest(v) for k,v in MANIFESTS.items()},
                files={p.name:digest(p) for p in [SCRIPT,HERE/'matched_eval_client.py',HERE/'pi0_server.py',
                       HERE/'openvla_server.py',HERE/'openvla_shared.py',HERE/'rollout.py',B/'configs/bridge_statistics.json',B/'configs/model.json']},
                common_crop_area=.9, executed_actions_per_call=1, expected_scored_episodes=total, gpus=args.gpus,
                course_model_seed='once per model for 20 ordered episodes', stage2_model_seed='per manifest row',
                blocks=[[s,m] for s,m,_ in blocks])
    freeze(OUT/'plan.json',plan)
    compared = {}
    episodes, results = [], []
    for suite, model, rows in blocks:
        if (OUT/'STOP').exists():return
        output = OUT/suite/model
        output.mkdir(parents=True,exist_ok=True)
        report('status.json','RUNNING',suite=suite,model=model,scored_completed=len(episodes),expected=total)
        parts = [[r for r in rows if r['task']==task] for task in TASKS] if suite=='stage2' else [rows]
        if len(parts) > len(args.gpus):
            parts = [sum(parts[i::len(args.gpus)], []) for i in range(len(args.gpus))]
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            jobs = [pool.submit(worker,output,job_for(plan,model,suite,part),args.gpus[i]) for i,part in enumerate(parts)]
            for future in jobs:future.result()
        block = []
        for row in rows:
            item = read(output/row['task']/(row['state_id']+'.json'))
            assert all(item[k]==v for k,v in row.items()) and item['model']==model
            assert item['protocol_id']==signature(plan) and item['checkpoint_sha256']==plan['models'][model]['checkpoint_sha256']
            assert item['exception'] or item['control_steps']==item['policy_calls']==row['max_steps']
            key = (suite,row['state_id'])
            identity = (item['reset_info'],item['initial_crop_sha256'])
            assert compared.setdefault(key,identity)==identity, f'Unpaired reset: {key} {model}'
            if suite=='smoke':
                assert not item['exception'] and item['initial_crop_sha256']==compared.setdefault(('smoke-pixels',key),item['initial_crop_sha256'])
                continue
            block.append(item)
            episodes.append({k:item[k] for k in ('suite','model','task','state_id','env_seed','model_seed','success',
                'control_steps','policy_calls','stable_grasp','exception','elapsed_seconds','checkpoint_sha256','manifest_sha256')} |
                {'video':str((output/item['video']).relative_to(OUT)),
                 'reset_sha256':signature(item['reset_info']), 'initial_crop_sha256':item['initial_crop_sha256']})
        if block:
            for task in dict.fromkeys(x['task'] for x in block):
                rr = [x for x in block if x['task']==task]
                timings = [t*1000 for x in rr for t in x['infer_seconds']]
                results.append(dict(suite=suite,model=model,task=task,episodes=len(rr),successes=sum(x['success'] for x in rr),
                                    success_rate=sum(x['success'] for x in rr)/len(rr),exceptions=sum(bool(x['exception']) for x in rr),
                                    rpc_ms_p50=float(percentile(timings,50)) if timings else None,
                                    rpc_ms_p95=float(percentile(timings,95)) if timings else None))
            write_csv(OUT/'episodes.csv',episodes)
            write_csv(OUT/'task_results.csv',results)
    assert len(episodes)==len({(r['suite'],r['model'],r['state_id']) for r in episodes})==total
    scores = []
    for suite,model,_ in blocks:
        if suite=='smoke':continue
        tasks = [v for v in results if v['suite']==suite and v['model']==model]
        scores.append(dict(suite=suite,model=model,episodes=sum(v['episodes'] for v in tasks),
                           mean_success_rate=sum(v['success_rate'] for v in tasks)/len(tasks)))
    if scores:
        write_csv(OUT/'scores.csv',scores)
    atomic_json(OUT/'COMPLETE.json',dict(episodes=len(episodes),protocol_id=signature(plan),paired_resets=True))
    report('status.json','COMPLETE',scored_completed=total)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['all','stage2','course','smoke'], default='all')
    parser.add_argument('--models', nargs='+', choices=ORDER)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0,1,2,3])
    parser.add_argument('--output', type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Validate state manifests only, without GPU or checkpoints')
    mode.add_argument('--run', action='store_true', help='Verify weights, then launch local policy and simulation workers')
    args = parser.parse_args()
    if args.models and len(args.models) != len(set(args.models)):
        parser.error('Model names must be unique')
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus)<0 or len(args.gpus)>4:
        parser.error('Specify one to four distinct GPU numbers')
    OUT = args.output.resolve()
    if args.check:
        run(args)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT/'evaluation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
