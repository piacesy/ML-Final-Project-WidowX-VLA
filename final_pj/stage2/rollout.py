"""Resumable, per-task rollout worker for collection and frozen evaluation.

Each task has one file lock. A JSON marker commits an episode only after the NPZ
and video are complete. Checkpoints, states and code are pinned in run metadata.
"""
import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import numpy as np
from common import ROOT, PROJECT, TASKS, TEACHER, atomic_json, digest, revision
from collect_teacher import action_env_to_bridge, jsonable

TRAIN = ROOT/'uvs/final-pj-train/.venv/bin/python'
SIM = ROOT/'uvs/final-pj-sim/.venv/bin/python'


def selected_states(args):
    manifest = json.loads(args.manifest.read_text())
    if args.partition == 'collection':
        train = [r for r in manifest['partitions']['train'] if r['task']==TASKS[args.task_index]]
        val = [r for r in manifest['partitions']['val'] if r['task']==TASKS[args.task_index]]
        rows=[]
        for i in range(max(len(train),4*len(val))):
            if i<len(train):rows.append(train[i])
            if i%4==3 and i//4<len(val):rows.append(val[i//4])
    else:
        rows=[r for r in manifest['partitions'][args.partition] if r['task']==TASKS[args.task_index]]
    return rows[:args.limit] if args.limit else rows


def rpc(policy, request, timeout=60):
    def expired(*_):raise TimeoutError('Policy RPC exceeded timeout')
    old=signal.signal(signal.SIGALRM,expired)
    signal.alarm(timeout)
    try:return policy.infer(request)
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,old)


def client(args):
    import cv2
    import draccus
    import imageio.v2 as imageio
    import simpler_env
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from policy_server_client.websocket_policy_client import WebsocketPolicyClient
    from src.agent.configuration_pipeline import TrainPipelineConfig
    from src.experiments.env_adapters.simpler import BridgeSimplerAdapter
    cfg=draccus.parse(TrainPipelineConfig,config_path=str(args.config),args=[])
    policy=WebsocketPolicyClient('localhost',cfg.eval_cfg.port)
    rpc(policy,{'new_model_path':str(args.checkpoint)},timeout=600)
    adapter=BridgeSimplerAdapter(cfg)
    task=TASKS[args.task_index]
    taskdir=args.output/task
    taskdir.mkdir(parents=True,exist_ok=True)
    meta=json.loads((args.output/f'run_{args.task_index}.json').read_text())
    successes={'train':0,'val':0}
    rows=selected_states(args)
    for row in rows:
        marker=taskdir/(row['state_id']+'.json')
        if marker.exists():
            r=json.loads(marker.read_text())
            if r['manifest_sha256']!=meta['manifest_sha256'] or r['checkpoint_sha256']!=meta['checkpoint_sha256']:
                raise ValueError('Resume input identity mismatch')
            if r['partition'] in successes:successes[r['partition']]+=int(r['success'])
    started=time.monotonic()
    for row in rows:
        if args.hours and time.monotonic()-started>args.hours*3600:break
        split=row['partition']
        if args.target and split in successes and successes[split]>=(args.target*.8 if split=='train' else args.target*.2):
            continue
        stem=row['state_id'];marker=taskdir/(stem+'.json')
        if marker.exists():continue
        env=simpler_env.make(task);native=env.unwrapped
        native._xy_configs=[np.array(row['init_xys'])]
        native._quat_configs=[np.array(row['init_rot_quats'])]
        obs,reset_info=env.reset(seed=row['env_seed'],options={'obj_init_options':{'episode_id':0}})
        controller=native.agent.controller
        assert controller.controllers['arm']._normalize_action is False
        instruction=env.get_language_instruction()
        frames=[];raw_states=[];states=[];actions=[];labels=[];success_trace=[];rewards=[];terms=[];truncs=[]
        video=taskdir/(stem+'.mp4');tmpvideo=taskdir/(stem+'.partial.mp4')
        writer=imageio.get_writer(tmpvideo,fps=5,macro_block_size=1)
        info={};error='';start=time.monotonic();plan=deque();infer_times=[]
        def observe(ob):
            image=np.ascontiguousarray(get_image_from_maniskill2_obs_dict(env,ob))
            writer.append_data(image)
            small=cv2.resize(image,(224,224),interpolation=cv2.INTER_LANCZOS4)
            ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(small,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise ValueError('JPEG encode failed')
            frames.append(encoded.tobytes())
            raw_states.append(np.array(ob['agent']['eef_pos'],dtype=np.float32))
            states.append(np.array(adapter.preprocess_proprio(ob),dtype=np.float32))
            return image
        try:
            rpc(policy,{'reset':True})
            image=observe(obs)
            for step in range(row['max_steps']):
                if not plan:
                    request={'observation.images.top':image,'observation.state':obs,'task':instruction}
                    if step==0:request['_episode_seed']=row['model_seed']
                    tick=time.monotonic();chunk=np.asarray(rpc(policy,request))
                    infer_times.append(time.monotonic()-tick)
                    if chunk.ndim!=2 or chunk.shape[1]!=7 or not np.isfinite(chunk).all():
                        raise ValueError(f'Invalid action {chunk.shape}')
                    plan.extend(chunk[:4])
                action=np.array(plan.popleft(),dtype=np.float32,copy=True)
                if not np.isin(action[6],[-1.,1.]):raise ValueError('Gripper must be binary')
                obs,reward,terminated,truncated,info=env.step(action.copy())
                actions.append(action);labels.append(action_env_to_bridge(action))
                success_trace.append(bool(info.get('success',False)));rewards.append(float(reward))
                terms.append(bool(terminated));truncs.append(bool(truncated))
                image=observe(obs)
                if truncated:break
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
        finally:
            writer.close();env.close()
        success=bool(info.get('success',False)) and not error
        arrays=dict(image_jpeg_blob=np.frombuffer(b''.join(frames),dtype=np.uint8),
                    image_jpeg_offsets=np.cumsum([0]+[len(x) for x in frames],dtype=np.int64),
                    state_raw=np.asarray(raw_states,dtype=np.float32),
                    state_bridge=np.asarray(states,dtype=np.float32),
                    action_env=np.asarray(actions,dtype=np.float32).reshape(-1,7),
                    action_bridge=np.asarray(labels,dtype=np.float32).reshape(-1,7),
                    success_trace=np.asarray(success_trace,bool),reward=np.asarray(rewards,np.float32),
                    terminated=np.asarray(terms,bool),truncated=np.asarray(truncs,bool))
        npz=taskdir/(stem+'.npz');tmpnpz=npz.with_suffix('.partial.npz')
        np.savez_compressed(tmpnpz,**arrays);tmpnpz.replace(npz);tmpvideo.replace(video)
        record={**row,'schema_version':2,'language_instruction':instruction,'success':int(success),
                'exception':error,'control_steps':len(actions),'observation_count':len(states),
                'reset_info':jsonable(reset_info),'final_info':jsonable(info),
                'checkpoint_sha256':meta['checkpoint_sha256'],'manifest_sha256':meta['manifest_sha256'],
                'code_commit':meta['code_commit'],'arrays':str(npz.relative_to(args.output)),
                'npz_sha256':digest(npz),'video':str(video.relative_to(args.output)),
                'elapsed_seconds':time.monotonic()-start,'infer_seconds':infer_times}
        atomic_json(marker,record)
        if split in successes:successes[split]+=int(success)
        all_records=[json.loads(x.read_text()) for x in sorted(taskdir.glob('*.json'))]
        atomic_json(args.output/f'summary_{args.task_index}.json',dict(task=task,attempts=len(all_records),
                    successes=sum(r['success'] for r in all_records),by_split=successes,
                    errors=sum(bool(r['exception']) for r in all_records),last_state=stem))
        print(f'{stem} success={success} steps={len(actions)} error={error} totals={successes}',flush=True)
        if error:
            # Recreate the connection after a failed RPC. The failed attempt remains recorded.
            policy._ws.close()
            policy=WebsocketPolicyClient('localhost',cfg.eval_cfg.port)
    policy._ws.close()
    atomic_json(args.output/f'worker_{args.task_index}_finished.json',dict(code_commit=meta['code_commit'],
                manifest_sha256=meta['manifest_sha256'],successes=successes,elapsed=time.monotonic()-started))


def launch(args):
    import yaml
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/f'worker_{args.task_index}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runpath=args.output/f'run_{args.task_index}.json'
        meta=dict(schema_version=2,code_commit=revision(),manifest_sha256=digest(args.manifest),
                  checkpoint=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint/'model.safetensors'),
                  gpu=args.gpu,task_index=args.task_index,partition=args.partition,target=args.target)
        meta['implementation_files']={name:digest(PROJECT/'stage2'/name) for name in
                                      ['rollout.py','common.py','pi0_server.py','collect_teacher.py']}
        if runpath.exists():
            old=json.loads(runpath.read_text())
            for key in ['schema_version','manifest_sha256','checkpoint_sha256','partition','implementation_files']:
                if old[key]!=meta[key]:raise ValueError(f'Run changed on resume: {key}')
        else:atomic_json(runpath,meta)
        with socket.socket() as sock:sock.bind(('localhost',0));port=sock.getsockname()[1]
        cfg=dict(name='stage2_rollout',seed=42,use_torch_compile=False,use_amp=False,use_bf16=False,
                 pi0_native_mixed_precision=True,use_wandb=False,global_batch_size=1,per_device_batch_size=1,
                 freeze_lm_head=True,freeze_vlm=False,
                 eval_cfg=dict(simulator_name='simpler',env_adapter='BridgeSimplerAdapter',
                               task_list=[TASKS[args.task_index]],n_eval_episode=1,recording=False,
                               pretrained_model_path=str(args.checkpoint),host='localhost',port=port,action_step=4),
                 env=dict(dataset_statistics_path=str(PROJECT/'submission/b_class/configs/bridge_statistics.json')))
        config=args.output/f'config_{args.task_index}.yaml'
        model_config = PROJECT/'submission/b_class/configs/model.json'
        config.write_text(yaml.safe_dump(cfg,sort_keys=False)+f'\nmodel_cfg: !include {model_config}\n')
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),
            VLA_LOG_DIR=str(args.output))
        for key in ['RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK']:env.pop(key,None)
        with (args.output/f'server_{args.task_index}.log').open('a') as log:
            server=subprocess.Popen([str(TRAIN),str(PROJECT/'stage2/pi0_server.py'),'--config_path',str(config)],
                                    env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+600
                while True:
                    if server.poll() is not None:raise RuntimeError('Policy server exited')
                    try:
                        with socket.create_connection(('localhost',port),timeout=2):break
                    except OSError:
                        if time.monotonic()>deadline:raise TimeoutError('Server startup')
                        time.sleep(2)
                command=[str(SIM),str(Path(__file__).resolve()),'--role','client','--config',str(config)]
                for name in ['manifest','checkpoint','output','task_index','partition','target','limit','hours']:
                    command += ['--'+name.replace('_','-'),str(getattr(args,name))]
                subprocess.run(command,env=env,check=True)
            finally:
                server.terminate()
                try:server.wait(timeout=30)
                except subprocess.TimeoutExpired:server.kill();server.wait()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--role',choices=['run','client'],default='run')
    p.add_argument('--manifest',type=Path,default=PROJECT/'stage2/manifests/states_v2.json')
    p.add_argument('--checkpoint',type=Path,default=TEACHER)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--task-index',type=int,required=True,choices=range(4))
    p.add_argument('--partition',choices=['collection','development','formal'],default='collection')
    p.add_argument('--target',type=int,default=100)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--hours',type=float,default=6)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--config',type=Path)
    args=p.parse_args()
    for key in ['output','checkpoint','manifest']:setattr(args,key,getattr(args,key).resolve())
    if args.role=='client':client(args)
    else:launch(args)
