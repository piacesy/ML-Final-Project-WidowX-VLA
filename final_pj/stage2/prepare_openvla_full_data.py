"""Freeze Bridge and real-command simulation frame indices for recoverable full SFT."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import numpy as np
from common import ROOT, PROJECT, TASKS, atomic_json, digest

DEST=ROOT/'data/openvla_full_matched_v1'
RUN=PROJECT/'results/stage2/openvla_full_matched_v1'
BRIDGE=ROOT/'data/bridge_224/bridge_dataset/1.0.0'
SIM=ROOT/'data/widowx_stage2_v2_rlds'
QUOTAS=[6402,6426,6353,6369]

def bank(i, source, episodes):
    prefix=DEST/f'bank_{i:04d}'
    done=prefix.with_suffix('.json')
    if done.exists():
        return json.loads(done.read_text())
    offsets=[0]
    ids=[]
    times=[]
    actions=[]
    ranges=[]
    languages=[]
    dictionary={}
    with prefix.with_suffix('.jpgs.tmp').open('wb') as out:
        for eid, imgs, labels, prompts in episodes():
            n=len(labels)
            if not n or not any(prompts):
                continue
            assert len(imgs)>=n and len(prompts)>=n and np.isfinite(labels).all()
            start=len(times)
            for t in range(n):
                data=imgs[t]
                out.write(data)
                offsets.append(offsets[-1]+len(data))
                text=prompts[t].decode() if isinstance(prompts[t],bytes) else prompts[t]
                languages.append(dictionary.setdefault(text,len(dictionary)))
            ids.append(eid)
            times.extend(range(n))
            ranges.append((start,n))
            actions.append(labels)
        out.flush()
        os.fsync(out.fileno())
    prefix.with_suffix('.jpgs.tmp').replace(prefix.with_suffix('.jpgs'))
    with prefix.with_suffix('.npz.tmp').open('wb') as f:
        np.savez(f,offset=np.array(offsets,np.int64),t=np.array(times,np.int32),action=np.concatenate(actions),
                 language=np.array(languages,np.int32),ranges=np.array(ranges,np.int32))
    prefix.with_suffix('.npz.tmp').replace(prefix.with_suffix('.npz'))
    meta=dict(bank=i,source=source,count=len(times),episodes=ids,language=list(dictionary),
              jpeg_sha256=digest(prefix.with_suffix('.jpgs')),index_sha256=digest(prefix.with_suffix('.npz')))
    atomic_json(done,meta)
    return meta

def main():
    import tensorflow as tf
    from src.data.oxe.oxe_standardization_transforms import bridge_dataset_transform
    tf.config.set_visible_devices([],'GPU')
    @tf.function(input_signature=[tf.TensorSpec([None,7],tf.float32),tf.TensorSpec([None,7],tf.float32)])
    def labels(state,action):
        return bridge_dataset_transform(dict(observation=dict(state=state),action=action))['action']
    files=sorted(BRIDGE.glob('*-train.tfrecord-*'))
    assert len(files)==1024
    def real(i):
        path=files[i]
        def episodes():
            for j,raw in enumerate(tf.compat.v1.io.tf_record_iterator(str(path))):
                f=tf.train.Example.FromString(raw).features.feature
                prompts=f['steps/language_instruction'].bytes_list.value
                if not any(prompts):
                    continue
                arr=lambda k:np.asarray(f[k].float_list.value,np.float32).reshape(-1,7)
                a=labels(arr('steps/observation/state'),arr('steps/action')).numpy()
                yield f'{path.name}__{j}',f['steps/observation/image_0'].bytes_list.value,a,prompts
        return bank(i,'bridge_dataset',episodes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        metas=[]
        for meta in pool.map(real,range(len(files))):
            metas.append(meta)
            if len(metas)%64==0:
                print(f'indexed {len(metas)}/1024 real shards',flush=True)
    records=json.loads((SIM/'selected_records.json').read_text())
    assert digest(SIM/'selected_records.json')==json.loads((SIM/'DATASET_REPORT.json').read_text())['records_sha256']
    for k,task in enumerate(TASKS):
        def episodes():
            for r in records:
                if r['split']!='train' or r['task']!=task:
                    continue
                assert r['success'] and not r['exception'] and digest(ROOT/r['workspace_npz'])==r['npz_sha256']
                with np.load(ROOT/r['workspace_npz']) as z:
                    a=z['action_bridge']
                    offsets=z['image_jpeg_offsets']
                    blob=z['image_jpeg_blob']
                    assert len(offsets)==len(a)+2 and len(a)==r['valid_actions']
                    images=[blob[x:y].tobytes() for x,y in zip(offsets[:-2],offsets[1:-1])]
                    yield r['unique_id'],images,a,[r['language_instruction']]*len(a)
        metas.append(bank(len(files)+k,task,episodes))
    # Every row number points to a persisted (bank, original trajectory, timestep).
    lengths=np.array([m['count'] for m in metas])
    bounds=np.r_[0,np.cumsum(lengths)]
    ranges=[]
    for m in metas:
        with np.load(DEST/f"bank_{m['bank']:04d}.npz") as z:
            ranges.append(z['ranges']+[bounds[m['bank']],0])
    real_ranges=np.concatenate(ranges[:len(files)])
    # Verify sampled content against the independently archived P4 raw labels and JPEG bytes.
    shared=ROOT/'data/bridge_shared_stage2'
    idx=json.loads((shared/'indices.json').read_text())
    with np.load(shared/'shard_0000.npz') as ref:
        for j in range(32):
            eid,t=idx[j]['episode_id'],idx[j]['timestep']
            b=int(eid.split('.tfrecord-')[1][:5])
            pos=metas[b]['episodes'].index(eid)
            with np.load(DEST/f'bank_{b:04d}.npz') as table:
                off=int(table['ranges'][pos,0])+t
                np.testing.assert_array_equal(table['action'][off],ref['action'][j,0])
                l,h=table['offset'][off:off+2]
            with (DEST/f'bank_{b:04d}.jpgs').open('rb') as f:
                f.seek(int(l))
                lo,hi=ref['image_offsets'][j:j+2]
                assert f.read(int(h-l))==ref['image_blob'][lo:hi].tobytes()
    atomic_json(DEST/'banks.json',dict(bounds=bounds.tolist(),sources=[m['source'] for m in metas],
                 banks=[digest(DEST/f'bank_{i:04d}.json') for i in range(len(metas))],real_shards=len(files)))
    def stream(episodes,n,rng,buffer):
        chunks=[]
        used=0
        while used<n:
            blocks=[]
            for start,size in episodes[rng.permutation(len(episodes))]:
                selected=np.arange(start,start+size,dtype=np.int32)
                if size>100:
                    selected=rng.choice(selected,100,replace=False)
                blocks.append(selected)
            data=np.concatenate(blocks)
            # Bounded shuffle of a uniformly ordered trajectory stream.
            width=min(len(data),buffer)
            for j in range(len(data)-width):
                q=j+rng.integers(width)
                data[j],data[q]=data[q],data[j]
            rng.shuffle(data[-width:])
            chunks.append(data[:n-used])
            used+=len(chunks[-1])
        return np.concatenate(chunks)
    f1=stream(real_ranges,1513*1024,np.random.default_rng(42),200000)
    f2=stream(real_ranges,128000,np.random.default_rng(43),10000)
    f3=f2.copy()
    rng=np.random.default_rng(44)
    slots=rng.permutation(len(f3))[:sum(QUOTAS)]
    pointer=0
    for k,n in enumerate(QUOTAS):
        f3[slots[pointer:pointer+n]]=stream(ranges[len(files)+k],n,rng,10000)
        pointer+=n
    for group,plan in [('F1',f1),('F2',f2),('F3',f3)]:
        np.save(DEST/f'{group}.npy',plan)
        source_counts=np.array([np.count_nonzero((plan>=bounds[1024+k]) & (plan<bounds[1025+k])) for k in range(4)])
        assert source_counts.tolist()==(QUOTAS if group=='F3' else [0]*4)
        atomic_json(DEST/f'{group}.json',dict(group=group,rows=len(plan),index_sha256=digest(DEST/f'{group}.npy'),
                    banks_sha256=digest(DEST/'banks.json'),shared_p4_parity=32,
                    simulation=source_counts.tolist(),real=int(len(plan)-source_counts.sum()),max_frames_per_traj_draw=100,
                    bridge_first_frame='mask action and EOS',simulation_first_frame='keep actual command'))
        print(f'{group} frozen with {len(plan)} observations',flush=True)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with (DEST/'build.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if not all((DEST/f'{g}.json').exists() for g in ('F1','F2','F3')):
                main()
        except BaseException:
            (RUN/'DATA_FAILED').touch()
            raise
