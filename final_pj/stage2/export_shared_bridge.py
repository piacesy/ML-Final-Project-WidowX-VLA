"""Reservoir-sample common Bridge frame starts for P4 and F4.

Reads every training trajectory without decoding images. Uses the actual INT-ACT
Bridge transform for labels. A frozen archive is shared by both model trainers.
"""
import argparse
import heapq
import json
import os
from pathlib import Path
import numpy as np
from common import ROOT,PROJECT,atomic_json,digest,revision
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')


def main():
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from src.data.oxe.oxe_standardization_transforms import bridge_dataset_transform
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'data/bridge_shared_stage2')
    p.add_argument('--samples',type=int,default=128000)
    p.add_argument('--seed',type=int,default=20261113)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'MANIFEST.json').exists():raise FileExistsError('Shared archive already frozen')
    tf.config.set_visible_devices([],'GPU')
    @tf.function(input_signature=[tf.TensorSpec([None,7],tf.float32),
                                  tf.TensorSpec([None,7],tf.float32),tf.TensorSpec([None],tf.string)])
    def transform(state,action,language):
        # The upstream transform mutates its dictionary; create it inside tracing.
        return bridge_dataset_transform({'observation':{'state':state},'action':action,
                                         'language_instruction':language})
    builder=tfds.builder_from_directory(ROOT/'data/bridge_224/bridge_dataset/1.0.0')
    ds=builder.as_dataset(split='train',shuffle_files=False,decoders={'steps':tfds.decode.SkipDecoding()},
            read_config=tfds.ReadConfig(add_tfds_id=True,skip_prefetch=True,
                                       num_parallel_calls_for_interleave_files=4,interleave_cycle_length=4))
    rng=np.random.default_rng(args.seed);heap=[];seen=0;episodes=0
    for ep in tfds.as_numpy(ds):
        episodes+=1;s=ep['steps']
        if not np.any(s['language_instruction']!=b''):continue
        transformed=transform(tf.convert_to_tensor(s['observation']['state']),
            tf.convert_to_tensor(s['action']),tf.convert_to_tensor(s['language_instruction']))
        actions=transformed['action'].numpy();state=transformed['observation']['proprio'].numpy()
        language=transformed['language_instruction'].numpy();scores=rng.random(len(actions))
        for t,score in enumerate(scores):
            if not language[t].strip():continue
            seen+=1
            if len(heap)==args.samples and score>=-heap[0][0]:continue
            indices=np.minimum(np.arange(t,t+4),len(actions)-1)
            item=dict(image=bytes(s['observation']['image_0'][t]),state=state[t].copy(),
                      action=actions[indices].copy(),mask=np.arange(t,t+4)<len(actions),
                      language=language[t].decode(),episode_id=ep['tfds_id'].decode(),timestep=t)
            entry=(-float(score),seen,item)
            if len(heap)<args.samples:heapq.heappush(heap,entry)
            else:heapq.heapreplace(heap,entry)
        if episodes%1000==0:print(dict(episodes=episodes,eligible_frames=seen,reservoir=len(heap)),flush=True)
    if len(heap)!=args.samples:raise ValueError('Not enough eligible Bridge frames')
    # Sort selected random priorities, then deterministically permute presentation order.
    rows=[x[2] for x in sorted(heap,key=lambda x:(x[0],x[1]))]
    order=rng.permutation(len(rows));shards=[];indices=[]
    for start in range(0,len(rows),512):
        chunk=[rows[i] for i in order[start:start+512]]
        filename=f'shard_{start//512:04d}.npz';path=args.output/filename
        np.savez(path,image_blob=np.frombuffer(b''.join(r['image'] for r in chunk),np.uint8),
            image_offsets=np.cumsum([0]+[len(r['image']) for r in chunk],dtype=np.int64),
            state=np.stack([r['state'] for r in chunk]),action=np.stack([r['action'] for r in chunk]),
            mask=np.stack([r['mask'] for r in chunk]),language=np.array([r['language'] for r in chunk]))
        shards.append(dict(file=filename,samples=len(chunk),sha256=digest(path)))
        indices.extend(dict(episode_id=r['episode_id'],timestep=r['timestep']) for r in chunk)
    atomic_json(args.output/'indices.json',indices)
    stats=PROJECT/'submission/b_class/configs/bridge_statistics.json'
    (args.output/'bridge_statistics.json').write_bytes(stats.read_bytes())
    atomic_json(args.output/'MANIFEST.json',dict(code_commit=revision(),samples=len(rows),
        seed=args.seed,train_episodes_scanned=episodes,eligible_frames=seen,shards=shards,
        index_sha256=digest(args.output/'indices.json'),statistics_sha256=digest(stats),
        transform='INT-ACT bridge_dataset_transform; individual blank instructions excluded',
        image_augmentation=False,label_horizon=4,
        selection='uniform reservoir without replacement over valid training frame starts'))
    print('Shared archive completed',args.output,flush=True)


if __name__=='__main__':main()
