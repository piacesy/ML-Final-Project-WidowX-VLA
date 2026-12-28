"""CPU preflight: validate the actual INT-ACT configs, loader, slot identity and tail masks."""
import os
import argparse
from collections import Counter
import draccus
import numpy as np
import torch
from torch.utils.data import DataLoader

from failure_study import DATA, RUN, HERE, MODELS, read, digest, atomic_json
from failure_frames import StudyFrames, image_transform, BRIDGE
from src.agent.configuration_pipeline import TrainPipelineConfig
import data_extension


def config(group,seed=42):
    text=(HERE/'configs/P3.yaml').read_text().replace('stage2_P3','supplement_'+group)
    text=text.replace('dataset_mix: stage2_bridge_sim','dataset_mix: failure_study')
    text=text.replace('seed: 42\n',f'seed: {seed}\n')
    root=DATA/f'seed_{seed}'
    path=root/(group+'.yaml')
    if path.exists():
        assert path.read_text()==text
    else:
        path.write_text(text)
    c=draccus.parse(TrainPipelineConfig,config_path=str(path),args=[])
    assert (c.n_updates,c.global_batch_size,c.per_device_batch_size)==(500,256,16)
    assert c.load_from_checkpoint==read(MODELS)['settings']['P1']['path'] and not c.resume_run
    assert c.data.train.correct_action_mask and c.data.train.dataset_mix=='failure_study'
    assert c.data.val.dataset_mix=='bridge' and c.data.val.split=='val'
    return digest(path)


def main(seed,groups):
    seed_path=DATA/f'seed_{seed}'
    bridge=read(BRIDGE/'MANIFEST.json')
    data_extension.register()
    assert digest(BRIDGE/'indices.json')==bridge['index_sha256']
    mask_count=0
    for shard in bridge['shards']:
        path=BRIDGE/shard['file']
        assert digest(path)==shard['sha256']
        with np.load(path) as z:
            m=z['mask']
            assert m[:,0].all() and np.isfinite(z['action']).all() and np.isfinite(z['state']).all()
            remaining=max(0,102450-512*int(path.stem.split('_')[-1]))
            mask_count+=int(m[:remaining].sum())
    pixels=image_transform(seed)
    pinned=read(seed_path/'E1R.json')
    base=np.load(seed_path/'E1R.npy')
    first=next(i for i,r in enumerate(base) if r[0]==-1)
    indices=[first]+[int(np.flatnonzero((base[:,0]>=0)&(base[:,2]==-1))[0])]
    references={}
    summary={}
    os.environ['WORLD_SIZE']='4'
    for group in groups:
        cfg=config(group,seed)
        os.environ['RANK']='0'
        ds=StudyFrames(group,seed,pixels=pixels)
        assert ds.spec['valid_sim_actions']==pinned['valid_sim_actions']
        for i in indices:
            f=ds.frame(i)
            values=[f['observation']['image_primary'],f['observation']['proprio'],f['action'],f['action_pad_mask']]
            if i in references:
                assert all(np.array_equal(a,b) for a,b in zip(values,references[i]))
            references[i]=values
        counts=Counter()
        for i in set(ds.rows[:,0].tolist())-{-1}:
            z=ds.episode(i)
            assert len(z['action_bridge'])==len(z['state_bridge'])-1==ds.records[i]['max_steps']
            assert np.isfinite(z['action_bridge']).all() and np.isfinite(z['state_bridge']).all()
        for rank in range(4):
            offset=(0,25600,51200,102336)[rank]
            ds.rank=rank
            ds.start=offset
            sample=next(iter(DataLoader(ds,batch_size=16)))
            assert sample['observation']['image_primary'].shape==(16,1,224,224,3)
            assert sample['observation']['proprio'].shape==(16,1,7)
            assert sample['action'].shape==sample['action_pad_mask'].shape==(16,1,4,7)
            assert torch.equal(sample['shared_index'],torch.arange(offset+rank,offset+64,4))
            counts.update(x.decode() for x in sample['dataset_name'])
        for task in ('widowx_carrot_on_plate','widowx_stack_cube'):
            point=next(k for k,(i,t,p,o) in enumerate(ds.rows) if p>=0 and o<100 and ds.records[i]['task']==task)
            f=ds.frame(point)
            assert f['action_pad_mask'].all() and np.isfinite(f['action']).all()
            assert np.all((f['action'][...,6]>=0)&(f['action'][...,6]<=1))
        df=ds.spec
        summary[group]=dict(config=cfg,plan=df['sha256'],sim_actions=df['valid_sim_actions'],
                            total_actions=df['valid_sim_actions']+mask_count,checked_slots=sum(counts.values()))
        print(group,summary[group],flush=True)
        ds.real.cache_clear()
        ds.episode.cache_clear()
    atomic_json(RUN/f'preflight_{seed}.json',dict(groups=summary,passed=True,seed=seed))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('groups',nargs='+')
    a=p.parse_args()
    main(a.seed,a.groups)
