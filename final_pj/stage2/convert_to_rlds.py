"""Validate success-only raw trajectories and publish immutable TFDS datasets."""
import argparse
import collections
import copy
import json
import os
from pathlib import Path
import numpy as np
from common import PROJECT,ROOT,TASKS,atomic_json,digest,revision
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')


def main():
    from data_extension import BUILDERS,NAMES
    import cv2
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--legacy',action='store_true')
    args=p.parse_args();args.input=args.input.resolve();args.output=args.output.resolve()
    if (args.output/'DATASET_REPORT.json').exists():raise FileExistsError('Dataset already frozen')
    if args.legacy:
        raw=[json.loads(s) for s in (args.input/'selected_success.jsonl').read_text().splitlines()]
    else:raw=[json.loads(f.read_text()) for f in sorted(args.input.glob('widowx*/*.json'))]
    selected=[];rejected=[];seen=set();counts=collections.defaultdict(lambda:collections.Counter())
    for r in raw:
        split=r.get('split',r.get('partition'))
        if not r['success'] or r['exception'] or split not in ('train','val'):
            rejected.append({'id':r.get('state_id',r['episode_id']),'reason':'failure/error/nontraining partition'});continue
        path=args.input/r.get('relative_npz',r['arrays'])
        if args.legacy and not path.exists():path=args.input/r['task']/r['arrays']
        fingerprint=digest(path)
        if fingerprint in seen:raise ValueError('Duplicate trajectory content')
        seen.add(fingerprint)
        if r.get('npz_sha256',fingerprint)!=fingerprint:raise ValueError('Raw data changed')
        with np.load(path) as a:
            actions=a['action_bridge'];states=a['state_bridge'];n=len(actions)
            if args.legacy:n-=1
            if n<1 or len(states)!=n+1:raise ValueError('Terminal observation mismatch')
            assert actions.shape[1:]==(7,) and states.shape[1:]==(7,)
            assert np.isfinite(actions).all() and np.isfinite(states).all()
            assert np.isin(actions[:,6],[0.,1.]).all()
            assert r['language_instruction'].strip()
            offsets=a['image_jpeg_offsets'];blob=a['image_jpeg_blob']
            assert len(offsets)==len(states)+1 and offsets[0]==0 and offsets[-1]==len(blob)
            for lo,hi in zip(offsets[:-1],offsets[1:]):
                im=cv2.imdecode(blob[lo:hi],cv2.IMREAD_COLOR)
                assert im is not None and im.shape==(224,224,3)
        uid=r.get('state_id',f"{r['task']}_{r['episode_id']}")
        selected.append({**r,'split':split,'workspace_npz':path.relative_to(ROOT).as_posix(),'unique_id':uid,
                         'npz_sha256':fingerprint,'valid_actions':n,'legacy_action_dropped':bool(args.legacy)})
        counts[r['task']][split+'_episodes']+=1;counts[r['task']][split+'_actions']+=n
    statsdir=args.output/'statistics';statsdir.mkdir(parents=True,exist_ok=True)
    base=json.loads((PROJECT/'submission/b_class/configs/bridge_statistics.json').read_text())
    for i,task in enumerate(TASKS):
        records=[r for r in selected if r['task']==task]
        if not records:raise ValueError(f'No records for {task}')
        for split in ['train','val']:
            if not any(r['split']==split for r in records):raise ValueError(f'Empty {task}/{split}')
        builder=BUILDERS[i](data_dir=str(args.output),records=records)
        builder.download_and_prepare()
        stats=copy.deepcopy(base)
        stats['num_transitions']=sum(r['valid_actions'] for r in records)
        stats['num_trajectories']=len(records)
        atomic_json(statsdir/(NAMES[i]+'.json'),stats)
    bridge=args.output/'bridge_dataset'
    if not bridge.exists():bridge.symlink_to(ROOT/'data/bridge_224/bridge_dataset',target_is_directory=True)
    atomic_json(statsdir/'bridge_dataset.json',base)
    atomic_json(args.output/'selected_records.json',selected)
    report=dict(code_commit=revision(),raw_source=args.input.relative_to(ROOT).as_posix(),schema_version=2,
                legacy_conversion=args.legacy,retained=len(selected),rejected=rejected,
                counts={k:dict(v) for k,v in counts.items()},
                records_sha256=digest(args.output/'selected_records.json'),
                normalization='Fixed author Bridge bounds; simulation actions are commands, no state-difference relabel')
    atomic_json(args.output/'DATASET_REPORT.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
