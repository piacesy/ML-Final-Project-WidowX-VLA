"""Paired statistics from native outcomes. Supports live, incomplete snapshots."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from failure_study import RUN, TASKS, LEVELS, atomic_json, read


def csvfile(path,rows):
    if not rows:
        return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def episodes(root,group,rows,partial):
    result={}
    for r in rows:
        p=root/group/r['task']/(r['state_id']+'.json')
        if partial and not p.is_file():
            continue
        log=read(p)
        assert all(log[k]==v for k,v in r.items())
        seq=log['outcomes']
        assert len(seq)==log['control_steps']
        if not log['exception']:
            assert len(seq)==r['max_steps'] and seq[-1]['success']==bool(log['success'])
        first=next((x['step'] for x in seq if x['stable']),None)
        after=seq[first-1:] if first else []
        stable=bool(first)
        assert stable==log['stable_grasp']
        result[r['state_id']]=dict(model=group,task=r['task'],state_id=r['state_id'],
             teacher_stage=r.get('teacher_stage',''),layout=str(r['native_group']),
             env_seed=r['env_seed'],model_seed=r['model_seed'],success=log['success'],
             control_steps=log['control_steps'],exception=log['exception'],
             grasp=int(any(x['grasp'] for x in seq)),stable=int(stable),
             stable_success=int(stable and log['success']),ever=int(any(x['success'] for x in seq)),
             lost=int(not log['success'] and any(x['success'] for x in seq)),
             first_stable=first,first_open_command=next((x['step'] for x in after if x['action'][6]>0),None),
             closest_xy_m=min((x['xy_distance_m'] for x in after),default=None),
             held_final=int(bool(seq and seq[-1]['grasp'])),
             initial_crop=log['initial_crop_sha256'],reset=log['reset_info'],
             checkpoint=log['checkpoint_sha256'],video=str(Path(group)/log['video']))
    return result


def score(rows):
    out={key:sum(r[key] for r in rows) for key in ('grasp','stable','success','stable_success','ever','lost')}
    out.update(n=len(rows),errors=sum(bool(r['exception']) for r in rows))
    for key,den,label in [('success','n','rate'),('stable_success','stable','completion_given_stable'),
                          ('lost','ever','lost_given_ever')]:
        out[label]=out[key]/out[den] if out[den] else None
    return out


def pair(left,right,tasks):
    items=[(a,right[i]) for i,a in left.items() if i in right and a['task'] in tasks]
    if not items:
        return {}
    wins=Counter((a['success'],b['success']) for a,b in items)
    result=dict(n=len(items),both=wins[1,1],left_only=wins[1,0],right_only=wins[0,1],
                neither=wins[0,0],delta_pp=100*(wins[0,1]-wins[1,0])/len(items))
    if len(items)==30*len(tasks) and tasks==TASKS[2:]:
        rng=np.random.default_rng(20261227)
        boot=[]
        for task in tasks:
            clusters=defaultdict(list)
            for a,b in items:
                if a['task']==task:
                    clusters[a['layout']].append(b['success']-a['success'])
            totals=np.array([[sum(v),len(v)] for v in clusters.values()])
            z=totals[rng.integers(len(totals),size=(10000,len(totals)))].sum(axis=1)
            boot.append(z[:,0]/z[:,1])
        result['cluster_ci_pp']=np.percentile(np.mean(boot,axis=0)*100,[2.5,97.5]).tolist()
    return result


def report(split,groups,partial=False):
    root=RUN/split
    states=read(root/'states.json')['states']
    data={name:episodes(root,name,states,partial) for name in groups}
    first=next(iter(data.values()))
    for other in data.values():
        for i in set(first)&set(other):
            assert all(first[i][k]==other[i][k] for k in ['initial_crop','reset','model_seed','env_seed']),i
    folder=root/('live' if partial else 'report')
    folder.mkdir(exist_ok=True)
    csvfile(folder/'episodes.csv',[{k:v for k,v in r.items() if k!='reset'}
            for rows in data.values() for r in rows.values()])
    breakdown=[]
    for name,records in data.items():
        for task in TASKS:
            selected=[x for x in records.values() if x['task']==task]
            for stage in ['all']+(list(LEVELS) if split=='val' else []):
                subset=selected if stage=='all' else [x for x in selected if x['teacher_stage']==stage]
                breakdown.append(dict(model=name,task=task,stage=stage,**score(subset)))
    csvfile(folder/'breakdown.csv',breakdown)
    results=dict(split=split,partial=partial,scores={g:score(list(d.values())) for g,d in data.items()})
    if split=='val' and not partial:
        assert len(states)==374
        curves=[]
        for q in [0,.25,.5,.75,1]:
            for name in groups:
                row=dict(model=name,stable_fail_weight=q)
                for task in TASKS[2:]:
                    rates={x['stage']:x['rate'] for x in breakdown if x['model']==name and x['task']==task}
                    row[task]=(1-q)*rates['never']+q*rates['stable_fail']
                row['equal_task_mean']=sum(row[t] for t in TASKS[2:])/2
                curves.append(row)
        csvfile(folder/'reweighting.csv',curves)
    if split=='formal':
        paired={}
        for a,b in [('E2','E3'),('E1R','E2'),('E1R','E3'),('E1R','M50'),('E3','E4'),
                    ('E1R','E4'),('E1R','D10'),('E1R','D50')]:
            if a in data and b in data:
                paired[a+'->'+b]={key:pair(data[a],data[b],tasks) for key,tasks in
                  [('primary',TASKS[2:]),('all',TASKS)]+[(t,[t]) for t in TASKS]}
        results['paired']=paired
    atomic_json(folder/'summary.json',results)
    print({g:(x['n'],x['success'],x['errors']) for g,x in results['scores'].items()},flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['val','formal'])
    parser.add_argument('groups',nargs='+')
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    report(args.split,args.groups,args.partial)
