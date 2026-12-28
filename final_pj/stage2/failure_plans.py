"""Pre-register the matched training units and the exact slot allocations."""
from collections import Counter, defaultdict
import argparse
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment

from failure_study import DATA, RAW, ROOT, STATE, TASKS, freeze, states, read, digest

SHARED = ROOT/'data/bridge_shared_stage2'
LABELS = ('success','never','stable_fail')
QUOTAS = [6402,6426,6353,6369]
# (number of intervention slots, fraction assigned to failures AFTER stable grasp)
MIX = {'E1R':(0,0), 'E2':(3180,0), 'E3':(3180,1), 'M50':(3180,.5),
       'D10':(1272,.5), 'D50':(6360,.5), 'E4':(3180,1)}
SLOTS = {0:(0,0), 1272:(636,636), 3180:(1588,1592), 6360:(3176,3184)}


def match(records):
    # Use the least frequent class as anchors. One-to-one nearest coordinate
    # assignments minimize summed distances to those anchors within each layout.
    cells=defaultdict(lambda:defaultdict(list))
    for r in records:
        cells[(r['task'],tuple(r['native_group']))][r['teacher_stage']].append(r)
    triples=[]
    for (task,group),classes in sorted(cells.items()):
        ref=min(LABELS,key=lambda k:len(classes[k]))
        if not classes[ref]:
            continue
        coords={k:np.asarray([r['init_xys'][0] for r in classes[k]]) for k in LABELS}
        assignment={}
        for k in LABELS:
            ds=np.linalg.norm(coords[ref][:,None,:]-coords[k][None,:,:],axis=2)
            i,j=linear_sum_assignment(ds)
            assert np.array_equal(i,np.arange(len(classes[ref])))
            assignment[k]=[classes[k][x] for x in j]
        for i in range(len(classes[ref])):
            rows=[assignment[k][i] for k in LABELS]
            assert all(r['partition']=='train' and r['task']==task and r['max_steps']==rows[0]['max_steps']
                       and r['init_rot_quats']==rows[0]['init_rot_quats'] for r in rows)
            dist=max(np.linalg.norm(np.array(a['init_xys'][0])-b['init_xys'][0]) for a,b in combinations(rows,2))
            triples.append(dict(task=task,native_group=list(group),max_xy_mm=float(1000*dist),
                                **{k:r['state_id'] for k,r in zip(LABELS,rows)}))
    ids=[r[k] for r in triples for k in LABELS]
    assert len(ids)==len(set(ids))
    assert [sum(t['task']==task for t in triples) for task in TASKS]==[10,2,47,19]
    return triples


def cycle(pool,n,rng):
    assert len(pool)>0
    return np.concatenate([rng.permutation(pool) for _ in range((n+len(pool)-1)//len(pool))])[:n]


def units(records,triples,seed):
    # Every row stores [archive id, original t, triple id, within-task swap order].
    # Negative archive id means the Bridge row given by column 2.
    rng=np.random.default_rng(seed)
    ix={r['state_id']:i for i,r in enumerate(records)}
    base=[(-1,i,-1,-1) for i in range(102450)]
    for ti,task in enumerate(TASKS):
        pairs=[i for i,t in enumerate(triples) if t['task']==task] if ti>=2 else []
        reserved={triples[i]['success'] for i in pairs}
        other=[(i,t,-1,-1) for i,r in enumerate(records)
               if r['teacher_stage']=='success' and r['task']==task and r['state_id'] not in reserved
               for t in range(r['max_steps'])]
        n=SLOTS[3180][ti-2] if pairs else 0
        base.extend(other[j] for j in cycle(np.arange(len(other)),QUOTAS[ti]-n,rng))
        if n:
            # Select a nested extension for D50 from OTHER successes in the
            # same layouts. Keep all primary control identities out of it.
            eligible=defaultdict(list)
            for j in pairs:
                eligible[tuple(triples[j]['native_group'])].append(j)
            pool=defaultdict(list)
            for pos in range(len(base)-QUOTAS[ti]+n,len(base)):
                i,t,_,_=base[pos]
                layout=tuple(records[i]['native_group'])
                if t<=56 and layout in eligible:
                    pool[layout].append(pos)
            # More than one draw per success may be needed, especially for
            # carrot. Do not change the order of any primary comparison.
            extras=[(i,t) for i,t,_,_ in other if t<=56 and tuple(records[i]['native_group']) in eligible]
            assert extras
            possible=[q for qs in pool.values() for q in qs]
            if len(possible)<n:
                start=len(base)-QUOTAS[ti]+n
                fill=sorted(set(range(start,len(base)))-set(possible))
                for pos,k in zip(rng.permutation(fill),cycle(np.arange(len(extras)),n-len(possible),rng)):
                    i,t=extras[k]
                    base[pos]=(i,t,-1,-1)
                    possible.append(pos)
            for k,pos in enumerate(rng.permutation(possible)[:n]):
                i,t,_,_=base[pos]
                j=int(rng.choice(eligible[tuple(records[i]['native_group'])]))
                base[pos]=(i,t,j,n+k)
            deck=cycle(pairs,n,rng)
            starts={j:iter(cycle(np.arange(57),int(np.sum(deck==j)),rng)) for j in pairs}
            for order,j in enumerate(deck):
                base.append((ix[triples[j]['success']],next(starts[j]),j,order))
    assert len(base)==128000
    table=np.asarray(base,dtype=np.int32)
    # Shuffle all sources before mapping global slots to the four training ranks.
    return table[rng.permutation(len(table))]


def make_plan(base,records,triples,group,seed,cuts):
    arr=base.copy()
    ix={r['state_id']:i for i,r in enumerate(records)}
    amount,late=MIX[group]
    for ti in (2,3):
        ids=np.array([i for i,r in enumerate(triples) if r['task']==TASKS[ti]])
        slots=np.flatnonzero(np.isin(base[:,2],ids) & (base[:,3]<SLOTS[amount][ti-2]))
        # Nested, balanced early/late assignment. A slot shared across doses
        # keeps the same stage, trajectory and timestep.
        order=base[slots,3]
        use_late=(order%2==0) if late==.5 else np.full(len(order),bool(late))
        if late==.5 and amount>=3180:
            # A repeated primary start always maps to the same stage.
            # Keep the D10 subset fixed while balancing the remaining slots.
            loc=defaultdict(list)
            for k in np.argsort(order):
                if order[k]<SLOTS[3180][ti-2]:
                    loc[tuple(base[slots[k],[2,1]])].append(k)
            for ks in loc.values():
                use_late[ks]=use_late[ks[0]]
            delta=int(use_late.sum())-len(order)//2
            pool=[ks[0] for ks in loc.values() if len(ks)==1 and order[ks[0]]>=636
                  and use_late[ks[0]]==(delta>0)]
            assert len(pool)>=abs(delta)
            use_late[pool[:abs(delta)]]=delta<0
        if late==.5:
            assert use_late.sum()*2==len(slots)
        for idx,flag in zip(slots,use_late):
            arr[idx,0]=ix[triples[base[idx,2]]['stable_fail' if flag else 'never']]
        if group=='E4':
            for i in ids:
                selected=slots[base[slots,2]==i]
                sid=triples[i]['stable_fail']
                k=cuts[sid]['first_stable']
                assert 5<=k<=60 and cuts[sid]['passed']
                rng=np.random.default_rng([seed,int(i),4])
                arr[selected,1]=cycle(np.arange(k-3),len(selected),rng)
                assert np.all(arr[selected,1]+4<=k)
    return arr


def publish(path,table):
    if path.is_file():
        assert np.array_equal(np.load(path),table)
    else:
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f,table)
        tmp.replace(path)
    return digest(path)


def verify(arr,baseline,records,group):
    sim=arr[:,0]>=0
    assert np.array_equal(np.flatnonzero(sim),np.flatnonzero(baseline[:,0]>=0))
    assert np.array_equal(arr[~sim],baseline[~sim])
    assert np.array_equal(np.sort(arr[~sim,1]),np.arange(102450))
    changed=np.any(arr!=baseline,axis=1)
    assert changed.sum()==MIX[group][0] and (arr[changed,2]>=0).all()
    if group!='E4':
        assert np.array_equal(arr[:,1:],baseline[:,1:])
    tasks=Counter()
    sources=Counter(bridge_dataset=102450)
    distinct=set()
    valid=0
    bystage=Counter()
    for i,t,j,_ in arr[sim]:
        r=records[i]
        assert r['partition']=='train' and 0<=t<r['max_steps']
        assert j<0 or t+4<=r['max_steps']
        tasks[r['task']]+=1
        distinct.add((int(i),int(t)))
        bystage[r['teacher_stage']]+=1
        sources[r['task']+'.'+r['teacher_stage']]+=1
        valid+=min(4,r['max_steps']-int(t))
    assert [tasks[t] for t in TASKS]==QUOTAS
    assert bystage['stable_fail']==int(MIX[group][0]*MIX[group][1])
    assert bystage['never']+bystage['stable_fail']==MIX[group][0]
    return dict(sources=dict(sources),stages=dict(bystage),valid_sim_actions=valid,
                unique_sim_starts=len(distinct),unique_sim_episodes=len(set(arr[sim,0].tolist())),
                replaced=int(changed.sum()))


def prepare(seed,with_prefix=False):
    DATA.mkdir(exist_ok=True,parents=True)
    records=states('train')
    triples=match(records)
    for r in records:
        src=RAW/r['task']/(r['state_id']+'.json')
        meta=read(src)
        assert digest(RAW/meta['arrays'])==meta['npz_sha256']
        r.update(npz_sha256=meta['npz_sha256'],arrays=meta['arrays'],instruction=meta['language_instruction'])
    freeze(DATA/'train.json',records)
    # Distance is a descriptive field only. The last floating-point bit can
    # differ between BLAS libraries. All IDs and layout keys must match exactly.
    if (DATA/'triples.json').exists():
        for current,pinned in zip(triples,read(DATA/'triples.json'),strict=True):
            assert abs(current['max_xy_mm']-pinned['max_xy_mm'])<1e-10
            current['max_xy_mm']=pinned['max_xy_mm']
    freeze(DATA/'triples.json',triples)
    root=DATA/f'seed_{seed}'
    root.mkdir(exist_ok=True)
    base=units(records,triples,seed)
    main=(base[:,2]>=0) & (base[:,3]<np.where(
        np.isin(base[:,2],[j for j,x in enumerate(triples) if x['task']==TASKS[2]]),1588,1592))
    assert main.sum()==3180 and not set(base[main,0]) & set(base[~main,0])
    cuts=read(DATA/'cuts.json') if with_prefix else {}
    inherited=dict(train=digest(DATA/'train.json'),triples=digest(DATA/'triples.json'),
                   bridge=digest(SHARED/'MANIFEST.json'),states=digest(STATE),seed=seed)
    valid=None
    for group in MIX:
        if group=='E4' and not cuts:
            continue
        arr=make_plan(base,records,triples,group,seed,cuts)
        audit=verify(arr,base,records,group)
        if group=='E1R':
            control=audit
        if group in ('E2','E3','M50'):
            assert audit['unique_sim_starts']==control['unique_sim_starts']
            assert np.array_equal(np.flatnonzero(arr[:,0]!=base[:,0]),np.flatnonzero(main))
        if group in ('E2','E3'):
            assert audit['unique_sim_episodes']==control['unique_sim_episodes']
        if group=='E4':
            assert np.array_equal(arr[:,0],np.load(root/'E3.npy')[:,0])
            audit['cuts']=digest(DATA/'cuts.json')
        valid=valid or audit['valid_sim_actions']
        assert audit['valid_sim_actions']==valid
        path=root/(group+'.npy')
        freeze(path.with_suffix('.json'),dict(**inherited,**audit,sha256=publish(path,arr)))
        print(group,audit['stages'],audit['unique_sim_starts'],valid,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--prefix',action='store_true')
    args=p.parse_args()
    prepare(args.seed,args.prefix)
