"""Recompute the report from the included records, offline, Python 3.10+ stdlib."""
from collections import Counter, defaultdict
from itertools import product, combinations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent
E = ROOT/'evidence'
A = E/'main'
B = E/'supplement'
TASK = ['widowx_spoon_on_towel','widowx_put_eggplant_in_basket','widowx_carrot_on_plate','widowx_stack_cube']
MODELS = ['P0','O0','P1','F1','P2','F2','P3','F3','P4','F4']
FOCUS = ('E1R','E2','E3')
SEEDS = (42,43,44)


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def rows(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def pct(a,q):
    z=sorted(a)
    x=(len(z)-1)*q
    return z[int(x)]*(1-x%1)+z[math.ceil(x)]*(x%1)


def wins(X):
    return sum(int(r['success']) for r in X)


def pair(x,y):
    assert x.keys()==y.keys()
    c=Counter((int(v['success']),int(y[i]['success'])) for i,v in x.items())
    n=c[1,0]+c[0,1]
    p=min(1,2*sum(math.comb(n,k) for k in range(min(c[1,0],c[0,1])+1))/2**n)
    return dict(both=c[1,1],lost=c[1,0],gained=c[0,1],neither=c[0,0],
                pp=100*(c[0,1]-c[1,0])/len(x),mcnemar_exact=p)


def check_main(out):
    xs=rows(A/'episodes.csv')
    manifest=load(A/'stage2_states.json')
    project = ROOT.parent/'final_pj'
    if project.exists():
        current = load(project/'stage2/manifests/states_v2.json')
        assert manifest['states'] == current['partitions']['formal']
        assert all(current[k] == manifest[k] for k in ('seed','groups','sampling','controller'))
        earlier = load(project/'submission/b_class/configs/formal_states.json')
        assert all(earlier[k] == v for k,v in load(A/'two_task_states.json').items())
        for split, subset in [('train',load(B/'train.json')), ('val',load(B/'validation_states.json')['states'])]:
            by_id = {row['state_id']:row for row in current['partitions'][split]}
            for row in subset:
                assert all(row[k]==v for k,v in by_id[row['state_id']].items())
    states={x['state_id']:x for x in manifest['states']}
    course={x['state_id']:x for x in load(A/'two_task_states.json')['episodes']}
    assert len(states)==120 and len(course)==20 and len(xs)==1280
    for partition in manifest['groups'].values():
        flat=[tuple(a) for g in partition.values() for a in g]
        assert len(set(flat))==len(flat)==24
    assert states=={x['state_id']:x for x in load(B/'formal_states.json')['states']}
    refs,by={},defaultdict(dict)
    p=load(A/'protocol.json')
    for x in xs:
        m,sid,s=x['model'],x['state_id'],x['suite']
        u=(states if s=='stage2' else course)[sid]
        assert u['task']==x['task'] and u['env_seed']==int(x['env_seed'])
        assert int(x['model_seed'])==(u['model_seed'] if s=='stage2' else 42)
        assert not x['exception'] and x['success'] in ('0','1')
        assert int(x['control_steps'])==int(x['policy_calls'])==(120 if x['task']==TASK[1] else 60)
        assert x['checkpoint_sha256']==p['per_model'][m]['checkpoint_sha256']
        assert x['manifest_sha256']==p['manifests'][s]
        consistent=tuple(x[k] for k in ('env_seed','model_seed','initial_crop_sha256','reset_sha256','task'))
        assert refs.setdefault(sid,consistent)==consistent
        assert sid not in by[s,m]
        by[s,m][sid]=x
    assert len(refs)==140 and len(by)==14
    assert p['per_model']['P3']['checkpoint_sha256']==load(A/'P3.json')['files']['model.safetensors']['sha256']
    for suite,ms,expected in [('stage2',MODELS,states),('course',MODELS[:4],course)]:
        out[suite]={}
        for m in ms:
            x=by[suite,m]
            assert x.keys()==expected.keys()
            lists=[[v for v in x.values() if v['task']==t] for t in TASK[:4 if suite=='stage2' else 2]]
            assert all(len(t)==(30 if suite=='stage2' else 10) for t in lists)
            out[suite][m]=dict(wins=[wins(t) for t in lists],n=len(x),total=wins(x.values()),
               stable=[sum(v['stable_grasp']=='True' for v in t) for t in lists],
               stable_win=[sum(v['stable_grasp']=='True' and v['success']=='1' for v in t) for t in lists])
    for x in rows(A/'task_results.csv'):
        assert out[x['suite']][x['model']]['wins'][TASK.index(x['task'])]==int(x['successes'])
    for x in rows(A/'scores.csv'):
        v=out[x['suite']][x['model']]
        assert abs(v['total']/v['n']-float(x['mean_success_rate']))<1e-9
    out['contrasts']={}
    for rec in rows(A/'paired_counts.csv'):
        a,b=rec['left'],rec['right']
        x,y=by['stage2',a],by['stage2',b]
        z=pair(x,y)
        assert [z[k] for k in ('both','lost','gained','neither')]==[int(rec[k]) for k in ('both','left_only','right_only','neither')]
        z['by_task']=[]
        tgroups=[]
        for task in TASK:
            ids=[k for k in x if x[k]['task']==task]
            cell=pair({k:x[k] for k in ids},{k:y[k] for k in ids})
            cell['stable_strata']={}
            for first,second in product((True,False),repeat=2):
                selected=[i for i in ids if x[i]['stable_grasp']==str(first)
                          and y[i]['stable_grasp']==str(second)]
                cell['stable_strata'][str(int(first))+str(int(second))]=dict(
                    n=len(selected),a=wins(x[i] for i in selected),b=wins(y[i] for i in selected))
            z['by_task'].append(cell)
            groups=defaultdict(list)
            for k in ids:
                groups[tuple(states[k]['native_group'])].append(int(y[k]['success'])-int(x[k]['success']))
            assert len(groups)==4
            tgroups.append(groups)
        # Drop each task-specific (layout, orientation) group once, keeping tasks equally weighted.
        deltas=[100*mean(mean(v for g,vs in groups.items() if i!=idx or g!=omit for v in vs)
                          for i,groups in enumerate(tgroups)) for idx,group in enumerate(tgroups) for omit in group]
        z['leave_one_group_out_pp']=[min(deltas),max(deltas)]
        out['contrasts'][a+'-'+b]=z
    tr=rows(A/'training.csv')
    assert len(tr)==6026
    timing=rows(A/'rpc_times.csv')
    out['training']={}
    for m in MODELS[2:]:
        sub=[r for r in tr if r['model']==m]
        n=1513 if m in ('P1','F1') else 500
        assert [int(r['update']) for r in sub]==list(range(1,n+1))
        v=dict(n=n,first=float(sub[0]['loss']),last=float(sub[-1]['loss']),
               last_50=mean(float(x['loss']) for x in sub[-50:]))
        if m.startswith('F'):
            v['supervised']=int(sub[-1]['supervised_so_far'])
        if m in ('P4','F4'):
            seconds=[float(r['seconds']) for r in sub]
            rpc=[1000*float(r['seconds']) for r in timing if r['model']==m]
            assert len(rpc)==9000
            v.update(median_s=median(seconds),gpu_h=sum(seconds)/900,rpc_ms=[pct(rpc,.50),pct(rpc,.95)])
        out['training'][m]=v
    assert out['training']['F4']['supervised']==124335
    chunks=rows(A/'P4_F4_labels.csv')
    assert all(sum(int(r['valid_'+str(i)]) for i in range(1,5))==int(r['samples']) for r in chunks)
    n=sum(int(r['samples']) for r in chunks)
    assert n==load(A/'P4_F4_archive.json')['samples']==128000
    actions=sum(sum(i*int(r['valid_'+str(i)]) for i in range(1,5)) for r in chunks)
    assert actions==490001 and n-sum(int(r['first']) for r in chunks)==out['training']['F4']['supervised']
    out['training']['P4']['supervised']=actions
    for model,stats in load(A/'F1_F2_F3_check.json')['groups'].items():
        assert out['training'][model]['supervised']==stats['supervised']
    for case in load(A/'video_cases.json'):
        r=by['stage2',case['model']][case['state_id']]
        assert int(r['success'])==case['success'] and r['task']==case['task']
        assert hashlib.sha256((ROOT/case['video']).read_bytes()).hexdigest()==case['sha256']
    assert len(load(A/'video_cases.json'))==6
    return refs


def teacher(out):
    train=load(B/'train.json')
    val=load(B/'validation_states.json')['states']
    assert len(train)==958 and len(val)==374
    index={v['state_id']:v for v in train+val}
    assert len(index)==1332
    triples=[r for r in load(B/'triples.json') if r['task'] in TASK[2:]]
    assert len(triples)==66
    for g in triples:
        members=[]
        for k in ('success','never','stable_fail'):
            v=index[g[k]]
            assert v['task']==g['task'] and v['partition']=='train' and v['teacher_stage']==k
            assert v['native_group']==g['native_group']
            members.append(v)
        assert all(a['init_rot_quats']==b['init_rot_quats'] for a,b in combinations(members,2))
        dist=max(math.dist(a['init_xys'][0],b['init_xys'][0])*1000 for a,b in combinations(members,2))
        assert abs(dist-g['max_xy_mm'])<1e-6
    out['teacher']=dict(train=dict(Counter(x['teacher_stage'] for x in train)),
        validation=dict(Counter(x['teacher_stage'] for x in val)),
        by_task=[dict(Counter(x['teacher_stage'] for x in train+val if x['task']==t)) for t in TASK],
        target_triples=dict(Counter(r['task'] for r in triples)),
        median_max_dist_mm=median(g['max_xy_mm'] for g in triples),max_dist_mm=max(g['max_xy_mm'] for g in triples))
    counts=load(A/'collection_counts.json')['counts']
    for t,v in zip(TASK,out['teacher']['by_task']):
        assert v['success']==counts[t]['successes']==100 and sum(v.values())==counts[t]['attempts']
    return {v['state_id']:v for v in val}

def check_supplement(out,refs,validation):
    ys=rows(B/'paired_episodes.csv')
    states={v['state_id']:v for v in load(B/'formal_states.json')['states']}
    y=defaultdict(dict)
    for r in ys:
        k,s,g=r['state_id'],int(r['train_seed']),r['group']
        assert k not in y[s,g] and not r['error']
        assert (r['env_seed'],r['model_seed'])==refs[k][:2]
        assert r['task']==states[k]['task'] and json.loads(r['layout'])==states[k]['native_group']
        assert int(r['control_steps'])==states[k]['max_steps']
        y[s,g][k]=r
    for d in y.values():
        assert d.keys()==states.keys()
    assert len(ys)==1560 and len(y)==13
    assert all(len({d[k]['initial_crop'] for d in y.values()})==1 for k in states)
    out['supplement']={}
    target=lambda xs: {k:r for k,r in xs.items() if r['task'] in TASK[2:]}
    counts=Counter((int(r['seed']),r['group']) for r in rows(B/'training_losses.csv'))
    assert set(counts)==set(y) and set(counts.values())=={500}
    for rec in rows(B/'training_exposure.csv'):
        key=int(rec['seed']),rec['group']
        cur=y[key]
        assert int(rec['real'])==102450 and sum(int(rec[x]) for x in ('sim_success','never','stable_fail'))==25550
        out['supplement']['%s-%s'%key]=dict(wins=[wins(x for x in cur.values() if x['task']==t) for t in TASK],
            total=wins(cur.values()),target=wins(target(cur).values()),labels_after_cut=rec['labels_after_cut'])
    def pool(g):
        return {(s,k):r for s in SEEDS for k,r in target(y[s,g]).items()}
    out['pooled']={g:dict(wins=[sum(wins(x for x in y[s,g].values() if x['task']==t) for s in SEEDS) for t in TASK],
                      target=wins(pool(g).values())) for g in FOCUS}
    out['seed_pairs']={str(s):pair(target(y[s,'E2']),target(y[s,'E3'])) for s in SEEDS}
    out['seed_pairs']['all']=pair(pool('E2'),pool('E3'))
    out['prefix']=pair(target(y[42,'E3']),target(y[42,'E4']))
    out['intervals']={}
    for rec in rows(B/'across_seeds.csv'):
        a,b=rec['left'],rec['right']
        parts=[]
        for t in TASK[2:]:
            layout=defaultdict(list)
            for k,r in states.items():
                if r['task']!=t:
                    continue
                layout[tuple(r['native_group'])].append(mean(int(y[s,b][k]['success'])-int(y[s,a][k]['success']) for s in SEEDS))
            assert len(layout)==4
            # Keep an entire native group together when resampling its perturbed states.
            parts.append([mean(v for g in selected for v in layout[g]) for selected in product(layout,repeat=4)])
        ds=[50*(x+z) for x,z in product(*parts)]
        ci=[pct(ds,q) for q in (.025,.975)]
        assert all(abs(x-float(rec[k]))<1e-6 for x,k in zip(ci,['layout_lo_pp','layout_hi_pp'])),ci
        out['intervals'][a+'-'+b]=ci
    ev=rows(B/'cube_events.csv')
    assert len(ev)==144 and len([v for v in ys if v['ever']=='1' and v['task']==TASK[3]])==144
    primary=[r for r in ev if r['group'] in FOCUS]
    for r in ev:
        x=y[int(r['seed']),r['group']][r['state_id']]
        assert x['ever']=='1' and x['success']==r['success'] and r['replay']=='1'
    lost=[r for r in primary if not int(r['success'])]
    out['cubes']=dict(ever=len(primary),first_held=sum(int(r['first_true_grasp']) for r in primary),
        terminal=wins(primary),lost=len(lost),lost_held=sum(int(r['loss_grasp']) for r in lost),
        exceeded=sum(int(r['loss_xy_exceeded']) for r in lost),xy_only=sum(int(r['loss_only_xy']) for r in lost))
    vr=rows(B/'validation_episodes.csv')
    val=defaultdict(dict)
    for r in vr:
        k,m=r['state_id'],r['model']
        assert k not in val[m] and not r['exception']
        assert r['task']==validation[k]['task'] and r['teacher_stage']==validation[k]['teacher_stage']
        assert r['checkpoint']==load(A/'protocol.json')['per_model'][m]['checkpoint_sha256']
        assert int(r['env_seed'])==validation[k]['env_seed'] and int(r['model_seed'])==validation[k]['model_seed']
        assert int(r['control_steps'])==validation[k]['max_steps']
        val[m][k]=r
    assert val['P2'].keys()==val['P3'].keys()==validation.keys() and len(vr)==748
    assert all(val['P2'][k]['initial_crop']==val['P3'][k]['initial_crop'] for k in validation)
    def levels(m,t,h,omit=None):
        return [r for k,r in val[m].items() if r['task']==t and r['teacher_stage']==h
                and (t,tuple(validation[k]['native_group']))!=omit]
    def points(omit=None):
        return [50*sum(mean(int(r['success']) for r in levels('P3',t,h,omit))-
                         mean(int(r['success']) for r in levels('P2',t,h,omit)) for t in TASK[2:])
                for h in ('never','stable_fail')]
    groups=sorted({(r['task'],tuple(r['native_group'])) for r in validation.values() if r['task'] in TASK[2:]})
    left,right=points()
    n=sum(len(levels('P2',t,h)) for t in TASK[2:] for h in ('never','stable_fail'))
    assert len(groups)==8 and n==244
    out['validation']=dict(P2=wins(val['P2'].values()),P3=wins(val['P3'].values()),n=n,
        delta=[left,right],crossing=left/(left-right),omit_one=[points(g) for g in groups],
        reversal=sum(math.prod(points(g))<0 for g in groups))
    for rule in ('observed','equal'):
        score={}
        for m in ('P2','P3'):
            tasks=[]
            for t in TASK[2:]:
                sets=[levels(m,t,k) for k in ('never','brief','stable_fail')]
                if rule=='observed':
                    tasks.append(sum(wins(v) for v in sets)/sum(map(len,sets)))
                else:
                    tasks.append(mean(wins(v)/len(v) for v in sets))
            score[m]=100*mean(tasks)
        out['validation'][rule]=score
    for row in rows(B/'validation_strata.csv'):
        t=TASK[['spoon','eggplant','carrot','cube'].index(row['task'])]
        for m in ('P2','P3'):
            z=levels(m,t,row['stage'])
            assert len(z)==int(row['n']) and wins(z)==int(row[m.lower()])


def compute():
    from bridge_index import check_starts
    check_starts()
    out={}
    refs=check_main(out)
    validation=teacher(out)
    check_supplement(out,refs,validation)
    assert out['stage2']['P0']['wins']==[4,1,0,4]
    assert out['stage2']['P3']['wins']==[10,10,12,1]
    assert [out['pooled'][k]['target'] for k in FOCUS]==[31,29,29]
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='Refresh the computed summary from the supplied episode files.')
    args=parser.parse_args()
    report=compute()
    path=E/'summary.json'
    if args.write:
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n', encoding='utf-8')
    else:
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
            if isinstance(a,list):
                return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
            if isinstance(a,float):
                return math.isclose(a,b,abs_tol=1e-9)
            return a==b
        assert same(load(path),report),'Unexpected mismatch in the saved report'
    print('Verified 1200 paired rollouts for experiments 1-3, 1560 paired and 748 validation rollouts for experiment 4, 80 archived rollouts, and six videos.')
    for k,v in report['contrasts'].items():
        print(k,'gains / losses',v['gained'],v['lost'],'delta %.2f pp'%v['pp'])
    print('E1R/E2/E3:',[report['pooled'][g]['target'] for g in FOCUS])
    print('Validation crossing %.2f%%'%(100*report['validation']['crossing']))
    print('Cubes:',report['cubes'])
