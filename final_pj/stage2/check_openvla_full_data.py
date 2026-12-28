"""Audit the exact full-training input pipeline on CPU before the F1/F2/F3 handoff."""
import numpy as np
import torch
from common import PROJECT,atomic_json
from openvla_shared import load_processor,make_collator
from openvla_full_data import tokenized_dataset,DEST
from openvla_loss import fixed_denominator_loss


def simulation_cases(frames):
    # Select real exported first-command and release slots from this run's frozen plan.
    cases={}
    for bank in range(frames.real,len(frames.bounds)-1):
        with np.load(DEST/f'bank_{bank:04d}.npz') as table:
            t=table['t']
            grip=table['action'][:,6]
        local=frames.plan-frames.bounds[bank]
        positions=np.flatnonzero((local>=0)&(local<len(t)))
        idx=local[positions]
        first=positions[t[idx]==0]
        opened=positions[(t[idx]>0)&(grip[np.maximum(idx-1,0)]<.5)&(grip[idx]>.5)]
        if len(first):
            cases['first_command']=int(first[0])
        if len(opened):
            cases['release']=int(opened[0])
    assert len(cases)==2
    return cases

def main():
    processor=load_processor()
    summary={}
    datasets={}
    for group in ('F1','F2','F3'):
        ds=tokenized_dataset(group,processor,0)
        datasets[group]=ds
        masked=int(np.flatnonzero(~ds.keep)[0])
        slots=[int(np.flatnonzero(ds.keep)[0]),masked]
        if group=='F3':
            cases=simulation_cases(ds.source)
            assert all(ds.keep[i] for i in cases.values())
            slots.extend(cases.values())
        rows=[]
        for slot in slots:
            ds.source.start=slot
            item=next(iter(ds))
            assert item['shared_index']==slot and item['loss_keep']==(slot!=masked)
            assert item['pixel_values'].shape[-2:]==(224,224) and (item['labels']!=-100).sum()==8
            rows.append(item)
        assert make_collator(processor)(rows)['loss_keep'].sum()==len(slots)-1
        summary[group]=dict(slots=slots,supervised=int(ds.keep.sum()),masked=int((~ds.keep).sum()))
    a,b=datasets['F2'].source,datasets['F3'].source
    real=b.plan<b.bounds[b.real]
    assert (a.plan[real]==b.plan[real]).all() and real.sum()==102450
    a.start=b.start=int(np.flatnonzero(real)[0])
    assert np.array_equal(next(iter(a))['observation']['image_primary'],next(iter(b))['observation']['image_primary'])
    logits=torch.randn(2,13,24,requires_grad=True)
    labels=torch.randint(0,24,(2,10))
    labels[:,:2]=-100
    fixed_denominator_loss(logits,labels,torch.tensor([False,True])).backward()
    assert logits.grad[0].count_nonzero()==0 and logits.grad[1].count_nonzero()>0
    result=dict(groups=summary,shared_real_slots=102450,masked_gradient_zero=True,paired_augmentation=True,simulation_cases=cases)
    atomic_json(PROJECT/'results/stage2/openvla_full_matched_v1/data_preflight.json',result)
    print(result)

if __name__=='__main__':
    main()
