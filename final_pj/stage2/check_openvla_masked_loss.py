"""Check loss alignment, unchanged denominator, padding, and excluded gradients."""
import json
import sys
import torch
import torch.nn.functional as F
from openvla_loss import fixed_denominator_loss
from common import ROOT
sys.path.insert(0, str(ROOT/'report'))
from bridge_index import check_starts


def main():
    torch.manual_seed(42);batch,length,patches,vocab=2,12,3,32
    labels=torch.randint(0,vocab,(batch,length));labels[:,:4]=-100;labels[1,-2:]=-100
    logits=torch.randn(batch,length+patches,vocab,requires_grad=True)
    expanded=torch.cat([labels[:,:1],torch.full((batch,patches),-100),labels[:,1:]],1)
    reference=F.cross_entropy(logits[:,:-1].reshape(-1,vocab),expanded[:,1:].reshape(-1),ignore_index=-100)
    all_keep=fixed_denominator_loss(logits,labels,torch.ones(batch,dtype=torch.bool))
    assert torch.allclose(reference,all_keep,atol=1e-7)
    g1=torch.autograd.grad(reference,logits,retain_graph=True)[0]
    g2=torch.autograd.grad(all_keep,logits,retain_graph=True)[0]
    assert torch.allclose(g1,g2,atol=1e-8)
    masked=fixed_denominator_loss(logits,labels,torch.tensor([True,False]))
    gm=torch.autograd.grad(masked,logits,retain_graph=True)[0]
    assert gm[1].count_nonzero()==0 and torch.allclose(gm[0],g1[0],atol=1e-8)
    none=fixed_denominator_loss(logits,labels,torch.zeros(batch,dtype=torch.bool))
    gn=torch.autograd.grad(none,logits)[0]
    assert torch.isfinite(none) and none==0 and gn.count_nonzero()==0
    local = ROOT/'data/bridge_shared_stage2/indices.json'
    indices=check_starts(local if local.is_file() else None)
    assert len(indices)==128000 and sum(x['timestep']==0 for x in indices)==3665
    result=dict(loss_alignment=True,unmasked_gradient_equal=True,masked_gradient_zero=True,
        retained_gradient_scale_unchanged=True,all_excluded_batch_finite=True,padding_checked=True,
        original_slots=128000,excluded_slots=3665,supervised_slots=124335)
    result['local_dataset_checked'] = local.is_file()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
