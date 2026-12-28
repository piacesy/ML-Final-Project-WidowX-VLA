"""Remove selected examples' supervision without changing other examples' weight."""
import torch
import torch.nn.functional as F


def aligned_action_logits(logits, labels):
    # Prismatic inserts image patches after BOS. The last patch predicts the
    # first text token; all image positions except that one have ignored labels.
    patches=logits.shape[1]-labels.shape[1]
    assert patches>=0
    return logits[:,patches:-1].float(),labels[:,1:]


def fixed_denominator_loss(logits,labels,keep):
    scores,targets=aligned_action_logits(logits,labels)
    per_token=F.cross_entropy(scores.reshape(-1,scores.shape[-1]),targets.reshape(-1),
                             ignore_index=-100,reduction='none').reshape_as(targets)
    denominator=(targets!=-100).sum()
    assert denominator>0
    # Intentionally DO NOT divide by the retained-example count: the only
    # intervention is removal of first-frame contributions at their old slots.
    return (per_token*keep[:,None]).sum()/denominator


@torch.no_grad()
def action_metric_sums(logits,labels,keep):
    scores,targets=aligned_action_logits(logits,labels)
    predictions=scores.argmax(-1)
    actions=(targets>=31744)&(targets<32000)
    gripper=actions&(actions.cumsum(-1)==7)
    actions=actions&keep[:,None]
    gripper=gripper&actions;motion=actions&~gripper
    def normalized(ids):return ((32000-ids-1).clamp(0,254).float()+.5)*2/255-1
    pred_norm,target_norm=normalized(predictions),normalized(targets)
    return torch.stack([
        ((predictions==targets)&actions).sum(),actions.sum(),
        ((pred_norm-target_norm).abs()*motion).sum(),motion.sum(),
        (((pred_norm>.5)==(target_norm>.5))&gripper).sum(),gripper.sum(),
        (((predictions<31744)|(predictions>=32000))&actions).sum(),
    ]).float()
