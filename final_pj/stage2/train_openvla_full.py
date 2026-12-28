"""Matched OpenVLA full SFT. Each rank owns a recoverable FSDP parameter shard."""
import argparse
import json
import math
import os
import random
import shutil
import time
from functools import partial
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
import torch.distributed as dist
from timm.models.vision_transformer import Block
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, MixedPrecision, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from common import ROOT, PROJECT, atomic_json, digest, revision
from openvla_shared import BASE, DATA, TokenizedBridge, OpenVLAForActionPrediction, action_statistics, load_processor, make_collator
from openvla_loss import fixed_denominator_loss

WEIGHTS = ROOT / 'checkpoints/openvla_full_matched_v1'
RUN = PROJECT / 'results/stage2/openvla_full_matched_v1'
F1_BATCH_CHANGE = WEIGHTS / 'F1/recovery/step_000100'
# grouped by (updates, batch, peak LR, warmup, scheduler period, min LR)
GROUPS = dict(smoke=(15,16,5e-5,3,15,5e-6), F4=(500,256,5e-5,50,500,5e-6),
              F1=(1513,1024,5e-5,200,10000000,1e-8), F2=(500,256,1e-5,50,500,1e-6),
              F3=(500,256,1e-5,50,500,1e-6))

def read(path):
    return json.loads(path.read_text())

def batching(group, update, global_batch):
    micro = 16 if group == 'F1' and update > 100 else 4
    assert global_batch % (micro*4) == 0
    return micro, global_batch//(micro*4)

def rate(update, peak, warmup, period, floor):
    # INT-ACT starts optimizer at min_lr and calls scheduler.step() after optimizer.step().
    position = max(0, update-2)
    if position < warmup:
        return floor + (peak-floor)*position/warmup
    return floor+(peak-floor)*(1+math.cos(math.pi*(position-warmup)/(period-warmup)))/2

def committed(folder):
    return sorted(p.parent for p in folder.glob('step_*/COMPLETE.json'))

def check_config(folder, saved, current):
    if saved != current:
        raise RuntimeError(f'Incompatible training configuration for {folder}')

def save_recovery(folder, model, optimizer, cfg, update, counts, rank):
    step = folder/f'step_{update:06d}'
    step.mkdir(parents=True, exist_ok=True)
    if rank==0:
        print(f'saving recovery update {update}', flush=True)
    shard = step/f'rank_{rank}.pt'
    tmp = shard.with_suffix('.tmp')
    with tmp.open('wb') as f:
        torch.save(dict(update=update, names=[n for n,_ in model.named_parameters()],
                        params=[p.detach().cpu().clone() for p in model.parameters()],
                        optimizer=optimizer.state_dict(), counts=counts,
                        rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())),
                   f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(shard)
    dist.barrier()
    if rank==0:
        atomic_json(step/'COMPLETE.json', dict(config=cfg, update=update,
                    sizes=[(step/f'rank_{i}.pt').stat().st_size for i in range(4)]))
        for old in committed(folder)[:-2]:
            if old != F1_BATCH_CHANGE:
                shutil.rmtree(old)
    dist.barrier()

def restore(step, model, optimizer, cfg, rank):
    meta = read(step/'COMPLETE.json')
    path = step/f'rank_{rank}.pt'
    check_config(step, meta['config'], cfg)
    assert path.stat().st_size==meta['sizes'][rank]
    state=torch.load(path, map_location='cpu')
    assert state['update']==meta['update'] and state['names']==[n for n,_ in model.named_parameters()]
    for target, value in zip(model.parameters(), state['params'], strict=True):
        assert target.shape==value.shape and target.dtype==value.dtype
        target.data.copy_(value)
    optimizer.load_state_dict(state['optimizer'])
    py, np_rng, cpu, gpu = state['rng']
    random.setstate(py)
    np.random.set_state(np_rng)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    return state['update'], state['counts']

def export(model, output, cfg, counts, rank):
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        state=model.state_dict()
    if rank==0:
        from huggingface_hub import split_torch_state_dict_into_shards
        from safetensors.torch import save_file
        folder=output/'full_model'
        folder.mkdir(exist_ok=True)
        for key in state:
            state[key]=state[key].to(torch.bfloat16) if state[key].is_floating_point() else state[key]
        split=split_torch_state_dict_into_shards(state,max_shard_size='4GB',filename_pattern='model{suffix}.safetensors')
        hashes={}
        for name,keys in split.filename_to_tensors.items():
            path=folder/name
            tmp=path.with_suffix('.tmp')
            save_file({k:state[k].contiguous() for k in keys},str(tmp),metadata={'format':'pt'})
            tmp.replace(path)
            hashes[str(path.relative_to(output))]=digest(path)
        atomic_json(folder/'model.safetensors.index.json',dict(metadata=split.metadata,weight_map=split.tensor_to_filename))
        for name in ('config.json','generation_config.json'):
            shutil.copy2(BASE/name,folder/name)
        atomic_json(output/'action_statistics.json',action_statistics())
        atomic_json(output/'COMPLETE.json',dict(config=cfg,counts=counts, weight_sha256=hashes))
    dist.barrier()

def main():
    args=argparse.ArgumentParser()
    args.add_argument('group',choices=GROUPS)
    args.add_argument('--until',type=int)
    args=args.parse_args()
    group=args.group
    rank=int(os.environ['RANK'])
    device=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group('nccl')
    assert dist.get_world_size()==4
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    total,batch_size,peak,warmup,period,floor=GROUPS[group]
    micro,accum=batching(group,1,batch_size)
    output=WEIGHTS/group
    output.mkdir(parents=True,exist_ok=True)
    parent=WEIGHTS/'F1'/'full_model' if group in ('F2','F3') else BASE
    parent_manifest=parent.parent/'COMPLETE.json' if parent!=BASE else BASE/'DOWNLOAD_COMPLETE.json'
    data_manifest=(DATA/'MANIFEST.json' if group in ('F4','smoke') else
                   ROOT/'data/openvla_full_matched_v1'/f'{group}.json')
    cfg=dict(group=group, total=total, batch=batch_size, initial_micro=micro, initial_accum=accum, seed=42,
             micro_from_step_101=batching(group,101,batch_size)[0],
             peak_lr=peak, warmup=warmup, period=period, floor_lr=floor, weight_decay=0,
             optimizer='AdamW8bit', bnb=bnb.__version__, torch=str(torch.__version__), world=4,
             parent=str(parent), parent_sha256=digest(parent_manifest),data_sha256=digest(data_manifest),
             training_code=digest(Path(__file__)), masked_bridge_first=True)
    if (output/'COMPLETE.json').exists():
        check_config(output, read(output/'COMPLETE.json')['config'], cfg)
        return
    if rank==0:
        print(f'loading {group} from {parent}; batch={batch_size}, micro={micro}, accum={accum}', flush=True)
        atomic_json(RUN/group/'config.json',dict(cfg,revision=revision()))
    processor=load_processor()
    base=OpenVLAForActionPrediction.from_pretrained(str(parent),torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
                                                    local_files_only=True,attn_implementation='eager')
    base.language_model.config.use_cache=False
    base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base.requires_grad_(True)
    assert sum(p.numel() for p in base.parameters() if p.requires_grad)==7541237184
    model=FSDP(base.float(),device_id=device,limit_all_gathers=True,
               auto_wrap_policy=partial(transformer_auto_wrap_policy,transformer_layer_cls={Block,LlamaDecoderLayer}),
               mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16))
    optimizer=bnb.optim.AdamW8bit(model.parameters(),lr=peak,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    recoveries=committed(output/'recovery')
    first,counts=(0,[0,0])
    torch.manual_seed(42+rank*1000)
    if recoveries:
        first,counts=restore(recoveries[-1],model,optimizer,cfg,rank)
        assert counts[0] == first * batch_size
        if rank==0:
            print(f'restored {group} at {first}, sample cursor {counts[0]}, supervised {counts[1]}',flush=True)
    def make_loader(cursor, per_device):
        if group in ('F4','smoke'):
            dataset=TokenizedBridge(processor,start_index=cursor,exclude_first_frame_loss=True)
        else:
            from openvla_full_data import tokenized_dataset
            dataset=tokenized_dataset(group,processor,cursor)
        return iter(torch.utils.data.DataLoader(dataset,batch_size=per_device,collate_fn=make_collator(processor)))
    loader = None
    finish=args.until or total
    assert first<=finish<=total
    model.train()
    probes=[p for p in model.parameters() if p.numel()>128] if group=='smoke' else []
    start_values=[p.detach().flatten()[:128].cpu().clone() for p in probes]
    for update in range(first+1,finish+1):
        next_micro,accum=batching(group,update,batch_size)
        if loader is None or next_micro != micro:
            micro = next_micro
            loader = make_loader((update-1)*batch_size, micro)
            if rank == 0:
                print(f'update {update}, micro={micro}, accumulation={accum}', flush=True)
        tick=time.monotonic()
        lr=rate(update,peak,warmup,period,floor)
        optimizer.param_groups[0]['lr']=lr
        metrics=torch.zeros(2,device=device)
        for m in range(accum):
            sample=next(loader)
            idx=(update-1)*batch_size + m*micro*4 + rank
            assert torch.equal(sample['shared_indices'],torch.arange(idx,idx+micro*4,4))
            keep=sample['loss_keep'].to(device)
            inputs={k:sample[k].to(device) for k in ('input_ids','attention_mask','pixel_values')}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(**inputs,use_cache=False)
                loss=fixed_denominator_loss(pred.logits,sample['labels'].to(device),keep)
            assert torch.isfinite(loss)
            (loss/accum).backward()
            metrics[0]+=loss.detach()/(accum*4)
            metrics[1]+=keep.sum()
            del pred,loss,inputs
        norm=model.clip_grad_norm_(1.)
        assert torch.isfinite(norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        dist.all_reduce(metrics)
        counts=[counts[0]+batch_size,counts[1]+int(metrics[1])]
        if rank==0:
            row=dict(group=group,update=update,total=total,presented=counts[0],supervised=counts[1],loss=metrics[0].item(),
                     grad_norm=norm.item(),lr=lr,seconds=time.monotonic()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            print(json.dumps(row),flush=True)
            atomic_json(RUN/group/'progress.json',row)
        if update%100==0 or update==finish:
            if probes:
                assert any(not torch.equal(ref,p.detach().flatten()[:128].cpu()) for ref,p in zip(start_values,probes))
            save_recovery(output/'recovery',model,optimizer,cfg,update,counts,rank)
    if finish==total:
        assert counts[0]==batch_size*total
        if group=='F4':
            assert counts[1]==124335
        if group=='smoke':
            if rank==0:
                atomic_json(output/'COMPLETE.json',dict(config=cfg,counts=counts,resumed_from=first))
        else:
            del optimizer
            export(model,output,cfg,counts,rank)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    main()
