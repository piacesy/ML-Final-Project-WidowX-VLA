"""INT-ACT entry point with stage-two registration and runtime accounting."""
import os
import time
import sys
import traceback
from collections import Counter
from pathlib import Path
import draccus
import torch
from common import atomic_json,revision
from data_extension import register
register()
from src.agent.configuration_pipeline import TrainPipelineConfig
from src.agent.trainer import PI0Trainer
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy


@draccus.wrap()
def main(config: TrainPipelineConfig):
    start=time.monotonic()
    trainer=PI0Trainer(train_cfg=config,model_class=PI0Policy)
    ready=time.monotonic();first=trainer.cnt_update
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    torch.cuda.synchronize()
    local=dict(source_counts=dict(trainer.source_sample_counts),
               peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    ranks=[None]*trainer.world_size
    if trainer.multi_gpu:torch.distributed.all_gather_object(ranks,local)
    else:ranks[0]=local
    counts=Counter()
    for rank in ranks:counts.update(rank['source_counts'])
    if trainer.main_rank:
        atomic_json(Path(os.environ['VLA_LOG_DIR'])/(config.name+'_runtime.json'),dict(
            code_commit=revision(),setting=config.name,start_update=first,final_update=trainer.cnt_update,
            actual_global_batch=trainer.actual_global_batch_size,world_size=trainer.world_size,
            sample_presentations=trainer.cnt_update*trainer.actual_global_batch_size,
            invocation_sample_presentations=(trainer.cnt_update-first)*trainer.actual_global_batch_size,
            source_sample_counts=dict(counts),per_rank=ranks,
            init_seconds=ready-start,train_validation_save_seconds=time.monotonic()-ready,
            gpu_hours=(time.monotonic()-start)*trainer.world_size/3600,
            main_rank_peak_allocated=torch.cuda.max_memory_allocated(),
            main_rank_peak_reserved=torch.cuda.max_memory_reserved(),
            completed=trainer.cnt_update==config.n_updates))

if __name__=='__main__':
    try:
        main()
    except BaseException:
        # Upstream suppresses nonzero-rank stderr. Preserve the actual cause.
        failure=traceback.format_exc()
        path=Path(os.environ.get('VLA_LOG_DIR','.'))/('failure_rank_'+os.environ.get('RANK','0')+'.txt')
        path.write_text(failure)
        sys.stderr=sys.__stderr__
        print(failure,file=sys.stderr,flush=True)
        raise
