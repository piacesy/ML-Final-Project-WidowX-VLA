"""INT-ACT π0 training using a slot-indexed iterable, with the original Bridge validation."""
import os
import sys
import traceback
import draccus
import torch

import src.agent.trainer as trainers
from src.agent.configuration_pipeline import TrainPipelineConfig
from train_entry import main
from failure_frames import StudyFrames

original=trainers.TorchRLDSInterleavedDataset
preprocess=trainers.BaseTrainer.preprocess_batch


class Factory:
    def __init__(self,config,train=True,**kw):
        if train:
            assert config.dataset_mix=='failure_study'
            self.dataset=StudyFrames(os.environ['STUDY_GROUP'],int(os.environ['STUDY_SEED']),
                                     int(os.environ['STUDY_START']))
        else:
            self.dataset=original(config,train=False,**kw).dataset


def checked(self,batch):
    if 'shared_index' in batch:
        rank=int(os.environ['RANK'])
        width=self.train_cfg.per_device_batch_size*self.world_size
        start=self.cnt_batch*width
        slots=torch.arange(start+rank,start+width,self.world_size)
        assert torch.equal(batch['shared_index'],slots), 'Unexpected rank or data cursor'
        # Pair training noise across arms even if a restart changes how many
        # validation batches the process has already consumed.
        seed=self.train_cfg.seed+start+rank
        torch.random.default_generator.manual_seed(seed)
        with torch.cuda.device(self.device):
            torch.cuda.manual_seed(seed)
    return preprocess(self,batch)


if __name__=='__main__':
    trainers.TorchRLDSInterleavedDataset=Factory
    trainers.BaseTrainer.preprocess_batch=checked
    try:
        cfg=draccus.parse(TrainPipelineConfig)
        assert cfg.seed==int(os.environ['STUDY_SEED']) and cfg.data.train.correct_action_mask
        main(cfg)
    except BaseException:
        sys.stderr=sys.__stderr__
        traceback.print_exc()
        raise
