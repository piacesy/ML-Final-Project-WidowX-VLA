"""Use the common Bridge archive for P4; preserve native Bridge validation."""
import os
import sys
import traceback
import draccus
import torch
import src.agent.trainer as trainers
from src.agent.configuration_pipeline import TrainPipelineConfig
from shared_bridge import SharedBridge
from train_entry import main

original=trainers.TorchRLDSInterleavedDataset


class DataFactory:
    def __init__(self,config,train=True,**kwargs):
        if config.dataset_mix=='bridge_shared':self.dataset=SharedBridge(config.data_path)
        else:self.dataset=original(config,train=train,**kwargs).dataset


trainers.TorchRLDSInterleavedDataset=DataFactory
original_preprocess=trainers.BaseTrainer.preprocess_batch


def checked_preprocess(self,batch):
    if 'shared_index' in batch:
        rank=int(os.environ.get('RANK','0'))
        width=self.train_cfg.per_device_batch_size*self.world_size
        expected=torch.arange(self.cnt_batch*width+rank,(self.cnt_batch+1)*width,self.world_size)
        assert torch.equal(batch['shared_index'],expected),'P4 shared sample cursor mismatch'
    return original_preprocess(self,batch)


trainers.BaseTrainer.preprocess_batch=checked_preprocess
if __name__=='__main__':
    try:
        cfg=draccus.parse(TrainPipelineConfig)
        if cfg.resume_run:
            state=torch.load(str(cfg.load_from_checkpoint)+'/auxiliary_data.pt',map_location='cpu',weights_only=False)
            os.environ['SHARED_START_INDEX']=str(state['cnt_update']*cfg.global_batch_size)
        else:os.environ['SHARED_START_INDEX']='0'
        main(cfg)
    except BaseException:
        sys.stderr=sys.__stderr__;traceback.print_exc();raise
