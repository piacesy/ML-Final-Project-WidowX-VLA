"""Identical frozen frame starts for pi0 and OpenVLA, sharded by DDP rank."""
import json
import io
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import IterableDataset


class SharedBridge(IterableDataset):
    def __init__(self,path):
        self.path=Path(path);self.manifest=json.loads((self.path/'MANIFEST.json').read_text())
        self.stats=json.loads((self.path/'bridge_statistics.json').read_text())
        self.rank=int(os.environ.get('RANK','0'));self.world=int(os.environ.get('WORLD_SIZE','1'))
        self.start_index=int(os.environ.get('SHARED_START_INDEX','0'))

    def __len__(self):return len(range(self.rank,self.manifest['samples'],self.world))

    def __iter__(self):
        from PIL import Image
        offset=0
        for shard in self.manifest['shards']:
            with np.load(self.path/shard['file']) as f:arrays={k:f[k] for k in f.files}
            for i in range(shard['samples']):
                index=offset+i
                if index<self.start_index:continue
                if index%self.world!=self.rank:continue
                lo,hi=arrays['image_offsets'][i:i+2]
                image=np.array(Image.open(io.BytesIO(arrays['image_blob'][lo:hi].tobytes())).convert('RGB'))
                action=arrays['action'][i].copy();state=arrays['state'][i].copy()
                for value,key in [(action[:,:6],'action'),(state,'proprio')]:
                    low=np.asarray(self.stats[key]['p01'])[:value.shape[-1]]
                    high=np.asarray(self.stats[key]['p99'])[:value.shape[-1]]
                    value[:]=np.clip(2*(value-low)/(high-low+1e-8)-1,-1,1)
                yield dict(observation={'image_primary':image[None],'proprio':state[None]},
                    task={'language_instruction':arrays['language'][i].item().encode()},
                    action=action[None],action_pad_mask=np.broadcast_to(arrays['mask'][i][None,:,None],(1,4,7)).copy(),
                    dataset_name=b'bridge_shared',shared_index=index)
            offset+=shard['samples']
