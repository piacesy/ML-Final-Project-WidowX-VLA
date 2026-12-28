"""Present paired Bridge and simulated observations by global training slot."""
from functools import lru_cache
import os
import numpy as np
from torch.utils.data import IterableDataset

from failure_study import DATA, ROOT, RAW, digest, read

BRIDGE=ROOT/'data/bridge_shared_stage2'


def image_transform(seed):
    import tensorflow as tf
    from src.data.dlimp.augmentations import augment_image
    tf.config.set_visible_devices([], 'GPU')

    @tf.function(input_signature=[tf.TensorSpec([],tf.string),tf.TensorSpec([],tf.int32)])
    def pixels(jpeg,slot):
        image=tf.ensure_shape(tf.io.decode_jpeg(jpeg,channels=3),[224,224,3])
        return augment_image(image,seed=tf.stack([seed,slot]),
                 random_resized_crop=dict(scale=[.8,1.],ratio=[.9,1.1]),
                 random_brightness=[.1],random_contrast=[.9,1.1],
                 random_saturation=[.9,1.1],random_hue=[.05],
                 augment_order=['random_resized_crop','random_brightness','random_contrast',
                                'random_saturation','random_hue'])
    return pixels


def normalize(value,stats):
    x=np.array(value,dtype=np.float32,copy=True)
    n=x.shape[-1]
    lo,hi=(np.asarray(stats[k][:n],dtype=np.float32) for k in ['p01','p99'])
    return np.clip(2*(x-lo)/(hi-lo+1.e-8)-1,-1,1)


class StudyFrames(IterableDataset):
    def __init__(self,group,seed,start=0,pixels=None):
        self.rank=int(os.environ.get('RANK',0))
        self.world=int(os.environ.get('WORLD_SIZE',1))
        self.start=start
        path=DATA/f'seed_{seed}'/f'{group}.npy'
        self.spec=read(path.with_suffix('.json'))
        assert digest(path)==self.spec['sha256']
        assert digest(DATA/'train.json')==self.spec['train']
        assert digest(BRIDGE/'MANIFEST.json')==self.spec['bridge']
        self.rows=np.load(path,mmap_mode='r')
        self.records=read(DATA/'train.json')
        self.bridge=read(BRIDGE/'MANIFEST.json')
        self.stats=read(BRIDGE/'bridge_statistics.json')
        assert digest(BRIDGE/'bridge_statistics.json')==self.bridge['statistics_sha256']
        self.pixels=pixels or image_transform(seed)
        assert self.rows.shape==(128000,4) and self.start%self.world==0

    @lru_cache(maxsize=1)
    def real(self,shard):
        info=self.bridge['shards'][shard]
        path=BRIDGE/info['file']
        assert digest(path)==info['sha256'] and info['samples']==512
        with np.load(path,allow_pickle=False) as f:
            return {k:f[k] for k in f.files}

    @lru_cache(maxsize=512)
    def episode(self,i):
        row=self.records[i]
        path=RAW/row['arrays']
        assert row['partition']=='train' and digest(path)==row['npz_sha256']
        with np.load(path,allow_pickle=False) as f:
            return {k:f[k] for k in ('image_jpeg_blob','image_jpeg_offsets','state_bridge','action_bridge')}

    def __len__(self):
        return len(range(self.start+self.rank,len(self.rows),self.world))

    def __iter__(self):
        for slot in range(self.start+self.rank,len(self.rows),self.world):
            yield self.frame(slot)

    def frame(self,slot):
        i,t,triple,order=self.rows[slot].tolist()
        if i<0:
            b,j=divmod(t,512)
            z=self.real(b)
            lo,hi=z['image_offsets'][j:j+2]
            image=z['image_blob'][lo:hi].tobytes()
            state=z['state'][j]
            action=z['action'][j].copy()
            mask=z['mask'][j]
            text=z['language'][j].item()
            name='bridge_dataset'
        else:
            row=self.records[i]
            z=self.episode(i)
            lo,hi=z['image_jpeg_offsets'][t:t+2]
            image=z['image_jpeg_blob'][lo:hi].tobytes()
            state=z['state_bridge'][t]
            n=len(z['action_bridge'])
            steps=np.arange(t,t+4)
            action=z['action_bridge'][np.minimum(steps,n-1)].copy()
            mask=steps<n
            text=row['instruction']
            name=row['task']+'.'+row['teacher_stage']
        assert mask[0] and text and action.shape==(4,7) and state.shape==(7,)
        action[:,:6]=normalize(action[:,:6],self.stats['action'])
        state=normalize(state,self.stats['proprio'])
        pixels=self.pixels(image,slot).numpy()
        return dict(observation={'image_primary':pixels[None],'proprio':state[None]},
                    task={'language_instruction':text.encode()},action=action[None],
                    action_pad_mask=np.broadcast_to(mask[None,:,None],(1,4,7)).copy(),
                    dataset_name=name.encode(),shared_index=slot)
