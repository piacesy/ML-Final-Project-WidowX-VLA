"""Read frozen schedule slots with exact Bridge masking and per-slot replayable augmentation."""
import importlib.util
import json
import os
from functools import lru_cache

import numpy as np
from common import PROJECT, ROOT, atomic_json, digest
from openvla_shared import DATA, TokenizedBridge
from prismatic.vla.action_tokenizer import ActionTokenizer

DEST=ROOT/'data/openvla_full_matched_v1'

def read(path):
    return json.loads(path.read_text())

class Frames:
    def __init__(self,group,start,write_audit=True):
        self.group=group
        self.start=start
        self.rank=int(os.environ.get('RANK','0'))
        self.world=int(os.environ.get('WORLD_SIZE','1'))
        manifest=read(DEST/f'{group}.json')
        path=DEST/f'{group}.npy'
        assert digest(path)==manifest['index_sha256'] and digest(DEST/'banks.json')==manifest['banks_sha256']
        self.plan=np.load(path,mmap_mode='r')
        assert len(self.plan)==manifest['rows']
        self.banks=read(DEST/'banks.json')
        self.bounds=np.asarray(self.banks['bounds'])
        self.real=self.banks['real_shards']
        stats=read(DATA/'bridge_statistics.json')['action']
        self.low=np.asarray(stats['p01'][:6])
        self.high=np.asarray(stats['p99'][:6])
        first=np.zeros(self.bounds[-1],dtype=bool)
        for i in range(self.real):
            with np.load(DEST/f'bank_{i:04d}.npz') as z:
                first[self.bounds[i]:self.bounds[i+1]]=z['t']==0
        self.keep=~first[self.plan]
        if self.rank==0 and write_audit:
            sim=manifest['simulation']
            atomic_json(PROJECT/'results/stage2/openvla_full_matched_v1'/group/'supervision.json',
                        dict(presented=len(self.plan), real_presented=manifest['real'],
                             real_supervised=int(self.keep.sum()-sum(sim)), sim_supervised=sim,
                             masked=int((~self.keep).sum()),index_sha256=manifest['index_sha256']))
        import tensorflow as tf
        tf.config.set_visible_devices([],'GPU')
        # Load the same stateless TF augmentations as the pi0 training data pipeline.
        spec=importlib.util.spec_from_file_location('intact_pixel_aug',PROJECT/'third_party/INT-ACT/src/data/dlimp/augmentations.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        @tf.function(input_signature=[tf.TensorSpec([],tf.string),tf.TensorSpec([],tf.int32)])
        def pixels(encoded,slot):
            img=tf.io.decode_jpeg(encoded,channels=3)
            img=tf.ensure_shape(img,[224,224,3])
            return module.augment_image(img,seed=tf.stack([42,slot]),random_resized_crop=dict(scale=[.8,1.],ratio=[.9,1.1]),
                    random_brightness=[.1],random_contrast=[.9,1.1],random_saturation=[.9,1.1],random_hue=[.05],
                    augment_order=['random_resized_crop','random_brightness','random_contrast','random_saturation','random_hue'])
        self.pixels=pixels

    @lru_cache(maxsize=None)
    def table(self,b):
        prefix=DEST/f'bank_{b:04d}'
        with np.load(prefix.with_suffix('.npz')) as z:
            arrays={k:z[k] for k in ('offset','action','language')}
        return arrays,read(prefix.with_suffix('.json'))['language']

    @lru_cache(maxsize=128)
    def images(self,b):
        return (DEST/f'bank_{b:04d}.jpgs').open('rb')

    def __iter__(self):
        for slot in range(self.start+self.rank,len(self.plan),self.world):
            row=self.plan[slot]
            bank=int(self.bounds.searchsorted(row,side='right')-1)
            i=int(row-self.bounds[bank])
            z,langs=self.table(bank)
            file=self.images(bank)
            l,h=z['offset'][i:i+2]
            file.seek(int(l))
            jpeg=file.read(int(h-l))
            assert len(jpeg)==h-l
            img=self.pixels(jpeg,slot).numpy()
            a=z['action'][i].copy()
            a[:6]=np.clip(2*(a[:6]-self.low)/(self.high-self.low+1e-8)-1,-1,1)
            yield dict(observation={'image_primary':img[None]},task={'language_instruction':langs[z['language'][i]].encode()},
                       action=a[None,None],action_pad_mask=np.ones((1,1,7),bool),shared_index=slot)

class FrozenTokenizedBridge(TokenizedBridge):
    def __init__(self,group,processor,start,write_audit=True):
        self.source=Frames(group,start,write_audit)
        self.processor=processor
        self.action_tokenizer=ActionTokenizer(processor.tokenizer)
        self.keep=self.source.keep

def tokenized_dataset(group,processor,start,write_audit=True):
    return FrozenTokenizedBridge(group,processor,start,write_audit)
