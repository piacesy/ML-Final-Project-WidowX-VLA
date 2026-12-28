"""TFDS builders and INT-ACT registration for frozen-teacher command labels."""
import io
import json
from common import ROOT
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

NAMES=['widowx_sim_spoon','widowx_sim_eggplant','widowx_sim_carrot','widowx_sim_cube']


class SimBuilder(tfds.core.GeneratorBasedBuilder, skip_registration=True):
    VERSION=tfds.core.Version('2.0.0')
    def __init__(self,*args,records=None,**kwargs):
        self.records=records or []
        super().__init__(*args,**kwargs)

    def _info(self):
        return self.dataset_info_from_configs(features=tfds.features.FeaturesDict({
            'episode_metadata':{'episode_id':tfds.features.Text(),'source':tfds.features.Text()},
            'steps':tfds.features.Dataset({
                'observation':{'image_0':tfds.features.Image(shape=(224,224,3),encoding_format='jpeg'),
                               'state':tfds.features.Tensor(shape=(7,),dtype=np.float32)},
                'action':tfds.features.Tensor(shape=(7,),dtype=np.float32),
                'language_instruction':tfds.features.Text(),
                'is_first':np.bool_,'is_last':np.bool_,'is_terminal':np.bool_,
                'reward':np.float32,'discount':np.float32})}))

    def _split_generators(self,dl_manager):
        return {split:self._generate_examples([r for r in self.records if r['split']==split])
                for split in ['train','val']}

    def _generate_examples(self,records):
        for r in records:
            with np.load(ROOT/r['workspace_npz']) as a:
                n=len(a['action_bridge'])
                if len(a['state_bridge'])==n:n-=1 # legacy: no invented terminal observation
                if n<1 or len(a['state_bridge'])<n+1:raise ValueError('Missing observations')
                offsets=a['image_jpeg_offsets'];blob=a['image_jpeg_blob'];steps=[]
                for t in range(n+1):
                    image=io.BytesIO(blob[offsets[t]:offsets[t+1]].tobytes())
                    steps.append(dict(observation=dict(image_0=image,state=a['state_bridge'][t]),
                        action=a['action_bridge'][t] if t<n else np.zeros(7,np.float32),
                        language_instruction=r['language_instruction'],is_first=t==0,is_last=t==n,
                        is_terminal=False,reward=np.float32(a['success_trace'][t] if t<n else 0),
                        discount=np.float32(1)))
                yield r['unique_id'],dict(episode_metadata=dict(episode_id=r['unique_id'],
                                         source=r['workspace_npz']),steps=steps)


class WidowxSimSpoon(SimBuilder): pass
class WidowxSimEggplant(SimBuilder): pass
class WidowxSimCarrot(SimBuilder): pass
class WidowxSimCube(SimBuilder): pass
BUILDERS=[WidowxSimSpoon,WidowxSimEggplant,WidowxSimCarrot,WidowxSimCube]


def simulation_command_transform(trajectory):
    # The RLDS terminal observation has no valid action. Keep commands unchanged.
    trajectory=tf.nest.map_structure(lambda x:x[:-1],trajectory)
    trajectory['observation']['proprio']=trajectory['observation']['state']
    return trajectory


def register():
    from src.data.oxe.oxe_dataset_configs import OXE_DATASET_CONFIGS,ProprioEncoding,ActionEncoding
    from src.data.oxe.oxe_dataset_mixes import OXE_NAMED_MIXES
    from src.data.oxe.oxe_standardization_transforms import OXE_STANDARDIZATION_TRANSFORMS
    for name in NAMES:
        OXE_DATASET_CONFIGS[name]=dict(image_obs_keys={'primary':'image_0','secondary':None,'wrist':None},
            depth_obs_keys={'primary':None,'secondary':None,'wrist':None},
            proprio_encoding=ProprioEncoding.POS_EULER,action_encoding=ActionEncoding.EEF_POS)
        OXE_STANDARDIZATION_TRANSFORMS[name]=simulation_command_transform
        OXE_NAMED_MIXES[name]=[(name,1.)]
    OXE_NAMED_MIXES['stage2_bridge_sim']=[('bridge_dataset',.8)]+[(n,.05) for n in NAMES]
    OXE_NAMED_MIXES['stage2_sim_only']=[(n,.25) for n in NAMES]
