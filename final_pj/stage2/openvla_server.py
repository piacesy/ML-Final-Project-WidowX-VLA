"""OpenVLA RPC: native seven-token prediction, one environment action per call."""
import argparse
import asyncio
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from common import atomic_json
from openvla_shared import BASE,load_base
from policy_server_client import msgpack_numpy
import websockets.asyncio.server
import websockets.exceptions
import traceback


async def serve(policy,port):
    # Keep OpenVLA independent of INT-ACT/LeRobot imports in the legacy server.
    async def handle(ws):
        packer=msgpack_numpy.Packer()
        await ws.send(packer.pack({'model':'openvla','action_step':1}))
        try:
            async for raw in ws:
                request=msgpack_numpy.unpackb(raw)
                if 'new_model_path' in request:
                    policy.switch_model(request['new_model_path']);result={'status':'model switched'}
                elif request.get('reset',False):
                    policy.reset();result={'status':'reset'}
                else:result=policy.select_action(request)
                await ws.send(packer.pack(result))
        except websockets.exceptions.ConnectionClosed:pass
        except Exception:
            traceback.print_exc()
            await ws.send(traceback.format_exc());await ws.close(code=1011)
    async with websockets.asyncio.server.serve(handle,'localhost',port,compression=None,max_size=None) as server:
        await server.serve_forever()


class Policy:
    def __init__(self,checkpoint,metadata):
        self.checkpoint=checkpoint.resolve()
        full_weights = self.checkpoint / 'full_model'
        self.model,self.processor=load_base('cuda:0', full_weights if full_weights.is_dir() else BASE)
        self.key='bridge_orig'
        if self.checkpoint!=BASE.resolve():
            assert (self.checkpoint/'COMPLETE.json').exists()
            assert full_weights.is_dir(), "Expected a full-model checkpoint"
            self.key='stage2_bridge'
            self.model.norm_stats[self.key]={'action':json.loads((self.checkpoint/'action_statistics.json').read_text())}
        self.model.eval()
        atomic_json(metadata,dict(checkpoint=str(self.checkpoint),unnorm_key=self.key,
            action_statistics=self.model.get_action_stats(self.key),action_step=1,
            attention='eager',dtype='bfloat16',image_pre_resize='PIL Lanczos 224x224',
            proprio_used=False))

    def switch_model(self,path):
        if Path(path).resolve()!=self.checkpoint:raise ValueError('Fixed-checkpoint server')

    def reset(self):pass

    @torch.inference_mode()
    def select_action(self,obs):
        if '_episode_seed' in obs:torch.manual_seed(int(obs['_episode_seed']))
        image=Image.fromarray(np.asarray(obs['observation.images.top'],dtype=np.uint8)).resize((224,224),Image.Resampling.LANCZOS)
        prompt=f"In: What action should the robot take to {obs['task'].lower()}?\nOut:"
        inputs=self.processor(prompt,image,return_tensors='pt').to('cuda:0',dtype=torch.bfloat16)
        # predict_action inserts this suffix itself, but does not extend a
        # supplied attention mask. Keep both lengths consistent for batch one.
        ids=inputs['input_ids']
        if ids[0,-1].item()!=29871:
            inputs['input_ids']=torch.cat([ids,ids.new_full((1,1),29871)],dim=1)
        inputs['attention_mask']=torch.ones_like(inputs['input_ids'])
        action=self.model.predict_action(**inputs,unnorm_key=self.key,do_sample=False)
        assert action.shape==(7,) and np.isfinite(action).all()
        env_action=np.concatenate([action[:3],Rotation.from_euler('xyz',action[3:6]).as_rotvec(),
                                   [1. if action[6]>.5 else -1.]]).astype(np.float32)
        return env_action[None]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--metadata',type=Path,required=True)
    args=p.parse_args()
    asyncio.run(serve(Policy(args.checkpoint,args.metadata),args.port))
