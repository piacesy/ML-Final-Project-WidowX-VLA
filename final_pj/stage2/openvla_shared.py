"""Pinned OpenVLA processor and official action-token supervision on shared starts."""
import json
import numpy as np
import torch
from PIL import Image
from common import ROOT,digest
from shared_bridge import SharedBridge
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticProcessor,PrismaticImageProcessor
from transformers import LlamaTokenizerFast
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.util.data_utils import PaddedCollatorForActionPrediction

BASE=ROOT/'checkpoints/openvla-7b'
DATA=ROOT/'data/bridge_shared_stage2'


def load_processor():
    return PrismaticProcessor(PrismaticImageProcessor.from_pretrained(str(BASE),local_files_only=True),
                              LlamaTokenizerFast.from_pretrained(str(BASE),local_files_only=True))


def load_base(device, weights=BASE):
    processor=load_processor()
    model=OpenVLAForActionPrediction.from_pretrained(str(weights),torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,attn_implementation='eager',local_files_only=True).to(device)
    return model,processor


def action_statistics():
    stats=json.loads((DATA/'bridge_statistics.json').read_text())['action']
    return dict(q01=stats['p01'],q99=stats['p99'],mask=[True]*6+[False])


class TokenizedBridge(torch.utils.data.IterableDataset):
    def __init__(self,processor,start_index=0,exclude_first_frame_loss=False):
        self.source=SharedBridge(DATA)
        self.source.start_index=start_index
        self.processor=processor
        self.action_tokenizer=ActionTokenizer(processor.tokenizer)
        self.keep=None
        if exclude_first_frame_loss:
            assert digest(DATA/'indices.json')==self.source.manifest['index_sha256']
            indices=json.loads((DATA/'indices.json').read_text())
            assert len(indices)==self.source.manifest['samples']
            self.keep=np.array([r['timestep']!=0 for r in indices],dtype=bool)

    def __iter__(self):
        for row in self.source:
            action=row['action'][0,0]
            assert row['action_pad_mask'][0,0].all()
            lang=row['task']['language_instruction'].decode().lower()
            prompt=PurePromptBuilder('openvla')
            prompt.add_turn('human',f'What action should the robot take to {lang}?')
            prompt.add_turn('gpt',self.action_tokenizer(action))
            ids=torch.tensor(self.processor.tokenizer(prompt.get_prompt(),add_special_tokens=True).input_ids)
            labels=ids.clone();labels[:-8]=-100
            # Official RLDSBatchTransform supervises seven action tokens and EOS.
            assert (labels!=-100).sum()==8
            assert ((labels[-8:-1]>self.action_tokenizer.action_token_begin_idx)&
                    (labels[-8:-1]<self.processor.tokenizer.vocab_size)).all()
            image=Image.fromarray(row['observation']['image_primary'][0])
            result=dict(input_ids=ids,labels=labels,pixel_values=self.processor.image_processor.apply_transform(image),
                        dataset_name=b'bridge_shared',shared_index=row['shared_index'])
            if self.keep is not None:result['loss_keep']=bool(self.keep[row['shared_index']])
            yield result


def make_collator(processor):
    official=PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                                              processor.tokenizer.pad_token_id,padding_side='right')
    def collate(rows):
        result=official(rows)
        result['shared_indices']=torch.tensor([r['shared_index'] for r in rows])
        if 'loss_keep' in rows[0]:result['loss_keep']=torch.tensor([r['loss_keep'] for r in rows],dtype=torch.bool)
        return result
    return collate
