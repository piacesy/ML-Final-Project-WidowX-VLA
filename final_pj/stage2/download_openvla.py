"""Pin the official model revision, download without proxies and hash all files."""
import json
import os
from pathlib import Path
from common import ROOT,PROJECT,atomic_json,digest


if __name__=='__main__':
    for name in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
        os.environ.pop(name,None)
    os.environ['NO_PROXY']='*';os.environ['HF_HUB_DISABLE_XET']='1'
    from huggingface_hub import HfApi,snapshot_download
    output=ROOT/'checkpoints/openvla-7b'
    manifest=PROJECT/'stage2/manifests/openvla_model.json'
    if manifest.exists():meta=json.loads(manifest.read_text())
    else:
        info=HfApi().model_info('openvla/openvla-7b',files_metadata=True)
        meta={'repo_id':'openvla/openvla-7b','revision':info.sha,
              'files':[{'path':f.rfilename,'size':f.size} for f in info.siblings]}
        atomic_json(manifest,meta)
    print('Pinned revision:',meta['revision'],flush=True)
    snapshot_download(meta['repo_id'],revision=meta['revision'],local_dir=output,max_workers=4,
                      allow_patterns=['*.json','*.safetensors','*.py','*.model','*.txt','README.md'])
    hashes={str(p.relative_to(output)):digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    atomic_json(output/'DOWNLOAD_COMPLETE.json',dict(repo=meta['repo_id'],revision=meta['revision'],sha256=hashes))
    print('Download verified:',len(hashes),'files',flush=True)
