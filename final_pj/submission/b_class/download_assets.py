"""Download official Base, tokenizer or Bridge TFDS directly, with proxy bypass."""
import argparse,concurrent.futures,hashlib,json,os,re,urllib.request
from pathlib import Path
for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:os.environ.pop(key,None)
os.environ.update(NO_PROXY='*',no_proxy='*',HF_HUB_DISABLE_XET='1')
root=Path(os.environ['ML_WORKSPACE'])
p=argparse.ArgumentParser();p.add_argument('resource',choices=['base','tokenizer','data']);args=p.parse_args()
if args.resource in ['base','tokenizer']:
    from huggingface_hub import snapshot_download
    if args.resource=='base':
        dest=root/'checkpoints/pi0-official-intact-init'
        snapshot_download('lerobot/pi0_old',revision='8f50aacbe079a026391616cf22453de528f2a873',local_dir=dest,allow_patterns=['model.safetensors','config.json','README.md'])
        h=hashlib.sha256()
        with (dest/'model.safetensors').open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        assert h.hexdigest()=='229db1ecbab7025e02a6bc7e251dce6ca2a8102351b78ada462d2a5a46440b72'
    else:
        # Official Google repository requires its normal access agreement/token.
        # No base VLM weights are needed; only the tokenizer files.
        meta=json.loads((Path(__file__).resolve().parent/'provenance/tokenizer.json').read_text())
        snapshot_download('google/paligemma-3b-pt-224',revision=meta['official_revision'],local_dir=root/'checkpoints/paligemma-tokenizer',allow_patterns=['tokenizer*','special_tokens_map.json','added_tokens.json'])
else:
    import subprocess
    base='https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/1.0.0/'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(base,timeout=60) as r:index=r.read().decode()
    names=sorted({n for n in re.findall(r'href="([^"]+)"',index) if '/' not in n and not n.startswith('?')})
    dest=root/'data/bridge_raw/bridge_dataset/1.0.0';dest.mkdir(parents=True,exist_ok=True)
    def download(name):
        path=dest/name
        if path.exists():return
        temp=path.with_name(path.name+'.partial')
        subprocess.run(['curl','--noproxy','*','-fL','--retry','10','-C','-','-o',str(temp),base+name],check=True)
        temp.rename(path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(download,names))
