"""Accelerated download of the exact original pins; no model/version substitutions."""
import os
os.environ['HF_XET_HIGH_PERFORMANCE']='1'
os.environ['HF_XET_CHUNK_CACHE_SIZE_BYTES']='0'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['HF_HUB_CACHE']='/workspace/companion/hf-cache'
os.environ['HF_XET_CACHE']='/workspace/companion/xet-cache'
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import time
from huggingface_hub import hf_hub_download

TASK=Path('/workspace/companion')
MODELS=TASK/'runtime/models'
MODELS.mkdir(parents=True,exist_ok=True)
transfer_lock=(TASK/'model-download.lock').open('a')
fcntl.flock(transfer_lock,fcntl.LOCK_EX)
manifest=json.loads((TASK/'runtime-src/locks/models.lock.json').read_text())
sys.path.insert(0,str(TASK/'runtime-src/scripts'))
from model_profiles import selected_models
selected=selected_models(manifest,'character-fl2va')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def one(spec):
    target=MODELS/spec['path']
    started=time.time()
    if target.exists():
        if target.stat().st_size!=spec['bytes'] or digest(target)!=spec['sha256']:
            raise RuntimeError('Existing complete model differs from original pin')
    else:
        print('TRANSFER',spec['path'],flush=True)
        path=hf_hub_download(manifest['repo'],spec['path'],revision=manifest['revision'],
            local_dir=str(MODELS),token=False)
        target=Path(path)
        if target.stat().st_size!=spec['bytes'] or digest(target)!=spec['sha256']:
            raise RuntimeError('Downloaded model failed original SHA256 pin')
    print('VERIFIED',spec['path'],spec['bytes'],flush=True)
    return {**spec,'seconds':time.time()-started}


with ThreadPoolExecutor(max_workers=3) as pool:
    files=list(pool.map(one,selected))
receipt={'schema':'h3-parallel-transfer/1','profile':'character-fl2va','method':'hf_hub_download with public access and Xet;original model revision and hashes preserved',
    'repo':manifest['repo'],'revision':manifest['revision'],'verified_files':files,
    'total_bytes':sum(s['bytes'] for s in files),'verified_epoch':time.time()}
(TASK/'parallel-download-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('ALL_MODELS_VERIFIED',receipt['total_bytes'],flush=True)
