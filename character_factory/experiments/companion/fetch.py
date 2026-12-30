"""Pin only the weights used in the CUDA comparison. No user token required."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess

HERE = Path(__file__).resolve().parent
pins = [row for row in json.loads((HERE / 'cuda-model-pins.json').read_text())
        if not row['path'].startswith('taesd/')]
for name, sha in [
    ('config.json', '92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e'),
    ('diffusion_pytorch_model.safetensors', 'a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815'),
]:
    pins.append(dict(repo='stabilityai/sd-vae-ft-mse', revision='31f26fdeee1355a5c34592e401dd41e45d25a493',
                     repo_file=name, path='sd-vae/' + name, sha256=sha))
pins.append(dict(repo='yzd-v/DWPose', revision='1a7144101628d69ee7a3768d1ee3a094070dc388',
                 repo_file='dw-ll_ucoco_384.onnx', path='dwpose/dw-ll_ucoco_384.onnx',
                 sha256='724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843'))


def fetch(spec):
    target = Path('models') / spec['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    if not target.is_file():
        url = 'https://huggingface.co/{repo}/resolve/{revision}/{repo_file}'.format(**spec)
        subprocess.run(['curl', '-fsSL', '--retry', '4', '--retry-delay', '5', '--proto', '=https',
                        '--connect-timeout', '20', '--max-time', '1100', '-C', '-', '-o', str(part), url],
                       check=True)
    path = target if target.is_file() else part
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(2**22), b''):
            h.update(buf)
    if h.hexdigest() != spec['sha256']:
        raise ValueError(f"Different file {path} {h.hexdigest()}")
    if path == part:
        part.replace(target)
    print('Verified', target, flush=True)


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, pins))
    Path('verified.json').write_text(json.dumps(pins, indent=2) + '\n')
