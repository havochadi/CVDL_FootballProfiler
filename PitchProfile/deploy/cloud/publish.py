"""Publish the in-browser pipeline to a static Hugging Face Space (free hosting).

A static Space (free for every account): the page, the pipeline's four INT8 ONNX models and ONNX
Runtime Web, which runs them in the visitor's browser. The same folder can be served by any static host
(Vercel, Netlify, GitHub Pages) that can send the two cross-origin headers in README.md.
Needs a Hugging Face login with write access (`hf auth login`), npm (to fetch onnxruntime-web)
and the exported models (deploy/export_models.py, deploy/export_pipeline_models.py).

  python deploy/cloud/publish.py --space <user>/pitchprofile-football-detector
  python deploy/cloud/publish.py --space <user>/pitchprofile-football-detector --private
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from export_models import INT8_NAME  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402


ORT_WEB = '1.31.1'
MODELS = {INT8_NAME: 'python deploy/export_models.py --only int8',
          'pitch_hrnet_960x540_int8.onnx': 'python deploy/export_pipeline_models.py --only pitch',
          'identity_vitb16_int8.onnx': 'python deploy/export_pipeline_models.py --only identity',
          'legibility_resnet34_int8.onnx': 'python deploy/export_pipeline_models.py --only legibility'}
ORT_FILES = ('ort.wasm.min.js', 'ort-wasm-simd-threaded.wasm', 'ort-wasm-simd-threaded.mjs')


def onnxruntime_web(target: Path):
    """The WebAssembly build of ONNX Runtime Web, from its npm package."""
    import subprocess
    import tarfile
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['npm', 'pack', f'onnxruntime-web@{ORT_WEB}', '--silent'], cwd=tmp, check=True,
                       shell=sys.platform == 'win32')
        with tarfile.open(next(Path(tmp).glob('onnxruntime-web-*.tgz'))) as tar:
            for name in ORT_FILES:
                member = tar.getmember(f'package/dist/{name}')
                (target / name).write_bytes(tar.extractfile(member).read())


def stage(target: Path):
    for name in ('index.html', 'style.css', 'app.js', 'detector.js', 'README.md'):
        shutil.copy2(HERE / name, target / name)
    shutil.copytree(HERE / 'pipeline', target / 'pipeline')
    shutil.copytree(HERE / 'examples', target / 'examples')
    (target / 'ort').mkdir()
    onnxruntime_web(target / 'ort')
    for name, how in MODELS.items():
        model = FM.weights_dir() / 'deploy' / name
        if not model.exists():
            raise SystemExit(f'Missing {model}; run {how}')
        shutil.copy2(model, target / name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--space', required=True, help='<user or org>/<space name>')
    p.add_argument('--private', action='store_true')
    p.add_argument('--stage-only', type=Path, help='write the Space files here and stop')
    a = p.parse_args()
    if a.stage_only:
        a.stage_only.mkdir(parents=True, exist_ok=True)
        stage(a.stage_only)
        print('staged in', a.stage_only)
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.space, repo_type='space', space_sdk='static', private=a.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(repo_id=a.space, repo_type='space', folder_path=tmp,
                          commit_message='Publish the PitchProfile football detector demo')
    print(f'https://huggingface.co/spaces/{a.space}')


if __name__ == '__main__':
    main()
