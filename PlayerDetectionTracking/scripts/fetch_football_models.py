"""Download Group A's detector weights, verifying SHA-256.

Files go to the data-drive weights folder (football_profiler.football_models.weights_dir);
nothing is written into the project. Already-present files with the right hash are kept.
Roboflow's football detector is downloaded because the YOLOv8x the pipeline used before (football_models.
PREVIOUS_PLAYER_WEIGHTS) is trained from it. The other groups' models (pitch keypoints, shirt-number reader, action spotter) are downloaded by the
main repository's copy of this script.

The football detector the pipeline loads is the YOLO26x this project trained
(scripts/training/train_football_detector.py, from Ultralytics' COCO weights). It is kept as a file of the
release DETECTOR_RELEASE of the project's repository. That repository is private, so the download needs a login: it is
made with the GitHub CLI (gh) when that is installed and signed in. Without it, download the
file from the release page in a browser, save it where the message says and run this again;
the file is then checked like the others.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\fetch_football_models.py
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from football_profiler import football_models as FM

# name: (source, url or Google Drive id, sha256)
WEIGHTS = {
    'football-player-detection.pt': ('gdrive', '17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q',
                                     '75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf'),
}
# The football detector trained by this project: repository, release tag, file name, sha256.
DETECTOR_RELEASE = ('havochadi/CVDL_FootballProfiler', 'detector-v4', 'best.pt',
                    'e002a9124e0cf6265884d6a222747ccfaf4e0a98d99d78a4a94edad20b3a3cf0')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(path: Path, source: str, where: str, digest: str):
    if path.is_file() and sha256(path) == digest:
        print(f'ok        {path.name}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'download  {path.name}', flush=True)
    if source == 'gdrive':
        import gdown
        gdown.download(id=where, output=str(path), quiet=True)
    else:
        urllib.request.urlretrieve(where, path)
    actual = sha256(path)
    if actual != digest:
        raise SystemExit(f'{path.name}: SHA-256 {actual} does not match the recorded {digest}')
    print(f'verified  {path.name}')


def fetch_release(path: Path, repo: str, tag: str, name: str, digest: str):
    """A file attached to a release of a GitHub repository, with the GitHub CLI when it is there."""
    if path.is_file() and sha256(path) == digest:
        print(f'ok        {path.name}')
        return
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'download  {path.name} (release {tag})', flush=True)
        try:
            if shutil.which('gh'):
                subprocess.run(['gh', 'release', 'download', tag, '--repo', repo, '--pattern', name,
                                '--output', str(path)], check=True)
            else:                                 # works only while the repository is public
                urllib.request.urlretrieve(f'https://github.com/{repo}/releases/download/{tag}/{name}', path)
        except (OSError, subprocess.CalledProcessError) as error:
            path.unlink(missing_ok=True)
            raise SystemExit(f'{path.name} could not be downloaded ({error}). Open '
                             f'https://github.com/{repo}/releases/tag/{tag} in a browser signed in to GitHub, '
                             f'download {name}, save it as {path} and run this again.')
    actual = sha256(path)
    if actual != digest:
        raise SystemExit(f'{path}: SHA-256 {actual} does not match the recorded {digest}')
    print(f'verified  {path.name}')


def main():
    weights = FM.weights_dir()
    for name, (source, where, digest) in WEIGHTS.items():
        fetch(weights / name, source, where, digest)
    fetch_release(weights / FM.PLAYER_WEIGHTS, *DETECTOR_RELEASE)
    print('The football detector is present:', FM.availability()['player_detector'])


if __name__ == '__main__':
    main()
