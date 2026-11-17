"""Detector training images from SoccerNet tracking clips: ball, goalkeepers, players and referees.

SN-Tracking-2023 train clips (1080p) have every person and the ball boxed by hand, and
gameinfo.ini names each tracklet's kind. Every STEP-th frame is written with YOLO labels in the
football detector's classes (football_models: 0 ball, 1 goalkeeper, 2 player, 3 referee). People
of any other kind are left unlabelled, as the detector should not report them.

About half of the frames are scaled to 720p, the resolution of most of this project's footage;
the others stay 1080p, as FOOTPASS and the HQ broadcasts are and reach the detector resized. An
earlier ball detector trained on 720p frames alone did not carry over to 1080p footage.
VAL_CLIPS clips are held out for choosing the checkpoint; the test clips stay untouched for
scripts/evaluation/evaluate_ball_detection.py and scripts/evaluation/evaluate_tracking_sn.py.

Output: SoccerNet/sn-tracking-2023/yolo_detector/{images,labels}/{train,val} and data.yaml.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\training\\prepare_detector_training.py
"""
from __future__ import annotations

import configparser
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import soccernet as SN  # noqa: E402

STEP = 4
SCALE = 720 / 1080
SCALED_SHARE = .5
VAL_CLIPS = 5
WIDTH, HEIGHT = 1920, 1080
KINDS = (('ball', FM.BALL), ('goalkeeper', FM.GOALKEEPER), ('player', FM.PLAYER), ('referee', FM.REFEREE))
NAMES = {FM.BALL: 'ball', FM.GOALKEEPER: 'goalkeeper', FM.PLAYER: 'player', FM.REFEREE: 'referee'}


def clips(z):
    return sorted({n.split('/')[1] for n in z.namelist() if n.count('/') >= 2 and n.split('/')[1].startswith('SNMOT-')})


def labels(z, clip):
    """Frame -> YOLO label lines of the clip's balls, goalkeepers, players and referees."""
    ini = configparser.ConfigParser()
    ini.read_string(z.read(f'train/{clip}/gameinfo.ini').decode())
    kind = {}
    for key, value in ini['Sequence'].items():
        if key.startswith('trackletid_'):
            name = value.split(';')[0].strip().lower()
            kind[int(key.split('_')[1])] = next((c for prefix, c in KINDS if name.startswith(prefix)), None)
    gt = pd.read_csv(z.open(f'train/{clip}/gt/gt.txt'), header=None).iloc[:, :6]
    gt.columns = ['frame', 'id', 'x', 'y', 'w', 'h']
    out = {}
    for r in gt.itertuples():
        c = kind.get(int(r.id))
        left, top = max(0.0, r.x), max(0.0, r.y)
        right, bottom = min(WIDTH, r.x + r.w), min(HEIGHT, r.y + r.h)
        if c is None or right <= left or bottom <= top:
            continue
        out.setdefault(int(r.frame), []).append(
            f'{c} {(left + right) / 2 / WIDTH:.6f} {(top + bottom) / 2 / HEIGHT:.6f} '
            f'{(right - left) / WIDTH:.6f} {(bottom - top) / HEIGHT:.6f}')
    return out


def main():
    import cv2
    rng = random.Random(0)
    root = SN.root() / 'sn-tracking-2023'
    out = root / 'yolo_detector'
    z = zipfile.ZipFile(root / 'train.zip')
    names = clips(z)
    val = set(rng.sample(names, VAL_CLIPS))
    counts = {'train': 0, 'val': 0, 'scaled_to_720p': 0, 'boxes': 0}
    for k, clip in enumerate(names, 1):
        split = 'val' if clip in val else 'train'
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
        truth = labels(z, clip)
        frames = sorted(int(n.split('/')[-1][:6]) for n in z.namelist()
                        if n.startswith(f'train/{clip}/img1/') and n.endswith('.jpg'))
        for f in frames[::STEP]:
            stem = f'{clip}_{f:06d}'
            data = z.read(f'train/{clip}/img1/{f:06d}.jpg')
            scaled = rng.random() < SCALED_SHARE
            if scaled:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                img = cv2.resize(img, (round(img.shape[1] * SCALE), round(img.shape[0] * SCALE)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / 'images' / split / f'{stem}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                (out / 'images' / split / f'{stem}.jpg').write_bytes(data)
            lines = truth.get(f, [])
            (out / 'labels' / split / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
            counts[split] += 1
            counts['scaled_to_720p'] += scaled
            counts['boxes'] += len(lines)
        print(f'[{k}/{len(names)}] {clip} ({split})', flush=True)
    (out / 'data.yaml').write_text(f'path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n'
                                   + ''.join(f'  {c}: {NAMES[c]}\n' for c in sorted(NAMES)))
    print(counts)


if __name__ == '__main__':
    main()
