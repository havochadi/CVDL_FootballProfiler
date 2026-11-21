"""Measure ball detection on SoccerNet tracking clips (true ball box in every frame it is visible).

SN-Tracking-2023 clips are 30-second 1080p broadcast excerpts; each has one ball tracklet
(gameinfo.ini: "ball;1"). Frames are taken every STEP frames and scaled to 720p by default, the
resolution of most of this project's footage. The ball candidates are the football detector's
own ball class, with the detection pass's settings. The detector is right on a frame when its
most confident ball lies within MATCH_PX (at 1080p) of the true ball centre, or inside the true
box grown by half its size. Reported per confidence threshold: the share of frames with a visible
ball where the top detection is right (recall), and the share of reported balls that are right
(precision); also recall by ball size, and the share of frames where any stored candidate is
right (the ball-path search chooses among up to STORED candidates per frame).

Report: evidence/ball_detection_<tag>.json.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\evaluate_ball_detection.py [--scale 0.6667] [--clips 10]
"""
from __future__ import annotations

import argparse
import configparser
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import match_analysis as MA  # noqa: E402
from football_profiler import soccernet as SN  # noqa: E402
from football_profiler import storage as S  # noqa: E402

STEP = 5
MATCH_PX = 15.0                    # at 1080p
STORED = 4                         # candidates the pipeline keeps per frame
THRESHOLDS = (.1, .2, .3, .4, .5, .6, .7)
SIZE_BINS = [(0, 10, 'under 10 px'), (10, 16, '10-16 px'), (16, 25, '16-25 px'), (25, 1e9, '25 px and over')]


def clips(z, split):
    return sorted({n.split('/')[1] for n in z.namelist() if n.count('/') >= 2 and n.split('/')[1].startswith('SNMOT-')})


def ball_truth(z, split, clip):
    """Frame -> true ball box (x, y, w, h at 1080p) for frames where the ball is annotated."""
    ini = configparser.ConfigParser()
    ini.read_string(z.read(f'{split}/{clip}/gameinfo.ini').decode())
    ids = [int(k.split('_')[1]) for k, v in ini['Sequence'].items()
           if k.startswith('trackletid_') and v.strip().lower().startswith('ball')]
    gt = pd.read_csv(z.open(f'{split}/{clip}/gt/gt.txt'), header=None).iloc[:, :6]
    gt.columns = ['frame', 'id', 'x', 'y', 'w', 'h']
    gt = gt[gt.id.isin(ids) & (gt.w > 0) & (gt.h > 0)]
    return {int(r.frame): (r.x, r.y, r.w, r.h) for r in gt.itertuples()}


def ball_candidates(images, imgsz):
    """Per image, the detector's most confident balls as an array of [cx, cy, conf] in pixels."""
    results = FM.player_detector().predict(images, imgsz=imgsz, conf=MA.DETECTOR_CONF, iou=.5, half=True, verbose=False)
    out = []
    for r in results:
        b = r.boxes.cpu().numpy()
        m = b.cls.astype(int) == FM.BALL
        c = np.column_stack([b.xywh[m][:, 0], b.xywh[m][:, 1], b.conf[m]])
        out.append(c[np.argsort(-c[:, 2])][:STORED])
    return out


def evaluate(args):
    import cv2
    z = zipfile.ZipFile(SN.root() / 'sn-tracking-2023' / f'{args.split}.zip')
    rows = []
    names = clips(z, args.split)[:args.clips]
    for k, clip in enumerate(names, 1):
        truth = ball_truth(z, args.split, clip)
        frames = [f for f in sorted({int(n.split('/')[-1][:6]) for n in z.namelist()
                                     if n.startswith(f'{args.split}/{clip}/img1/') and n.endswith('.jpg')}) if f % STEP == 0]
        for i in range(0, len(frames), args.batch):
            chunk = frames[i:i + args.batch]
            images = []
            for f in chunk:
                img = cv2.imdecode(np.frombuffer(z.read(f'{args.split}/{clip}/img1/{f:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR)
                if args.scale != 1:
                    img = cv2.resize(img, (round(img.shape[1] * args.scale), round(img.shape[0] * args.scale)),
                                     interpolation=cv2.INTER_AREA)
                images.append(img)
            for f, c in zip(chunk, ball_candidates(images, args.imgsz)):
                t = truth.get(f)
                row = {'clip': clip, 'frame': f, 'visible': t is not None, 'size': max(t[2], t[3]) if t else None,
                       'conf': float(c[:, 2].max()) if len(c) else 0.0, 'right': False, 'any_conf': 0.0}
                if t is not None and len(c):
                    dx, dy = c[:, 0] / args.scale - (t[0] + t[2] / 2), c[:, 1] / args.scale - (t[1] + t[3] / 2)
                    ok = (np.hypot(dx, dy) <= MATCH_PX) | ((np.abs(dx) <= t[2]) & (np.abs(dy) <= t[3]))
                    row['right'] = bool(ok[np.argmax(c[:, 2])])
                    row['any_conf'] = float(c[ok, 2].max()) if ok.any() else 0.0
                rows.append(row)
        print(f'[{k}/{len(names)}] {clip}', flush=True)
    return pd.DataFrame(rows)


def summarise(r):
    vis = r[r.visible]
    out = {'frames': int(len(r)), 'frames_with_visible_ball': int(len(vis)), 'by_threshold': []}
    for th in THRESHOLDS:
        reported = r[r.conf >= th]
        out['by_threshold'].append({
            'min_confidence': th,
            'recall': round(float((vis.right & (vis.conf >= th)).mean()), 3) if len(vis) else None,
            'precision': round(float(reported.right.mean()), 3) if len(reported) else None,
            'reported_share': round(float(len(reported) / max(len(r), 1)), 3),
            'recall_any_candidate': round(float((vis.any_conf >= th).mean()), 3) if len(vis) else None})
    th = .1
    out['recall_by_size_at_0.1'] = {name: round(float(((g.conf >= th) & g.right).mean()), 3) if len(g) else None
                                    for lo, hi, name in SIZE_BINS
                                    for g in [vis[(vis['size'] >= lo) & (vis['size'] < hi)]]}
    out['visible_frames_by_size'] = {name: int(((vis['size'] >= lo) & (vis['size'] < hi)).sum()) for lo, hi, name in SIZE_BINS}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='test')
    p.add_argument('--scale', type=float, default=720 / 1080, help='frame scale before detection (1 = 1080p)')
    p.add_argument('--imgsz', type=int, default=1280)
    p.add_argument('--clips', type=int, default=None)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--tag', default='pipeline')
    args = p.parse_args()
    r = evaluate(args)
    report = {'created': S.now(), 'detector': str(FM.player_weights()), 'scale': args.scale, 'imgsz': args.imgsz,
              'step': STEP, 'match_px_1080p': MATCH_PX, **summarise(r)}
    S.write_json(S.EVIDENCE / f'ball_detection_{args.tag}.json', report)
    print({k: v for k, v in report.items() if k != 'by_threshold'})
    for row in report['by_threshold']:
        print(row)


if __name__ == '__main__':
    main()
