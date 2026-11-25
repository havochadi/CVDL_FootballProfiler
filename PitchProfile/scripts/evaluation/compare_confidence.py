"""Why did the detector's mean confidence fall after retraining?

Reads the tracker output and the hand labels that evaluate_tracking_sn.py saved for the 49 SoccerNet test clips
(evidence/tracking-evaluation/<tag>/pitchprofile and .../gt) for the Roboflow baseline, the retrained YOLOv8x and
YOLO26x, and prints two tables:

1. every tracked person box: mean confidence, the confidence of boxes that match a hand label (IoU 0.5) and of boxes
   that do not, the share under 0.3 and over 0.8, and how many hand-labelled people were found;
2. the same person in the same frame, found by all three detectors: confidence, how well the box fits the label (IoU),
   and the confidence by the person's height.

Usage (from PitchProfile/):  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\compare_confidence.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import storage as S  # noqa: E402

EV = S.EVIDENCE / 'tracking-evaluation'
RUNS = {'Roboflow': 'current', 'YOLOv8x': 'det_yolov8x_football_pinned', 'YOLO26x': 'det_yolo26x'}


def iou(a, b):
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / np.clip((a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter, 1e-9, None)


def clips(tag):
    for path in sorted(glob.glob(str(EV / tag / 'pitchprofile' / 'SNMOT-*.txt'))):
        clip = os.path.basename(path)[:-4]
        det = np.loadtxt(path, delimiter=',', ndmin=2)                     # frame, id, x, y, w, h, confidence, ...
        gt = np.loadtxt(EV / tag / 'gt' / clip / 'gt' / 'gt.txt', delimiter=',', ndmin=2)
        yield clip, det, gt


def match(d, g):
    """Greedy, most confident box first: for each detection the index of its label (IoU >= 0.5) or -1."""
    m = iou(d[:, 2:6], g[:, 2:6]) if len(g) else np.zeros((len(d), 0))
    taken, out, fit = set(), np.full(len(d), -1), np.zeros(len(d))
    for i in np.argsort(-d[:, 6]):
        free = [j for j in np.argsort(-m[i]) if j not in taken] if m.shape[1] else []
        if free and m[i, free[0]] >= .5:
            taken.add(free[0])
            out[i], fit[i] = free[0], m[i, free[0]]
    return out, fit


def table_one():
    print('1. Every tracked person box on the 49 clips')
    print(f"{'detector':10} {'boxes':>8} {'mean conf':>10} {'matched':>8} {'unmatched':>10} {'<0.3':>6} {'>=0.8':>6} {'found':>7} {'precision':>10}")
    for name, tag in RUNS.items():
        allc, tp, fp, n_gt = [], [], [], 0
        for _, det, gt in clips(tag):
            for f in np.unique(np.concatenate([det[:, 0], gt[:, 0]])):
                d, g = det[det[:, 0] == f], gt[gt[:, 0] == f]
                n_gt += len(g)
                if not len(d):
                    continue
                hit, _ = match(d, g)
                allc.extend(d[:, 6])
                tp.extend(d[hit >= 0, 6])
                fp.extend(d[hit < 0, 6])
        a = np.array(allc)
        print(f'{name:10} {len(a):8d} {a.mean():10.3f} {np.mean(tp):8.3f} {np.mean(fp):10.3f} {(a < .3).mean():6.1%} {(a >= .8).mean():6.1%} '
              f'{len(tp) / n_gt:7.1%} {len(tp) / len(a):10.1%}')


def table_two():
    data = {}
    for name, tag in RUNS.items():
        out = {}
        for clip, det, gt in clips(tag):
            for f in np.unique(gt[:, 0]):
                d, g = det[det[:, 0] == f], gt[gt[:, 0] == f]
                if not len(d):
                    continue
                hit, fit = match(d, g)
                for i in np.where(hit >= 0)[0]:
                    out[(clip, int(f), int(g[hit[i], 1]))] = (d[i, 6], fit[i], g[hit[i], 5])
        data[name] = out
    common = set.intersection(*(set(v) for v in data.values()))
    print(f'\n2. The same {len(common):,} people, found by all three detectors')
    print(f"{'':10} {'mean conf':>10} {'median':>7} {'mean IoU with the label':>24} {'corr(conf, IoU)':>16}")
    for name, v in data.items():
        c = np.array([v[k][0] for k in common])
        u = np.array([v[k][1] for k in common])
        print(f'{name:10} {c.mean():10.3f} {np.median(c):7.3f} {u.mean():24.3f} {np.corrcoef(c, u)[0, 1]:16.2f}')
    heights = np.array([data['Roboflow'][k][2] for k in common])
    print('\n   mean confidence by the person\'s height (pixels, 720p)')
    print(f"   {'height':>10} {'people':>8} " + ' '.join(f'{n:>9}' for n in data))
    for lo, hi in ((0, 60), (60, 100), (100, 160), (160, 1e9)):
        sel = [k for k, h in zip(common, heights) if lo <= h < hi]
        print(f'   {lo:>4}-{min(hi, 999):<5} {len(sel):8d} ' + ' '.join(f'{np.mean([data[n][k][0] for k in sel]):9.3f}' for n in data))


if __name__ == '__main__':
    table_one()
    table_two()
