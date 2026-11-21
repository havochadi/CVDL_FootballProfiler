"""Measure the detector on FOOTPASS footage: does it carry over to video it was not trained on?

For each analysed FOOTPASS validation half, every EVERY-th sampled frame is read from the full-HD
video and given to the detector as the detection pass gives it (1,280 pixels, confidence 0.1).
Reported per game and overall:

- people: the share of FOOTPASS's player boxes that have a detected player or goalkeeper box at
  IoU 0.5 or more, also by box height;
- ball: the share of frames on which a ball candidate is reported at confidence 0.1, 0.3 and 0.5.
  FOOTPASS has no ball boxes, so this is how often the detector reports a ball, not how often
  it is right.

Report: evidence/detector_footpass_<tag>.json.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\evaluate_detector_footpass.py [--tag pipeline] [--every 10]
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / 'scripts'))      # evaluate_identity_footpass.py
import evaluate_identity_footpass as EV  # noqa: E402  (also points the data folder at PitchProfile-eval)
import analyse_footpass as AF  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import match_analysis as MA  # noqa: E402
from football_profiler import storage as S  # noqa: E402

BALL_THRESHOLDS = (.1, .3, .5)


def measure_half(d, video, every, batch):
    """(one row per true player box: height, detected; per frame: the best ball confidence)."""
    from scipy.optimize import linear_sum_assignment
    meta = S.read_json(d / 'analysis.json')
    frames = pd.read_csv(d / 'raw_frames.csv.gz', usecols=['sample', 'source_frame']).sort_values('sample')
    source = frames.source_frame.astype(int).to_numpy()
    step = int(pd.Series(np.diff(source)).mode().iat[0])
    truth = EV.ground_truth(meta['footpass'])
    truth = {f: g[['roi_x', 'roi_y', 'roi_w', 'roi_h']].to_numpy(float) for f, g in truth[truth.roi_w.notna()].groupby('frame')}
    player = FM.player_detector()
    imgsz = meta['detection'].get('image_size', 1280)
    frames_in, stop = queue.Queue(maxsize=48), threading.Event()
    reader = threading.Thread(target=MA._reader, args=(video, int(source[0]), int(source[-1]) + 1, step * every, frames_in, stop),
                              daemon=True)
    reader.start()
    people_rows, ball_rows, chunk = [], [], []

    def flush():
        images = [frame for _, frame in chunk]
        found = player.predict(images, imgsz=imgsz, conf=MA.DETECTOR_CONF, iou=.5, half=True, verbose=False)
        for (index, _), r in zip(chunk, found):
            boxes = r.boxes.cpu().numpy()
            cls = boxes.cls.astype(int)
            own = boxes.conf[cls == FM.BALL]
            ball_rows.append(float(own.max()) if len(own) else 0.0)
            gt = truth.get(index)
            if gt is None:
                continue
            det = boxes.xyxy[np.isin(cls, (FM.GOALKEEPER, FM.PLAYER))]
            det = np.column_stack([det[:, 0], det[:, 1], det[:, 2] - det[:, 0], det[:, 3] - det[:, 1]]) if len(det) else np.zeros((0, 4))
            hit = np.zeros(len(gt), bool)
            if len(det):
                overlap = EV.iou_matrix(gt, det)
                rows, cols = linear_sum_assignment(-overlap)
                hit[rows[overlap[rows, cols] >= EV.IOU_MIN]] = True
            people_rows.extend((float(h), bool(ok)) for h, ok in zip(gt[:, 3], hit))
        chunk.clear()
    try:
        while (item := frames_in.get()) is not None:
            chunk.append(item)
            if len(chunk) >= batch:
                flush()
        if chunk:
            flush()
    finally:
        stop.set()
    return people_rows, ball_rows


def summarise(people, balls):
    p = pd.DataFrame(people, columns=['height', 'detected'])
    b = pd.Series(balls, dtype=float)
    out = {'frames': int(len(b)), 'true_player_boxes': int(len(p)),
           'players_detected': round(float(p.detected.mean()), 4) if len(p) else None, 'players_detected_by_box_height': {},
           'frames_with_a_ball_candidate': {}}
    for lo, hi, name in EV.HEIGHTS:
        q = p[(p.height >= lo) & (p.height < hi)]
        out['players_detected_by_box_height'][name] = round(float(q.detected.mean()), 4) if len(q) else None
    for th in BALL_THRESHOLDS:
        out['frames_with_a_ball_candidate'][f'{th:g}'] = round(float((b >= th).mean()), 4)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='VAL')
    p.add_argument('--every', type=int, default=10, help='use every N-th sampled frame')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--tag', default='pipeline')
    args = p.parse_args()
    videos = {v.stem: v for v in AF.videos(args.split)}
    games, started = {}, time.time()
    for d in sorted((S.DATA / 'datasets').glob(f'fp-{args.split.lower()}-*')):
        fp = (S.read_json(d / 'analysis.json', {}) or {}).get('footpass') or {}
        if fp.get('variant') or fp.get('game') not in videos:
            continue
        people, balls = measure_half(d, videos[fp['game']], args.every, args.batch)
        entry = games.setdefault(fp['game'], ([], []))
        entry[0].extend(people)
        entry[1].extend(balls)
        print(f'{d.name}: {len(balls)} frames, {(time.time() - started) / 60:.1f} min', flush=True)
    if not games:
        raise SystemExit('No analysed FOOTPASS halves: run scripts/evaluation/analyse_footpass.py first')
    report = {'created': S.now(), 'split': args.split, 'every_nth_sample': args.every,
              'detector': str(FM.player_weights()),
              'overall': summarise([r for g in games.values() for r in g[0]], [r for g in games.values() for r in g[1]]),
              'games': {name: summarise(*g) for name, g in games.items()}}
    S.write_json(S.EVIDENCE / f'detector_footpass_{args.tag}.json', report)
    for name, g in [('overall', report['overall']), *report['games'].items()]:
        print(name, g)


if __name__ == '__main__':
    main()
