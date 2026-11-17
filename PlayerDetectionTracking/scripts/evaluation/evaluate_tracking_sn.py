"""Score the pipeline's detector and tracker on SoccerNet tracking clips (HOTA, CLEAR, Identity).

SN-Tracking-2023 test clips are 30-second 1080p broadcast excerpts in which every player,
goalkeeper and referee was boxed and given one identity by SoccerNet's annotators. Each clip goes
through the detection pass's own steps (football_profiler.match_analysis): the camera-cut
detector, the football detector with the pass's settings, and the tracker, reset at a detected
cut. Frames are sampled as the pipeline samples 25 fps video (12.5 per second) and scaled to 720p
by default, the resolution of most of this project's footage.

Tracklets are scored as they leave the tracker. Segment joining (match_events.stitch) needs pitch
positions and teams and is not applied, so the identity scores are a floor for the pipeline's
segments. The ground truth is every annotated tracklet except the ball, on the sampled frames.
The detector's own boxes are scored too (a true box counts as found at IoU 0.5).

Files in MOT format and TrackEval's own output: evidence/tracking-evaluation/<tag>/.
Summary: evidence/tracking_sn_<tag>.json.

Usage (from PitchProfile/; needs requirements-tracking-eval.txt):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\evaluate_tracking_sn.py [--tag pipeline] [--clips 5]
"""
from __future__ import annotations

import argparse
import configparser
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_tracking as ET  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import match_analysis as MA  # noqa: E402
from football_profiler import soccernet as SN  # noqa: E402
from football_profiler import storage as S  # noqa: E402

FPS = 25.0
STEP = 2                           # every second frame, as the detection pass samples 25 fps video
TRACKER_NAME = 'pitchprofile'
DETECTOR_THRESHOLDS = (.1, .25, .5)


def clips(z, split):
    return sorted({n.split('/')[1] for n in z.namelist() if n.count('/') >= 2 and n.split('/')[1].startswith('SNMOT-')})


def person_truth(z, split, clip):
    """True boxes (frame, id, x, y, w, h at 1080p) of every annotated tracklet except the ball."""
    ini = configparser.ConfigParser()
    ini.read_string(z.read(f'{split}/{clip}/gameinfo.ini').decode())
    ball = [int(k.split('_')[1]) for k, v in ini['Sequence'].items()
            if k.startswith('trackletid_') and v.strip().lower().startswith('ball')]
    gt = pd.read_csv(z.open(f'{split}/{clip}/gt/gt.txt'), header=None).iloc[:, :6]
    gt.columns = ['frame', 'id', 'x', 'y', 'w', 'h']
    return gt[~gt.id.isin(ball) & (gt.w > 0) & (gt.h > 0)]


def iou_matrix(a, b):
    """IoU of boxes a (n, 4) against b (m, 4), both x1, y1, x2, y2."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return w * h / (area(a)[:, None] + area(b)[None] - w * h + 1e-9)


def track_clip(z, split, clip, sampled, args):
    """The detection pass's cut detection, detection and tracking on one clip's sampled frames.

    Returns (rows of (sample, tracklet, class, confidence, x, y, w, h) in the scaled picture,
    cuts detected inside the clip, {frame: the detector's boxes at 1080p as x1, y1, x2, y2, conf, class}).
    """
    import cv2
    worker = MA._TrackWorker(FPS / STEP, None)               # used directly, not as a thread
    is_cut, shot, detections = MA.CutDetector(), 0, {}
    for base in range(0, len(sampled), args.batch):
        chunk = []
        for f in sampled[base:base + args.batch]:
            img = cv2.imdecode(np.frombuffer(z.read(f'{split}/{clip}/img1/{f:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR)
            if args.scale != 1:
                img = cv2.resize(img, (round(img.shape[1] * args.scale), round(img.shape[0] * args.scale)),
                                 interpolation=cv2.INTER_AREA)
            chunk.append((f, img))
        images = [img for _, img in chunk]
        new_shot, shot_ids = [], []
        for i, img in enumerate(images):
            cut = is_cut(img)
            shot += cut
            new_shot.append(cut or base + i == 0)
            shot_ids.append(shot)
        results = FM.player_detector().predict(images, imgsz=args.imgsz, conf=MA.DETECTOR_CONF, iou=.5, half=True,
                                               verbose=False)
        boxes = [r.boxes.cpu().numpy() for r in results]
        for (f, _), b in zip(chunk, boxes):
            data = np.array(b.data, float)
            data[:, :4] /= args.scale
            detections[f] = data[np.isin(data[:, 5].astype(int), FM.PEOPLE)]
        worker._process(base, chunk, new_shot, shot_ids, boxes)
    return worker.people, shot, detections


def detector_counts(truth, detections):
    """{confidence threshold: [true boxes found, true boxes, reported boxes]} over a clip's frames."""
    from scipy.optimize import linear_sum_assignment
    counts = {th: [0, 0, 0] for th in DETECTOR_THRESHOLDS}
    by_frame = {f: g[['x', 'y', 'w', 'h']].to_numpy(float) for f, g in truth.groupby('frame')}
    for f, data in detections.items():
        gt = by_frame.get(f, np.zeros((0, 4)))
        gt = np.column_stack([gt[:, 0], gt[:, 1], gt[:, 0] + gt[:, 2], gt[:, 1] + gt[:, 3]])
        for th in DETECTOR_THRESHOLDS:
            det = data[data[:, 4] >= th]
            hits = 0
            if len(gt) and len(det):
                overlap = iou_matrix(gt, det[:, :4])
                rows, cols = linear_sum_assignment(-overlap)
                hits = int((overlap[rows, cols] >= .5).sum())
            for i, value in enumerate((hits, len(gt), len(det))):
                counts[th][i] += value
    return counts


def write_mot(base, clip, sampled, truth, people, scale, hz):
    """Ground truth and predictions of one clip in MOT format, frames numbered by sample."""
    number = {f: i + 1 for i, f in enumerate(sampled)}
    gt = truth[truth.frame.isin(number)]
    seq = base / 'gt' / clip
    (seq / 'gt').mkdir(parents=True, exist_ok=True)
    (seq / 'seqinfo.ini').write_text(f'[Sequence]\nname={clip}\nimDir=img1\nframeRate={hz:g}\nseqLength={len(sampled)}\n'
                                     'imWidth=1920\nimHeight=1080\nimExt=.jpg\n')
    (seq / 'gt' / 'gt.txt').write_text(''.join(
        f'{number[r.frame]},{r.id},{r.x},{r.y},{r.w},{r.h},1,-1,-1,-1\n' for r in gt.itertuples()))
    ids = {}
    (base / TRACKER_NAME).mkdir(parents=True, exist_ok=True)
    (base / TRACKER_NAME / f'{clip}.txt').write_text(''.join(
        f'{sample + 1},{ids.setdefault(key, len(ids) + 1)},{x / scale:.2f},{y / scale:.2f},{w / scale:.2f},{h / scale:.2f},'
        f'{conf:.4f},-1,-1,-1\n' for sample, key, _, conf, x, y, w, h in people))
    return gt, len(ids)


def summary(report):
    r = report['results']['MotChallenge2DBox'][TRACKER_NAME]['COMBINED_SEQ']['pedestrian']
    mean = lambda v: round(float(np.mean(v)) * 100, 1)
    pct = lambda v: round(float(v) * 100, 1)
    hota, clear, identity = r['HOTA'], r['CLEAR'], r['Identity']
    return {'HOTA': mean(hota['HOTA']), 'DetA': mean(hota['DetA']), 'AssA': mean(hota['AssA']),
            'DetRe': mean(hota['DetRe']), 'DetPr': mean(hota['DetPr']), 'AssRe': mean(hota['AssRe']),
            'AssPr': mean(hota['AssPr']), 'LocA': mean(hota['LocA']),
            'MOTA': pct(clear['MOTA']), 'recall': pct(clear['CLR_Re']), 'precision': pct(clear['CLR_Pr']),
            'identity_switches': int(clear['IDSW']), 'fragmentations': int(clear['Frag']),
            'mostly_tracked': int(clear['MT']), 'mostly_lost': int(clear['ML']),
            'IDF1': pct(identity['IDF1']), 'IDR': pct(identity['IDR']), 'IDP': pct(identity['IDP'])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='test')
    p.add_argument('--scale', type=float, default=720 / 1080, help='frame scale before detection (1 = 1080p)')
    p.add_argument('--imgsz', type=int, default=1280)
    p.add_argument('--clips', type=int, default=None)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--tag', default='pipeline')
    args = p.parse_args()
    z = zipfile.ZipFile(SN.root() / 'sn-tracking-2023' / f'{args.split}.zip')
    base = S.EVIDENCE / 'tracking-evaluation' / args.tag
    names = clips(z, args.split)[:args.clips]
    totals, started = {'true_boxes': 0, 'true_identities': 0, 'tracklets': 0, 'cuts_detected': 0, 'frames': 0}, time.time()
    found = {th: [0, 0, 0] for th in DETECTOR_THRESHOLDS}
    for k, clip in enumerate(names, 1):
        frames = sorted(int(n.split('/')[-1][:6]) for n in z.namelist()
                        if n.startswith(f'{args.split}/{clip}/img1/') and n.endswith('.jpg'))
        sampled = frames[::STEP]
        people, cuts, detections = track_clip(z, args.split, clip, sampled, args)
        truth, tracklets = write_mot(base, clip, sampled, person_truth(z, args.split, clip), people, args.scale, FPS / STEP)
        for th, counts in detector_counts(truth, detections).items():
            found[th] = [a + b for a, b in zip(found[th], counts)]
        for key, value in (('true_boxes', len(truth)), ('true_identities', truth.id.nunique()), ('tracklets', tracklets),
                           ('cuts_detected', cuts), ('frames', len(sampled))):
            totals[key] += int(value)
        print(f'[{k}/{len(names)}] {clip}: {tracklets} tracklets for {truth.id.nunique()} people, {cuts} cuts', flush=True)
    report = ET.evaluate(base / 'gt', base / TRACKER_NAME, base / 'trackeval', names)
    detector = {f'{th:g}': {'recall': round(hits / max(true, 1) * 100, 1), 'precision': round(hits / max(reported, 1) * 100, 1)}
                for th, (hits, true, reported) in found.items()}
    out = {'created': S.now(), 'split': args.split, 'clips': len(names), 'sample_hz': FPS / STEP, 'scale': args.scale,
           'imgsz': args.imgsz, 'detector': str(FM.player_weights()), 'tracker_config': MA.TRACKER_CONFIG,
           'detector_confidence': MA.DETECTOR_CONF, 'wall_minutes': round((time.time() - started) / 60, 1),
           **totals, 'scores': summary(report), 'detector_boxes_by_confidence': detector,
           'note': 'Tracklets as they leave the tracker, before segment joining. Ground truth: every annotated '
                   'tracklet except the ball, on the sampled frames.'}
    S.write_json(S.EVIDENCE / f'tracking_sn_{args.tag}.json', out)
    print(out)


if __name__ == '__main__':
    main()
