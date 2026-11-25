"""Score several trackers on the same detector boxes of the 49 SoccerNet tracking test clips.

Every tracker receives the saved boxes of the YOLO26x detector (evidence/tracking-evaluation/detections-*, made by
evaluate_tracking_sn.py), the same camera-cut resets (the pipeline's own cut detector) and is scored by TrackEval against
the hand labels in the same way, so only the tracker differs. Tracklets are scored as they leave the tracker, before
segment joining, like E10 to E13.

Trackers (Ultralytics 8.4 implementations, one settings file: config/botsort_match.yaml):
  BoT-SORT, optical-flow camera motion   the pipeline's tracker
  BoT-SORT, ORB camera motion            the other camera-motion method BoT-SORT offers
  BoT-SORT, no camera motion             Kalman + IoU matching with nothing to cancel camera pans
  ByteTrack                              Kalman + IoU matching in two stages (high then low scores), no camera motion
  SORT-style, one stage                  ByteTrack with its second stage off: Kalman + IoU matching, one pass

The appearance-based trackers (DeepSORT, StrongSORT, OC-SORT with re-identification and so on) are not scored here:
they need an appearance model on every box, which this pipeline does not run in the tracker.

Usage (from PitchProfile/; needs requirements-tracking-eval.txt and the Ultralytics 8.4 environment):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\compare_trackers.py [--clips 5]
Writes evidence/tracker_comparison.json and the TrackEval files in evidence/tracking-evaluation/compare_*/.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_tracking as ET  # noqa: E402
import evaluate_tracking_sn as SNE  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import match_analysis as MA  # noqa: E402
from football_profiler import soccernet as SN  # noqa: E402
from football_profiler import storage as S  # noqa: E402

DETECTIONS = 'detections-test-0.667-1280-step2-yolo26x-weights'
SAMPLE_HZ = SNE.FPS / SNE.STEP


def byte_tracker(second_stage=True):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    cfg = IterableSimpleNamespace(**YAML.load(S.ROOT / 'config' / MA.TRACKER_CONFIG))
    cfg.track_buffer = int(SAMPLE_HZ / 30.0 * cfg.track_buffer)           # about one second of memory, as in MA._tracker
    if not second_stage:
        cfg.track_low_thresh = cfg.track_high_thresh                       # no boxes are left for the second pass
    return BYTETracker(args=cfg)


TRACKERS = {
    'BoT-SORT, optical-flow camera motion': lambda: MA._tracker(SAMPLE_HZ),
    'BoT-SORT, ORB camera motion': lambda: MA._tracker(SAMPLE_HZ, {'gmc_method': 'orb'}),
    'BoT-SORT, no camera motion': lambda: MA._tracker(SAMPLE_HZ, {'gmc_method': 'none'}),
    'ByteTrack': lambda: byte_tracker(True),
    'SORT-style, one stage': lambda: byte_tracker(False),
}


def slug(name):
    return 'compare_' + ''.join(c.lower() if c.isalnum() else '_' for c in name).strip('_')


def track_clip(z, clip, sampled, cache, args, trackers):
    """Run every tracker over one clip: {tracker name: (rows, seconds spent in the tracker)}."""
    import cv2
    from ultralytics.engine.results import Boxes
    is_cut = MA.CutDetector()
    rows = {name: [] for name in trackers}
    spent = {name: 0.0 for name in trackers}
    boxes_of = {}
    frames, data = cache['frame'], cache['data']
    for f in np.unique(frames):
        boxes_of[int(f)] = data[frames == f]
    shot = 0
    for index, f in enumerate(sampled):
        img = cv2.imdecode(np.frombuffer(z.read(f'{args.split}/{clip}/img1/{f:06d}.jpg'), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (round(img.shape[1] * args.scale), round(img.shape[0] * args.scale)), interpolation=cv2.INTER_AREA)
        cut = is_cut(img)
        shot += cut
        d = boxes_of.get(int(f), np.zeros((0, 6), np.float32))
        d = d[(d[:, 4] >= MA.DETECTOR_CONF) & np.isin(d[:, 5].astype(int), FM.PEOPLE)]
        boxes = Boxes(np.asarray(d, np.float32), img.shape[:2])
        for name, tracker in trackers.items():
            if cut or index == 0:
                tracker.reset()
            started = time.perf_counter()
            tracks = tracker.update(boxes, img) if len(d) else np.zeros((0, 8), np.float32)
            spent[name] += time.perf_counter() - started
            for x1, y1, x2, y2, tid, score, c, _ in tracks:
                rows[name].append((index, f's{shot}-t{int(tid)}', int(c), float(score), float(x1), float(y1), float(x2 - x1), float(y2 - y1)))
    return {name: (rows[name], spent[name]) for name in trackers}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='test')
    p.add_argument('--scale', type=float, default=720 / 1080)
    p.add_argument('--clips', type=int, default=None)
    p.add_argument('--detections', default=DETECTIONS)
    p.add_argument('--out', default='tracker_comparison')
    args = p.parse_args()
    z = zipfile.ZipFile(SN.root() / 'sn-tracking-2023' / f'{args.split}.zip')
    names = SNE.clips(z, args.split)[:args.clips]
    cache_dir = S.EVIDENCE / 'tracking-evaluation' / args.detections
    bases = {name: S.EVIDENCE / 'tracking-evaluation' / slug(name) for name in TRACKERS}
    totals = {name: {'tracklets': 0, 'seconds': 0.0, 'frames': 0} for name in TRACKERS}
    started = time.time()
    for k, clip in enumerate(names, 1):
        frames = sorted(int(n.split('/')[-1][:6]) for n in z.namelist()
                        if n.startswith(f'{args.split}/{clip}/img1/') and n.endswith('.jpg'))
        sampled = frames[::SNE.STEP]
        cache = np.load(cache_dir / f'{clip}.npz', allow_pickle=True)
        trackers = {name: make() for name, make in TRACKERS.items()}
        result = track_clip(z, clip, sampled, cache, args, trackers)
        truth = SNE.person_truth(z, args.split, clip)
        for name, (rows, seconds) in result.items():
            _, tracklets = SNE.write_mot(bases[name], clip, sampled, truth, rows, args.scale, SAMPLE_HZ)
            totals[name]['tracklets'] += tracklets
            totals[name]['seconds'] += seconds
            totals[name]['frames'] += len(sampled)
        print(f'[{k}/{len(names)}] {clip}: ' + ' | '.join(f'{n.split(",")[0][:9]} {totals[n]["tracklets"]}' for n in TRACKERS), flush=True)
    out = {'created': S.now(), 'split': args.split, 'clips': len(names), 'sample_hz': SAMPLE_HZ, 'detections': args.detections,
           'detector_confidence_floor': MA.DETECTOR_CONF, 'trackers': {}}
    for name in TRACKERS:
        report = ET.evaluate(bases[name] / 'gt', bases[name] / SNE.TRACKER_NAME, bases[name] / 'trackeval', names)
        t = totals[name]
        out['trackers'][name] = {'scores': SNE.summary(report), 'tracklets': t['tracklets'],
                                 'tracker_ms_per_frame': round(1000 * t['seconds'] / max(t['frames'], 1), 2)}
        print(name, out['trackers'][name], flush=True)
    out['wall_minutes'] = round((time.time() - started) / 60, 1)
    S.write_json(S.EVIDENCE / f'{args.out}.json', out)


if __name__ == '__main__':
    main()
