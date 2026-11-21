"""Score tracking on whole FOOTPASS halves (HOTA, CLEAR, Identity), before and after segment joining.

For halves analysed by analyse_footpass.py. FOOTPASS gives every visible player's box with one
identity for the whole half, so tracking can be scored on full broadcast halves instead of
30-second clips. Two sets of identities are scored on the same boxes:

- tracklets: as they leave the tracker (raw_people.csv.gz);
- segments: tracklets joined by match_events.stitch (appearance.npz); a tracklet in no segment
  keeps its own identity, so both sets hold exactly the same boxes and only the joining differs.

Two ways of counting identity:

- per shot: each camera shot (as the cut detector found it) is a sequence of its own. The tracker
  restarts at every cut by design and players are linked across cuts by the identity stage, so this
  is the score of Group A's part;
- whole half: one identity per player over the half, so every cut ends every identity. This shows
  what the cuts cost, not a fault of the tracker.

Only players and goalkeepers are scored (FOOTPASS boxes no referees or ball), and only on sampled
frames where FOOTPASS boxes at least one player: it boxes the main camera, not replays or
close-ups, and our boxes in those frames would otherwise count as false.

Files in MOT format and TrackEval's own output: evidence/tracking-evaluation/footpass_<tag>/.
Summary: evidence/tracking_footpass_<tag>.json.

Usage (from PitchProfile/; needs requirements-tracking-eval.txt):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\evaluate_tracking_footpass.py [--split VAL] [--tag pipeline]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # evaluate_identity_footpass.py
import evaluate_identity_footpass as EV  # noqa: E402  (also points the data folder at PitchProfile-eval)
import evaluate_tracking as ET  # noqa: E402
from football_profiler import storage as S  # noqa: E402

FPS = 25.0
UNITS = ('tracklets', 'segments')
MODES = ('per_shot', 'whole_half')


def half_rows(d):
    """Ground truth and our person boxes of one half, on the sampled frames FOOTPASS boxes."""
    meta, fp, _, people, a, track_seg, _ = EV.half_data(d)
    frames = pd.read_csv(d / 'raw_frames.csv.gz', usecols=['sample', 'source_frame', 'shot'])
    gt = EV.ground_truth(fp)
    gt = gt[gt.roi_w.notna() & (gt.roi_w > 0) & (gt.roi_h > 0)]
    gt = gt.merge(frames, left_on='frame', right_on='source_frame')
    labelled = set(gt['sample'])
    segments = a['segment'].astype(str)
    people = people.assign(segment=[segments[track_seg[t]] if t in track_seg else t for t in people.track.astype(str)])
    # stitch() compares tracklets on their calibrated samples, so a joined tracklet can overlap the one
    # before it by a few uncalibrated samples. There the more confident box keeps the segment's identity
    # and the other keeps its tracklet's.
    clash = people.sort_values('conf', ascending=False).duplicated(['sample', 'segment'])
    clash = clash[clash].index
    people.loc[clash, 'segment'] = people.loc[clash, 'track'].astype(str)
    ours = people.merge(frames[['sample', 'shot']], on='sample')
    left_out = {'samples': int(len(frames) - len(labelled)),
                'our_boxes': int((~ours['sample'].isin(labelled)).sum()), 'segment_overlaps': int(len(clash))}
    ours = ours[ours['sample'].isin(labelled)]
    return fp, gt, ours, left_out


def write_sequence(base, name, frame_numbers, gt, ours):
    """One MOT sequence: ground truth and both identity sets, frames numbered 1..n."""
    seq = base / 'gt' / name
    (seq / 'gt').mkdir(parents=True, exist_ok=True)
    (seq / 'seqinfo.ini').write_text(f'[Sequence]\nname={name}\nimDir=img1\nframeRate={FPS / 2:g}\n'
                                     f'seqLength={len(frame_numbers)}\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n')
    (seq / 'gt' / 'gt.txt').write_text(''.join(
        f'{frame_numbers[r.sample]},{int(r.player_id)},{r.roi_x:.2f},{r.roi_y:.2f},{r.roi_w:.2f},{r.roi_h:.2f},1,-1,-1,-1\n'
        for r in gt.itertuples()))
    counts = {}
    for unit, column in (('tracklets', 'track'), ('segments', 'segment')):
        ids = {}
        (base / unit).mkdir(parents=True, exist_ok=True)
        (base / unit / f'{name}.txt').write_text(''.join(
            f'{frame_numbers[s]},{ids.setdefault(k, len(ids) + 1)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{c:.4f},-1,-1,-1\n'
            for s, k, x, y, w, h, c in zip(ours['sample'], ours[column], ours.bbox_x, ours.bbox_y, ours.bbox_w,
                                           ours.bbox_h, ours.conf)))
        counts[unit] = len(ids)
    return counts


def summary(report, tracker):
    r = report['results']['MotChallenge2DBox'][tracker]['COMBINED_SEQ']['pedestrian']
    mean = lambda v: round(float(np.mean(v)) * 100, 1)
    pct = lambda v: round(float(v) * 100, 1)
    hota, clear, identity = r['HOTA'], r['CLEAR'], r['Identity']
    return {'HOTA': mean(hota['HOTA']), 'DetA': mean(hota['DetA']), 'AssA': mean(hota['AssA']),
            'DetRe': mean(hota['DetRe']), 'DetPr': mean(hota['DetPr']), 'AssRe': mean(hota['AssRe']),
            'AssPr': mean(hota['AssPr']), 'MOTA': pct(clear['MOTA']), 'recall': pct(clear['CLR_Re']),
            'precision': pct(clear['CLR_Pr']), 'identity_switches': int(clear['IDSW']),
            'fragmentations': int(clear['Frag']), 'IDF1': pct(identity['IDF1']), 'IDR': pct(identity['IDR']),
            'IDP': pct(identity['IDP'])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='VAL')
    p.add_argument('--tag', default='pipeline')
    args = p.parse_args()
    halves = sorted((S.DATA / 'datasets').glob(f'fp-{args.split.lower()}-*'))
    halves = [d for d in halves if (d / 'raw_people.csv.gz').is_file() and (d / 'appearance.npz').is_file()]
    if not halves:
        raise SystemExit('No analysed FOOTPASS halves: run scripts/evaluation/analyse_footpass.py first')
    root = S.EVIDENCE / 'tracking-evaluation' / f'footpass_{args.tag}'
    shutil.rmtree(root, ignore_errors=True)
    started = time.time()
    totals = {'halves': len(halves), 'samples_scored': 0, 'true_boxes': 0, 'players': 0, 'shot_sequences': 0,
              'tracklets': 0, 'segments': 0, 'samples_left_out': 0, 'our_boxes_left_out': 0,
              'boxes_kept_on_their_tracklet': 0}
    names = {mode: [] for mode in MODES}
    for d in halves:
        fp, gt, ours, left_out = half_rows(d)
        half = d.name
        order = sorted(gt['sample'].unique())
        write_sequence(root / 'whole_half', half, {s: i + 1 for i, s in enumerate(order)}, gt, ours)
        names['whole_half'].append(half)
        for shot, g in gt.groupby('shot'):
            samples = sorted(g['sample'].unique())
            name = f'{half}-shot{int(shot):04d}'
            write_sequence(root / 'per_shot', name, {s: i + 1 for i, s in enumerate(samples)}, g,
                           ours[ours.shot == shot])
            names['per_shot'].append(name)
        totals['samples_scored'] += len(order)
        totals['true_boxes'] += len(gt)
        totals['players'] += int(gt.player_id.nunique())
        totals['shot_sequences'] += int(gt.shot.nunique())
        totals['tracklets'] += int(ours.track.nunique())
        totals['segments'] += int(ours.segment.nunique())
        totals['samples_left_out'] += left_out['samples']
        totals['our_boxes_left_out'] += left_out['our_boxes']
        totals['boxes_kept_on_their_tracklet'] += left_out['segment_overlaps']
        print(f'{half}: {len(order)} samples scored, {gt.shot.nunique()} shots, {ours.track.nunique()} tracklets, '
              f'{ours.segment.nunique()} segments', flush=True)
    scores = {}
    for mode in MODES:
        for unit in UNITS:
            print(f'TrackEval: {mode}, {unit}', flush=True)
            report = ET.evaluate(root / mode / 'gt', root / mode / unit, root / mode / f'trackeval_{unit}', names[mode])
            scores.setdefault(mode, {})[unit] = summary(report, unit)
    out = {'created': S.now(), 'split': args.split, 'halves_folder': str(S.DATA / 'datasets'),
           'wall_minutes': round((time.time() - started) / 60, 1), **totals, 'scores': scores,
           'note': 'Players and goalkeepers only, on sampled frames where FOOTPASS boxes at least one player. '
                   'per_shot: one sequence per camera shot found by the cut detector; whole_half: one identity '
                   'per player over the half. Segments: tracklets joined by match_events.stitch; a tracklet in no '
                   'segment keeps its own identity.'}
    S.write_json(S.EVIDENCE / f'tracking_footpass_{args.tag}.json', out)
    print({k: v for k, v in out.items() if k != 'scores'})
    for mode in MODES:
        for unit in UNITS:
            s = scores[mode][unit]
            print(f"{mode:10} {unit:9} HOTA {s['HOTA']:5} DetA {s['DetA']:5} AssA {s['AssA']:5} "
                  f"MOTA {s['MOTA']:5} IDF1 {s['IDF1']:5} IDSW {s['identity_switches']}")


if __name__ == '__main__':
    main()
