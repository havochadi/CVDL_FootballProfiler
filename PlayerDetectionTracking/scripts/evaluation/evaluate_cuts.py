"""Measure the camera-cut detector against SoccerNet's camera-change labels.

SoccerNet-v2 marks every camera change of some games (Labels-cameras.json: its time, and whether
it is abrupt, a fade ('smooth') or a logo wipe). For each analysed half of such a game, the cuts
the detection pass stored (a new `shot` in raw_frames.csv.gz) are compared with the labels:

- found: labelled changes with a detected cut within each of TOLERANCES seconds, by kind
  (one detection answers one label);
- events: the detector often fires on consecutive samples of one change (a wipe or a fade lasts
  several frames), so detections closer than MERGE_S count as one event;
- unexplained events: no labelled change within FAR_S (false cuts), and how many of those have a
  calibrated pitch view on both sides. Those are the ones that split players' tracks in live play.

No video or GPU is needed. Report: evidence/cut_detection.json.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\evaluation\\evaluate_cuts.py [--folder <other folder of analysed halves>]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import soccernet as SN  # noqa: E402
from football_profiler import storage as S  # noqa: E402

TOLERANCES = (.5, 1.0)
MERGE_S = .5
FAR_S = 2.0
VIEW_SAMPLES = 12                  # about a second either side of an event
KINDS = ('abrupt', 'logo', 'smooth')


def found(detected, labelled, tolerance):
    """Labelled changes answered by a detection within the tolerance, one detection each."""
    used, hits = np.zeros(len(detected), bool), 0
    for t in np.sort(labelled):
        gap = np.where(used, np.inf, np.abs(detected - t))
        if len(gap) and gap.min() <= tolerance:
            used[gap.argmin()] = True
            hits += 1
    return hits


def evaluate_half(d):
    meta = S.read_json(d / 'analysis.json', {}) or {}
    game = str(meta.get('match_id', '')).removeprefix('soccernet:')
    labels = SN.annotations(game, int(meta.get('half', 0)), 'Labels-cameras.json') if game else []
    if not labels:
        return None
    frames = pd.read_csv(d / 'raw_frames.csv.gz', usecols=['sample', 'time_s', 'shot', 'calibration_valid'])
    t = frames.time_s.to_numpy()
    valid = frames.calibration_valid.fillna(False).to_numpy(bool)
    cut = np.flatnonzero(frames.shot.diff().fillna(0).to_numpy() > 0)
    lab = pd.DataFrame([(x['time_s'], x.get('change_type')) for x in labels if .5 < x['time_s'] <= t.max()],
                       columns=['t', 'kind'])
    events = []
    for i in cut:
        if events and t[i] - t[events[-1][-1]] <= MERGE_S:
            events[-1].append(i)
        else:
            events.append([i])
    truth = lab.t.to_numpy()
    far = [e for e in events if np.abs(truth - t[e[0]]).min() > FAR_S and np.abs(truth - t[e[-1]]).min() > FAR_S]
    live = [e for e in far if valid[max(0, e[0] - VIEW_SAMPLES):e[0]].any() and valid[e[-1]:e[-1] + VIEW_SAMPLES].any()]
    out = {'minutes': round(float(t.max() - t.min()) / 60, 1), 'detections': int(len(cut)), 'events': len(events),
           'events_fired_more_than_once': int(sum(len(e) > 1 for e in events)),
           'labelled': {k: int(v) for k, v in Counter(lab.kind).items()},
           'unexplained_events': len(far), 'unexplained_events_in_pitch_view': len(live), 'found': {}}
    for tolerance in TOLERANCES:
        out['found'][f'{tolerance:g}s'] = {k: found(t[cut], lab.t[lab.kind == k].to_numpy(), tolerance) for k in KINDS}
    return out


def total(halves):
    out = {'halves': len(halves), 'minutes': round(sum(h['minutes'] for h in halves), 1), 'labelled': {}, 'found': {}}
    for key in ('detections', 'events', 'events_fired_more_than_once', 'unexplained_events', 'unexplained_events_in_pitch_view'):
        out[key] = sum(h[key] for h in halves)
    for k in KINDS:
        out['labelled'][k] = sum(h['labelled'].get(k, 0) for h in halves)
    for tolerance in halves[0]['found']:
        out['found'][tolerance] = {k: sum(h['found'][tolerance][k] for h in halves) for k in KINDS}
        out.setdefault('recall', {})[tolerance] = {k: round(out['found'][tolerance][k] / max(out['labelled'][k], 1), 3)
                                                   for k in KINDS}
    out['labelled_changes_per_minute'] = round(sum(out['labelled'].values()) / max(out['minutes'], 1e-9), 2)
    out['detections_per_minute'] = round(out['detections'] / max(out['minutes'], 1e-9), 2)
    out['events_per_minute'] = round(out['events'] / max(out['minutes'], 1e-9), 2)
    out['unexplained_share_of_events'] = round(out['unexplained_events'] / max(out['events'], 1), 3)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', type=Path, action='append', default=[],
                   help='another folder of analysed halves (e.g. the archive outside the working set)')
    args = p.parse_args()
    halves = {}
    for folder in [S.DATA / 'datasets', *args.folder]:
        for d in sorted(folder.glob('sn-*-h[12]')):
            if (d / 'raw_frames.csv.gz').is_file() and (d / 'analysis.json').is_file():
                result = evaluate_half(d)
                if result:
                    halves[d.name] = result
                    print(d.name, result, flush=True)
    if not halves:
        raise SystemExit('No analysed half has camera-change labels (Labels-cameras.json)')
    report = {'created': S.now(), 'tolerances_s': TOLERANCES, 'merge_s': MERGE_S, 'far_s': FAR_S,
              'overall': total(list(halves.values())), 'halves': halves}
    S.write_json(S.EVIDENCE / 'cut_detection.json', report)
    print('\nOVERALL', report['overall'])


if __name__ == '__main__':
    main()
