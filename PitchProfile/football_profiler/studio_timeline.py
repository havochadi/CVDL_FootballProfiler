"""Running totals per player for the Studio: what a player had done by each moment of the replay.

match_stats.json holds each player's whole-match figures. For the replay, selecting a player shows those figures as
they stood at the playhead and growing through the match. Event counts the page takes from the events it already has;
the movement figures (time on screen, distance, sprints, peak speed) need the positions, so this module rebuilds them
from tracks.csv.gz with the rules match_stats.physical uses (the same smoothing, step and speed limits), step by step
in time, on a 10-second grid (whole seconds and metres; the page interpolates between points). The last point of every series is the whole-match figure.

  GET /api/studio/matches/{id}/timeline   {step_s, players: {player id: {visible_s, distance_m, sprints, top_speed_kmh}}}

The result is saved as player_timeline.json beside tracks.csv.gz and rebuilt when tracks.csv.gz changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter

from . import match_stats as MS
from . import storage as S
from .match_api import _analysed

router = APIRouter()
STEP_S = 10.0
FILE = 'player_timeline.json'


def _steps(rows, sample_hz):
    """The measured steps of one player: (end time, distance, seconds, km/h, sprint-starts-here) per step,
    the same selection match_stats.physical makes (smoothed positions, stride, gaps and impossible speeds dropped)."""
    window = max(3, int(round(MS.SMOOTH_S * sample_hz)) | 1)
    stride = max(1, int(round(MS.STEP_S * sample_hz)))
    times, dist, secs, kmh, sprint = [], [], [], [], []
    for _, seg in rows.groupby('track_id'):
        s = seg.sort_values('frame')
        s = s[np.isfinite(s.x)]
        if len(s) < window // 2 + stride:
            continue
        xy = s[['x', 'y']].rolling(window, center=True, min_periods=window // 2).mean()
        keep = xy.notna().all(axis=1).to_numpy()
        samples = s['frame'].to_numpy()[keep][::stride]
        clock = s['time_s'].to_numpy()[keep][::stride]
        xy = xy.to_numpy()[keep][::stride]
        if len(xy) < 2:
            continue
        gap = np.diff(samples)
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dt = gap / sample_hz
        speed = step / np.maximum(dt, 1e-9)
        ok = (gap == stride) & (speed <= MS.MAX_SPEED_MS)
        fast = ok & (speed * 3.6 >= MS.SPRINT_KMH)
        need, run = int(np.ceil(MS.SPRINT_MIN_S / MS.STEP_S)), 0
        starts = np.zeros(len(fast), bool)
        for i, f in enumerate(fast):
            run = run + 1 if f else 0
            starts[i] = run == need
        times.append(clock[1:][ok]); dist.append(step[ok]); secs.append(dt[ok]); kmh.append((speed * 3.6)[ok]); sprint.append(starts[ok])
    if not times:
        return None
    order = np.argsort(np.concatenate(times), kind='stable')
    return tuple(np.concatenate(x)[order] for x in (times, dist, secs, kmh, sprint))


def _visible(rows):
    """Per segment (first time, last time): time on screen is the sum of their spans, as in match_stats.build."""
    g = rows.groupby('track_id').time_s.agg(['min', 'max'])
    return g['min'].to_numpy(), g['max'].to_numpy()


def build_timeline(tracks, sample_hz, duration_s, step_s=STEP_S):
    # About every step_s seconds, with the last point exactly at the end of the recording (so it is the whole-match figure).
    grid = np.linspace(0.0, duration_s, int(np.ceil(duration_s / step_s)) + 1)
    step_s = float(grid[1] - grid[0]) if len(grid) > 1 else step_s
    players = {}
    for pid, rows in tracks[tracks.player_id.notna()].groupby('player_id'):
        lo, hi = _visible(rows)
        visible = np.sum([np.clip(grid - a, 0, b - a) for a, b in zip(lo, hi)], axis=0) if len(lo) else np.zeros(len(grid))
        steps = _steps(rows, sample_hz)
        if steps is None:
            players[pid] = {'visible_s': visible.round(0).astype(int).tolist(), 'distance_m': [0] * len(grid), 'sprints': [0] * len(grid),
                            'top_speed_kmh': [None] * len(grid)}
            continue
        t, d, _, kmh, starts = steps
        cut = np.searchsorted(t, grid, side='right')                         # steps finished by each grid time
        cum_d, cum_s = np.r_[0.0, np.cumsum(d)], np.r_[0, np.cumsum(starts)]
        top = []
        for n in cut:
            top.append(round(float(np.percentile(kmh[:n], 98)), 1) if n >= 10 else None)   # as physical(): 98th percentile, 10 steps
        players[pid] = {'visible_s': visible.round(0).astype(int).tolist(), 'distance_m': cum_d[cut].round(0).astype(int).tolist(),
                        'sprints': cum_s[cut].astype(int).tolist(), 'top_speed_kmh': top}
    return {'step_s': round(step_s, 4), 'players': players}


def timeline(identifier):
    d, m = _analysed(identifier)
    path, saved = d / FILE, d / 'tracks.csv.gz'
    cached = S.read_json(path, None)
    if cached is not None and path.stat().st_mtime >= saved.stat().st_mtime:
        return cached
    tracks = pd.read_csv(saved, usecols=['frame', 'time_s', 'player_id', 'track_id', 'x', 'y'],
                         dtype={'player_id': str, 'track_id': str})
    hz = float(m.get('sampling_hz') or 12.5)
    duration = float(m.get('duration_seconds') or tracks.time_s.max())
    # The last grid point must be the end of the recording, whatever it is a multiple of.
    result = build_timeline(tracks, hz, max(duration, float(tracks.time_s.max())))
    S.write_json(path, result)
    return result


@router.get('/api/studio/matches/{identifier}/timeline')
def player_timeline(identifier: str):
    return S.clean_json(timeline(identifier))
