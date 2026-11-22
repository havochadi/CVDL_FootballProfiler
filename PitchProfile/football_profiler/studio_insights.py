"""Measurements behind the studio's performance charts, derived from saved analyses.

Every number here is computed from files a run already wrote (raw detections, pitch fits, events,
statistics). Nothing is estimated and nothing needs the GPU. A half's raw detections are large, so the
results are cached on disk and recomputed only when a source file changes.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from . import storage as S

router = APIRouter()
VERSION = 2
CACHE_NAME = 'studio_insights_cache.json'
CONF_EDGES = np.linspace(0, 1, 11)
HEIGHT_EDGES = [0, 40, 80, 150, 300, 10_000]            # box height in pixels of the analysed frame
HEIGHT_LABELS = ['< 40 px', '40–80', '80–150', '150–300', '> 300']
TRACK_EDGES = [0, 2, 5, 10, 30, 1e9]                     # seconds
TRACK_LABELS = ['< 2 s', '2–5 s', '5–10 s', '10–30 s', '> 30 s']
VIEW_EDGES = [0, 5, 10, 25, 50, 100, 1e9]
VIEW_LABELS = ['< 5', '5–9', '10–24', '25–49', '50–99', '100+']
SHOWN_EVENTS = ('pass', 'high_pass', 'carry', 'shot', 'tackle', 'interception', 'recovery', 'pressure', 'cross',
                'header', 'block', 'clearance', 'take_on', 'throw_in')
ZONES = ('walk', 'jog', 'run', 'high_speed', 'sprint')
CONFIDENT_PLAYER = 0.3                                    # the confidence used to count players in a frame
_lock = threading.Lock()


def _float(value):
    return None if value is None or not np.isfinite(value) else round(float(value), 4)


def _hist(values, edges):
    values = np.asarray(values, float)
    return np.histogram(values[np.isfinite(values)], bins=edges)[0].astype(int).tolist()


def _read(path, columns):
    try:
        return pd.read_csv(path, usecols=lambda c: c in columns)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None


def half_metrics(directory):
    """Detector, tracker and pitch-fit measurements of one analysed half (from its raw output)."""
    d = Path(directory)
    frames = _read(d / 'raw_frames.csv.gz', {'sample', 'shot', 'calibration_attempted', 'calibration_valid',
                                             'inliers', 'rmse_px'})
    people = _read(d / 'raw_people.csv.gz', {'sample', 'track', 'cls', 'conf', 'bbox_h'})
    if frames is None or people is None or frames.empty:
        return {}
    manifest = S.read_json(d / 'manifest.json', {})
    hz = float(manifest.get('sampling_hz') or 12.5)
    n = int(frames['sample'].max()) + 1
    minutes = int(np.ceil(n / (hz * 60)))
    minute = (frames['sample'].to_numpy() // (hz * 60)).astype(int)
    attempted = frames.calibration_attempted.astype(bool).to_numpy()
    valid = frames.calibration_valid.astype(bool).to_numpy()
    # players in view: outfield players and goalkeepers above the confidence the pipeline's own counts use
    on_field = people[people.cls.isin([1, 2])]
    counts = on_field[on_field.conf >= CONFIDENT_PLAYER].groupby('sample').size().reindex(frames['sample'], fill_value=0)
    counts = counts.to_numpy()

    def per_minute(mask, values=None):
        out = []
        for k in range(minutes):
            sel = mask & (minute == k)
            out.append(_float(values[sel].mean()) if sel.any() else None)
        return out

    shot = frames['shot'].to_numpy()
    cuts = np.r_[False, shot[1:] != shot[:-1]]
    cut_minutes = [int(cuts[minute == k].sum()) for k in range(minutes)]
    lengths = on_field.groupby('track').size() / hz
    ball = _read(d / 'raw_ball.csv.gz', {'sample', 'conf'})
    ball_samples = set(ball['sample'].unique()) if ball is not None and not ball.empty else set()
    has_ball = frames['sample'].isin(ball_samples).to_numpy()
    rmse = frames.rmse_px[valid & frames.rmse_px.notna().to_numpy()]
    detection = (S.read_json(d / 'analysis.json', {}).get('detection')) or {}
    return S.clean_json({
        'hz': hz, 'samples': n, 'minutes': minutes,
        'players_per_frame': {
            'mean': _float(counts[valid].mean()) if valid.any() else None,
            'p10': _float(np.percentile(counts[valid], 10)) if valid.any() else None,
            'p90': _float(np.percentile(counts[valid], 90)) if valid.any() else None},
        'players_per_minute': per_minute(valid, counts.astype(float)),
        'boxes': int(len(people)),
        'class_counts': {name: int((people.cls == k).sum()) for k, name in
                         ((1, 'goalkeeper'), (2, 'player'), (3, 'referee'))},
        'confidence_hist': _hist(on_field.conf, CONF_EDGES),
        'confidence_mean': _float(on_field.conf.mean()),
        'height_hist': _hist(on_field[on_field.conf >= CONFIDENT_PLAYER].bbox_h, HEIGHT_EDGES),
        'tracklets': int(len(lengths)), 'tracklet_mean_s': _float(lengths.mean()),
        'tracklet_hist': _hist(lengths, TRACK_EDGES),
        'cuts': int(cuts.sum()), 'cuts_per_minute': cut_minutes,
        'pitch': {'attempted': int(attempted.sum()), 'valid': int(valid.sum()),
                  'valid_share': _float(valid.sum() / attempted.sum()) if attempted.any() else None,
                  'view_share': _float(valid.mean()),
                  'rmse_p50': _float(np.percentile(rmse, 50)) if len(rmse) else None,
                  'rmse_p90': _float(np.percentile(rmse, 90)) if len(rmse) else None,
                  'inliers_mean': _float(frames.inliers[valid].mean()) if valid.any() else None,
                  'valid_per_minute': [(_float(valid[(minute == k) & attempted].mean())
                                        if ((minute == k) & attempted).any() else None) for k in range(minutes)]},
        'ball_candidate_share': _float(has_ball[valid].mean()) if valid.any() else None,
        'ball_per_minute': per_minute(valid, has_ball.astype(float)),
        'wall_s': detection.get('wall_seconds'), 'frames_per_second': detection.get('frames_per_second'),
        'weights': Path(detection.get('player_weights') or '').parent.parent.name or None,
    })


def _team_bound(m):
    return {k: v for k, v in (m.get('teams') or {}).items()}


def whole_metrics(identifier, directory=None):
    """Everything the performance pages show for one recording: its halves' raw measurements plus the
    players, events and statistics of the finished analysis."""
    d = Path(directory) if directory else S.dataset_dir(identifier)
    m = S.read_json(d / 'manifest.json', {})
    parts = m.get('halves') or [identifier]
    halves = [{'id': p, **half_metrics(d.parent / p)} for p in parts]
    stats = S.read_json(d / 'match_stats.json', {})
    events = S.read_json(d / 'events.json', {}).get('events', [])
    profiles = m.get('players') or []
    duration = float(m.get('duration_seconds') or 0)
    by_id = {p['identity']: p for p in stats.get('players', [])}

    visible = sum(p.get('visible_seconds') or 0 for p in profiles)
    numbered = sum(p.get('visible_seconds') or 0 for p in profiles if p.get('jersey') is not None)
    per_team = {k: {'profiles': sum(p.get('team_key') == k for p in profiles),
                    'numbered': sum(p.get('team_key') == k and p.get('jersey') is not None for p in profiles),
                    'visible_s': sum(p.get('visible_seconds') or 0 for p in profiles if p.get('team_key') == k)}
                for k in ('A', 'B')}
    ranked = sorted(profiles, key=lambda p: -(p.get('visible_seconds') or 0))
    players = []
    for p in ranked[:30]:
        s = by_id.get(p['player_id'], {})
        phys, ball = s.get('physical') or {}, s.get('on_ball') or {}
        players.append({'id': p['player_id'], 'name': p.get('name'), 'team': p.get('team_key'),
                        'jersey': p.get('jersey'), 'role': p.get('role'), 'visible_s': p.get('visible_seconds'),
                        'distance_m': phys.get('distance_m'), 'top_speed_kmh': phys.get('top_speed_kmh'),
                        'sprints': phys.get('sprints'), 'zones': phys.get('zone_seconds'),
                        'passes': ball.get('passes'), 'touches': ball.get('touches'),
                        'views': p.get('readable_views'), 'vote_share': p.get('number_guess_share')})
    heatmaps = {}
    for p in ranked[:12]:
        grid = ((by_id.get(p['player_id']) or {}).get('positional') or {}).get('heatmap')
        if grid:
            heatmaps[p['player_id']] = np.round(np.asarray(grid, float), 4).tolist()

    typed = {}
    for e in events:
        if e.get('type') in SHOWN_EVENTS and e.get('time_s') is not None:
            row = typed.setdefault(e['type'], {'video': 0, 'rules': 0})
            row['video' if e.get('source') == 'action_spotter' else 'rules'] += 1
    bins = int(np.ceil(duration / 300)) if duration else 0
    timeline = {k: [0] * bins for k in ('A', 'B', 'none')}
    for e in events:
        if e.get('type') in SHOWN_EVENTS and e.get('time_s') is not None and bins:
            timeline[e.get('team') if e.get('team') in ('A', 'B') else 'none'][
                min(bins - 1, int(e['time_s'] // 300))] += 1
    spots = []
    for p in parts:
        spots += (S.read_json(d.parent / p / 'action_spots.json', {}) or {}).get('spots', [])
    scores = [s.get('score') for s in spots if s.get('score') is not None]
    labels = {}
    for s in spots:
        if (s.get('score') or 0) >= 0.5:
            labels[s['label']] = labels.get(s['label'], 0) + 1
    shown = [e for e in events if e.get('type') in SHOWN_EVENTS]
    credited = sum(1 for e in shown if e.get('identity'))

    team_rows = {t.get('team'): t for t in stats.get('teams', [])}
    teams_json = [S.read_json(d.parent / p / 'teams.json', {}) for p in parts]
    separation = [((t.get('teams') or {}).get('separation')) for t in teams_json]
    centres = ((teams_json[0].get('teams') or {}).get('centres') or {}) if teams_json else {}
    zone_totals = {k: {z: 0.0 for z in ZONES} for k in ('A', 'B')}
    distance = {'A': 0.0, 'B': 0.0}
    for s in stats.get('players', []):
        k = s.get('team')
        if k in zone_totals and s.get('physical'):
            distance[k] += s['physical'].get('distance_m') or 0
            for z in ZONES:
                zone_totals[k][z] += (s['physical'].get('zone_seconds') or {}).get(z, 0) or 0
    walls = [h.get('wall_s') for h in halves]
    samples = [h.get('samples') for h in halves]
    clubs = _clubs(m)
    return S.clean_json({
        'id': identifier, 'title': m.get('title'), 'date': m.get('date'), 'duration_s': duration,
        'fixture_teams': m.get('fixture_teams'), 'halves': halves,
        'identity': {'profiles': len(profiles), 'with_number': sum(p.get('jersey') is not None for p in profiles),
                     'goalkeepers': sum(p.get('role') == 'Goalkeeper' for p in profiles),
                     'named_share': _float(numbered / visible) if visible else None,
                     'visible_s': visible, 'per_team': per_team,
                     'views_hist': _hist([p.get('readable_views') or 0 for p in profiles], VIEW_EDGES),
                     'vote_hist': _hist([p.get('number_guess_share') for p in profiles
                                         if p.get('number_guess_share') is not None], CONF_EDGES)},
        'players': players, 'heatmaps': heatmaps,
        'events': {'total': len(shown), 'by_type': typed, 'timeline': timeline, 'bin_s': 300,
                   'credited_share': _float(credited / len(shown)) if shown else None,
                   'spot_hist': _hist(scores, CONF_EDGES), 'spots': len(spots), 'spot_labels': labels,
                   'per_minute': _float(len(shown) / (duration / 60)) if duration else None},
        'stats': {'distance_km': {k: _float(v / 1000) for k, v in distance.items()}, 'zones': zone_totals,
                  'possession': {k: team_rows.get(k, {}).get('possession_share') for k in ('A', 'B')},
                  'sprints': sum((s.get('physical') or {}).get('sprints') or 0 for s in stats.get('players', [])),
                  'measured': sum(1 for s in stats.get('players', []) if (s.get('physical') or {}).get('distance_m'))},
        'teams': {'separation': separation, 'colours': {k: v.get('colour') for k, v in centres.items()},
                  'clubs': clubs, 'bound': bool(clubs)},
        'run': {'wall_s': sum(walls) if all(w is not None for w in walls) else None,
                'samples': sum(samples) if all(s is not None for s in samples) else None,
                'weights': sorted({h.get('weights') for h in halves if h.get('weights')})},
        'coverage': m.get('coverage'),
    })


def _stamp(d, parts):
    paths = [d / 'manifest.json', d / 'match_stats.json', d / 'events.json']
    for p in parts:
        paths += [d.parent / p / name for name in ('raw_frames.csv.gz', 'raw_people.csv.gz', 'raw_ball.csv.gz',
                                                    'action_spots.json', 'analysis.json', 'teams.json')]
    return [p.stat().st_mtime_ns if p.is_file() else None for p in paths]


def _cache_path():
    return S.DATA / CACHE_NAME


def _load_cache():
    try:
        data = json.loads(_cache_path().read_text(encoding='utf-8'))
        return data if data.get('version') == VERSION else {'version': VERSION, 'entries': {}}
    except (OSError, ValueError):
        return {'version': VERSION, 'entries': {}}


def _save_cache(cache):
    path = _cache_path()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(cache), encoding='utf-8')
    os.replace(tmp, path)


def recording(identifier, cache=None):
    """Cached measurements of one whole recording; recomputed when its files changed."""
    d = S.dataset_dir(identifier)
    manifest = S.read_json(d / 'manifest.json', {})
    stamp = _stamp(d, manifest.get('halves') or [identifier])
    own = cache is None
    with _lock:
        cache = _load_cache() if own else cache
        hit = cache['entries'].get(identifier)
        if hit and hit['stamp'] == stamp:
            return _with_clubs(manifest, hit['data'])
    data = whole_metrics(identifier)
    with _lock:
        cache = _load_cache() if own else cache
        cache['entries'][identifier] = {'stamp': stamp, 'data': data}
        if own:
            _save_cache(cache)
    return _with_clubs(manifest, data)


def _with_clubs(manifest, data):
    """Club and player names come from saved bindings and line-ups, which change without touching
    the analysed files, so they are applied on every read rather than cached."""
    from . import match_context as MC
    try:
        info = MC.state_for(manifest)
    except Exception:
        return data
    clubs = _clubs(manifest, info)
    out = {**data, 'teams': {**data.get('teams', {}), 'clubs': clubs, 'bound': bool(clubs)}}
    rows = {r['player_id']: r for r in manifest.get('players', [])}
    named = []
    for p in data.get('players', []):
        try:
            name = MC.decorate(manifest, rows[p['id']], info).get('name') if p['id'] in rows else None
        except Exception:
            name = None
        named.append({**p, 'name': name or p.get('name')})
    out['players'] = named
    return out


def _clubs(m, info=None):
    from . import match_context as MC
    try:
        info = info or MC.state_for(m)
        names = {t['id']: t.get('name') for t in (info['context'] or {}).get('teams', [])}
        return {k: names.get(v) for k, v in (info['binding'].get('teams') or {}).items() if names.get(v)}
    except Exception:
        return {}


def whole_ids():
    rows = [m for m in S.datasets() if str(m.get('analysis', '')).startswith('full-match') and m.get('whole_match')
            and m.get('video')]
    return sorted(rows, key=lambda m: (m.get('date') or '', m['id']))


SUMMARY_DROP = ('players', 'heatmaps')


def summary(data):
    """The compact row the all-matches charts use: no per-player tables or heatmaps."""
    out = {k: v for k, v in data.items() if k not in SUMMARY_DROP}
    return out


@router.get('/api/studio/insights/corpus')
def corpus():
    cache = _load_cache()
    rows = []
    for m in whole_ids():
        rows.append(summary(recording(m['id'], cache)))
    _save_cache(cache)
    return {'recordings': rows}


@router.get('/api/studio/insights/recordings/{identifier}')
def detail(identifier: str):
    directory = S.dataset_dir(identifier)
    if not (directory / 'manifest.json').is_file():
        raise HTTPException(404, 'Unknown recording.')
    return recording(identifier)


@router.get('/api/studio/insights/retraining')
def retraining():
    """Before and after the detector was retrained, per match (evidence/rerun_comparison.json)."""
    report = S.read_json(S.EVIDENCE / 'rerun_comparison.json', {})
    return report if isinstance(report, dict) else {}
