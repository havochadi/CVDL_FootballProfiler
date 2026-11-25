"""Match replay, frame windows and local video intake for the analysis workspace."""
from __future__ import annotations

import shutil
import subprocess
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request

from . import match_context as MC
from . import storage as S
from .event_live import HIDDEN, live_event
from .match_api import _analysed

router = APIRouter()
WINDOW = 12


def catalogue_row(m):
    scope = 'upload' if m.get('source') == 'Uploaded video' else 'match' if m.get('whole_match') else 'half'
    return {**{k: m.get(k) for k in ('id', 'title', 'date', 'duration_seconds', 'half', 'fixture_teams', 'width', 'height', 'sampling_hz')},
            'scope': scope}


@router.get('/api/studio/matches')
def library():
    return [catalogue_row(m) for m in S.datasets() if str(m.get('analysis', '')).startswith('full-match')
            and m.get('video')]


def run_info(m, directory):
    parts = m.get('halves') or [m['id']]
    runs = [S.read_json(directory.parent / part / 'analysis.json', {}) for part in parts]
    detections = [run.get('detection') or {} for run in runs]
    def total(key):
        values = [d.get(key) for d in detections]
        return sum(values) if all(v is not None for v in values) else None
    return {'samples': m.get('total_sampled_frames'), 'wall_s': total('wall_seconds'),
            'samples_processed': total('samples'), 'camera_cuts': sum(d['shots'] - 1 for d in detections)
            if all(d.get('shots') for d in detections) else None,
            'ball_detector': any(d.get('ball_model') for d in detections),
            'identity_readers': sorted({r['postprocess']['identity_reader'] for r in runs
                                        if (r.get('postprocess') or {}).get('identity_reader')}),
            'spotter': any((r.get('postprocess') or {}).get('action_spotter') or
                           (r.get('action_spotting') or {}).get('status') == 'run' for r in runs)}


@router.get('/api/studio/matches/{identifier}/possession')
def possession(identifier: str):
    """Possession spells [start_s, end_s, team] for the live statistics, or none if this analysis predates them."""
    d, _ = _analysed(identifier)
    saved = S.read_json(d / 'possession.json', None)
    return {'available': saved is not None, 'spells': (saved or {}).get('spells', [])}


@router.get('/api/studio/matches/{identifier}')
def match(identifier: str):
    from .fieldcal import pitch_polylines
    d, m = _analysed(identifier)
    info = MC.state_for(m)
    ctx = info['context'] or {}
    clubs = [{k: t.get(k) for k in ('id', 'name', 'side', 'logo', 'score')} for t in ctx.get('teams', [])]
    stats = S.read_json(d / 'match_stats.json', {})
    by_id = {p['identity']: p for p in stats.get('players', [])}
    players = {}
    for row in m.get('players', []):
        p = MC.decorate(m, row, info)
        s = by_id.get(row['player_id'], {})
        players[row['player_id']] = {**{k: p.get(k) for k in ('name', 'team_key', 'jersey', 'role', 'headshot',
                                                              'identity_status', 'position_group', 'visible_seconds',
                                                              'automatic_jersey', 'readable_views', 'number_guess_share')},
                                     'physical': s.get('physical', {}), 'actions': s.get('on_ball', {})}
    events = [{**live_event(e), **{k: e[k] for k in ('x', 'y', 'end_x', 'end_y') if e.get(k) is not None}}
              for e in S.read_json(d / 'events.json', {}).get('events', [])
              if e.get('type') not in HIDDEN and e.get('time_s') is not None]
    events.sort(key=lambda e: e['time_s'])
    return S.clean_json({**catalogue_row(m), **{k: m.get(k) for k in ('width', 'height', 'source_offset_s', 'video',
                                                                      'sampling_hz', 'teams', 'coverage')},
                         'competition': ctx.get('competition'), 'venue': ctx.get('venue'), 'clubs': clubs,
                         'bindings': info['binding'].get('teams', {}), 'players': players, 'events': events,
                         'markings': [line.round(2).tolist() for line in pitch_polylines()],
                         'team_stats': stats.get('teams', []), 'run': run_info(m, d)})


@lru_cache(maxsize=6)
def timed_table(path, modified, raw=False):
    # Cache a few source tables, never one copy per time window. A rewritten run
    # gets a new cache key even when its dataset ID is retained.
    fields = {'sample', 'track', 'cls', 'conf', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h'} if raw else {
        'time_s', 'player_id', 'track_id', 'x', 'y', 'detected', 'calibration_valid', 'bbox_x', 'bbox_y',
        'bbox_w', 'bbox_h', 'confidence', 'cx', 'cy', 'interpolated', 'ball_segment', 'view_shot'}
    if path.name == 'raw_frames.csv.gz':
        fields = {'sample', 'shot', 'calibration_attempted', 'calibration_valid', 'inliers', 'rmse_px',
                  *(f'h{i}' for i in range(9))}
    table = pd.read_csv(path, usecols=lambda k: k in fields,
                        dtype={'player_id': 'category', 'track_id': 'category', 'track': 'category'})
    return table.set_index('sample' if raw else 'time_s').sort_index()


def interval(path, start, stop, raw=False):
    if not path.is_file():
        return pd.DataFrame()
    frame = timed_table(path, path.stat().st_mtime_ns, raw)
    return frame.iloc[frame.index.searchsorted(start):frame.index.searchsorted(stop)].reset_index()


@lru_cache(maxsize=64)
def diagnostic_bins(directory, hz, duration, frame_stamp, people_stamp):
    """Compact time series from this recording's saved detector and pitch-fit samples."""
    frames_path, people_path = directory / 'raw_frames.csv.gz', directory / 'raw_people.csv.gz'
    frame_log = timed_table(frames_path, frame_stamp, True) if frame_stamp is not None else None
    people_log = timed_table(people_path, people_stamp, True) if people_stamp is not None else None
    edges = np.linspace(0, duration, min(24, max(1, int(np.ceil(duration / 15)))) + 1)
    bins = []
    for start, end in zip(edges, edges[1:]):
        item = {'start': start, 'end': end}
        if frame_log is not None:
            f = frame_log.iloc[frame_log.index.searchsorted(start*hz):frame_log.index.searchsorted(end*hz)]
            item['samples'] = len(f)
            if {'calibration_attempted', 'calibration_valid'} <= set(f.columns):
                attempts = f[f.calibration_attempted.eq(True)]
                fits = attempts[attempts.calibration_valid.eq(True)]
                item.update(attempts=len(attempts), fits=len(fits))
                for field, key in [('rmse_px', 'error_px'), ('inliers', 'inliers')]:
                    if field in fits:
                        item[key] = fits[field].mean()
        if people_log is not None:
            p = people_log.iloc[people_log.index.searchsorted(start*hz):people_log.index.searchsorted(end*hz)]
            item['boxes'] = len(p)
            if 'conf' in p:
                item['confidence'] = p.conf.mean()
            if 'cls' in p:
                item.update(outfield=int(p.cls.eq(2).sum()), keepers=int(p.cls.eq(1).sum()),
                            referees=int(p.cls.eq(3).sum()))
        bins.append(item)
    return S.clean_json(bins)


@router.get('/api/studio/matches/{identifier}/diagnostics')
def diagnostics(identifier: str):
    directory, manifest = _analysed(identifier)
    bins = []
    for index, part in enumerate(manifest.get('halves') or [identifier]):
        d = directory.parent / part
        origin = manifest.get('second_half_offset_s', 0) if index else 0
        m = S.read_json(d / 'manifest.json', {})
        hz, duration = m.get('sampling_hz'), m.get('duration_seconds')
        if not hz or not duration:
            continue
        remaining = manifest['duration_seconds'] - origin
        if manifest.get('halves') and not index:
            remaining = min(remaining, manifest['second_half_offset_s'])
        length = min(duration, remaining)
        if length <= 0:
            continue
        paths = [d / 'raw_frames.csv.gz', d / 'raw_people.csv.gz']
        stamps = [p.stat().st_mtime_ns if p.is_file() else None for p in paths]
        for b in diagnostic_bins(d, hz, length, *stamps):
            bins.append({**b, 'start': origin + b['start'], 'end': origin + b['end']})
    return {'bins': bins}


@router.get('/api/studio/matches/{identifier}/frames')
def frames(identifier: str, window: int = Query(0, ge=0), raw: bool = False, spatial: bool = False):
    d, m = _analysed(identifier)
    start, end = window * WINDOW, (window + 1) * WINDOW
    hz = m['sampling_hz']
    flipped = {p['player_id'] for p in m['players'] if p.get('direction') == 'left'}
    q = interval(d / 'tracks.csv.gz', start, end)
    rows, balls, detections = [], [], []
    # Coordinates on disk are attack-normalised per player. Put both sides
    # into one stadium coordinate system before displaying the pitch.
    if not q.empty:
        q = q[q.detected.eq(1)].copy()
        q.loc[q.calibration_valid.ne(1), ['x', 'y']] = np.nan
        mirror = q.player_id.isin(flipped)
        q.loc[mirror, 'x'] = 105 - q.loc[mirror, 'x']
        q.loc[mirror, 'y'] = 68 - q.loc[mirror, 'y']
        cols = ['time_s','player_id','x','y','bbox_x','bbox_y','bbox_w','bbox_h','confidence','track_id']
        rows = q.reindex(columns=cols).round(3).to_numpy().tolist()
    b = interval(d / 'ball.csv.gz', start, end)
    if not b.empty:
        balls = b.reindex(columns=['time_s','x','y','cx','cy','interpolated','ball_segment','view_shot']).round(3).to_numpy().tolist()
    raw_available = False
    fits = []
    if raw or spatial:
        offset = m.get('second_half_offset_s', 0)
        for i, part in enumerate(m.get('halves') or [identifier]):
            origin = offset if i else 0
            local_hz = S.read_json(d.parent / part / 'manifest.json', {}).get('sampling_hz', hz)
            path = d.parent / part / 'raw_people.csv.gz'
            if origin >= end or (not i and offset and start >= offset):
                continue
            lo, hi = (start-origin)*local_hz, (end-origin)*local_hz
            if raw:
                raw_available |= path.is_file()
                data = interval(path, lo, hi, True)
                if not data.empty:
                    data['time_s'] = origin + data['sample'] / local_hz
                    detections.extend(data[['time_s','track','cls','bbox_x','bbox_y','bbox_w','bbox_h','conf']]
                                      .round(3).to_numpy().tolist())
            if spatial:
                data = interval(path.with_name('raw_frames.csv.gz'), lo-1, hi, True)
                previous = None
                for f in data.itertuples():
                    if f.calibration_valid:
                        h = np.array([getattr(f, f'h{k}') for k in range(9)]).reshape(3,3)
                        if np.isfinite(h).all() and abs(np.linalg.det(h)) > 1e-12:
                            previous = (f.shot, f.sample, np.linalg.inv(h).ravel().tolist(), f.inliers, f.rmse_px)
                    elif f.calibration_attempted:
                        previous = None
                    if previous and f.sample >= lo and previous[0] == f.shot and f.sample-previous[1] <= 1:
                        fits.append([origin + f.sample/local_hz, *previous[2:]])
    return S.clean_json({'players': rows, 'ball': balls, 'detections': detections, 'raw_available': raw_available,
                         'calibration': fits})


def analyse_upload(identifier, source, title, progress):
    import imageio_ffmpeg
    from .match_pipeline import analyse
    d = source.parent
    video = d / 'replay.mp4'
    try:
        progress(.01, 'Preparing browser replay')
        # Normalise the timeline as well as the container. Browser playback and
        # OpenCV then decode the same frames, including phone footage with VFR.
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-loglevel', 'error', '-i', str(source),
                   '-map', '0:v:0', '-map', '0:a:0?', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                   '-fps_mode', 'cfr', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast',
                   '-crf', '18', '-c:a', 'aac', '-movflags', '+faststart', str(video)]
        if subprocess.run(command, stderr=subprocess.DEVNULL).returncode:
            raise ValueError('Could not decode this video. Try a playable video file.')
        source.unlink()
        analyse(identifier, video, title=title, meta={'source': 'Uploaded video', 'match_id': identifier},
                progress=lambda f, msg: progress(.03 + .97 * f, msg))
        (d / '.uploading').unlink()
        return {'dataset_id': identifier}
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise


@router.post('/api/studio/uploads', status_code=202)
async def upload(request: Request, filename: str = Query(..., min_length=1, max_length=255)):
    from .app import start_job
    if request.headers.get('content-type') != 'application/octet-stream':
        raise HTTPException(415, 'Send the video file as binary data.')
    identifier = 'upload-' + uuid.uuid4().hex
    # Only ever clean up the private, newly-created directory for this request.
    d = S.DATA / 'datasets' / identifier
    d.mkdir(parents=True, exist_ok=False)
    source = d / 'incoming.video'
    try:
        (d / '.uploading').touch()
        with source.open('xb') as f:
            async for chunk in request.stream():
                f.write(chunk)
            if not f.tell():
                raise ValueError('Choose a non-empty video.')
        job = start_job('match-upload', analyse_upload, identifier=identifier, source=source,
                        title=Path(filename).stem or 'Uploaded match')
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return {**job, 'dataset_id': identifier}
