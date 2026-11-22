"""Manual team allocation: a reviewer picks players and says which team each one belongs to.

Kit colours decide the teams automatically, and that fails when the kits are alike or striped. A reviewer's
choice is stored per raw tracklet in the half's team_overrides.json and applied inside the pipeline, right
after the kit clustering and before attack directions, events, identities and statistics are derived, so
everything downstream follows the choice.

The raw tracklet ids belong to one detection run. If the detections are produced again the stored choices no
longer describe the same people, so they are ignored (and the studio says so) instead of being applied wrongly.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import storage as S
from .match_api import _analysed

router = APIRouter()
TEAMS = ('A', 'B', 'referee')


def path(directory):
    return directory / 'team_overrides.json'


def load(directory):
    data = S.read_json(path(directory), {})
    return data if isinstance(data, dict) else {}


def usable(data, meta):
    """The stored choices describe this run's tracklets only while its detections are the ones they were made on."""
    return bool(data.get('tracklets')) and data.get('raw') == (meta or {}).get('created')


def apply(directory, t, meta=None):
    """Put the reviewer's team on each marked tracklet of the tracklet table `t` (index: tracklet id)."""
    data = load(directory)
    if not usable(data, meta):
        return t
    marks = {tr: team for tr, team in data['tracklets'].items() if tr in t.index and team in TEAMS}
    if not marks:
        return t
    t = t.copy()
    for tr, team in marks.items():
        if team == 'referee':
            t.loc[tr, 'team'] = 'referee'
            t.loc[tr, 'role'] = 'referee'
        else:
            t.loc[tr, 'team'] = team
            if t.loc[tr, 'role'] == 'referee':
                t.loc[tr, 'role'] = 'player'
        if 'team_confidence' in t:
            t.loc[tr, 'team_confidence'] = 1.0
    return t


def status(directory, meta=None):
    data = load(directory)
    n = len(data.get('tracklets') or {})
    return {'tracklets': n, 'stale': bool(n) and not usable(data, meta)}


def tracklets_of(identifier, segments):
    """The raw tracklets that make up the given footage segments, the way the last analysis joined them."""
    from . import match_events as ME
    from . import match_pipeline as MP
    d = S.dataset_dir(identifier)
    track_ev = MP.track_evidence(d) if MP.use_identity_model() else {}
    people = MP.stages(identifier, keepers=MP.keeper_tracks(track_ev) if track_ev else None)[3]
    wanted = set(segments)
    return [tr for tr, seg in ME.stitch(people).items() if seg in wanted]


def record(identifier, wanted):
    """Store {segment: team or 'auto'} for one half as tracklet marks; 'auto' removes a mark."""
    d = S.dataset_dir(identifier)
    meta = S.read_json(d / 'analysis.json', {})
    data = load(d)
    if not usable(data, meta):
        data = {'tracklets': {}}
    marks = dict(data.get('tracklets') or {})
    by_team = {}
    for segment, team in wanted.items():
        by_team.setdefault(team, []).append(segment)
    for team, segments in by_team.items():
        for tracklet in tracklets_of(identifier, segments):
            if team == 'auto':
                marks.pop(tracklet, None)
            else:
                marks[tracklet] = team
    S.write_json(path(d), {'raw': meta.get('created'), 'tracklets': marks, 'updated': S.now()})
    return len(marks)


def split_by_half(identifier, assignments):
    """{half id: {segment: team}} for a recording's players, in each half's own kit groups."""
    from . import match_api as MA
    from . import match_merge as MM
    d, m = _analysed(identifier)
    known = MA._identity_segments(d)
    out = {}
    for player, team in assignments.items():
        if player not in known:
            raise ValueError(f'Unknown player {player}')
        if not m.get('halves'):
            out.setdefault(identifier, {}).update({s: team for s in known[player]})
            continue
        parts, kits = MM.half_segments(identifier, player)
        for half_id, (segments, half) in parts.items():
            mine = team if team in ('referee', 'auto') else MM.half_player_id(team + '-0', half, kits).split('-')[0]
            out.setdefault(half_id, {}).update({s: mine for s in segments})
    return out


def run(identifier, assignments, progress=lambda *a: None):
    """Job body: store the choices, then re-run the CPU stages of the changed halves and rebuild the match."""
    from . import match_api as MA
    by_half = split_by_half(identifier, assignments)
    halves = sorted(by_half)
    for i, half in enumerate(halves):
        progress(.02 + .25 * i / max(len(halves), 1), f'Locating the chosen players in {half}')
        record(half, by_half[half])
    MA._reanalyse(identifier, set(halves), lambda f, msg: progress(.3 + .7 * f, msg))
    return {'dataset_id': identifier}


def reset(identifier, progress=lambda *a: None):
    """Job body: forget every manual team choice of the recording and re-run its CPU stages."""
    from . import match_api as MA
    d, m = _analysed(identifier)
    halves = m.get('halves') or [identifier]
    for half in halves:
        file = path(S.dataset_dir(half))
        if file.is_file():
            file.unlink()
    MA._reanalyse(identifier, set(halves), progress)
    return {'dataset_id': identifier}


class TeamAssignments(BaseModel):
    assignments: dict[str, Literal['A', 'B', 'referee', 'auto']] = Field(min_length=1, max_length=80)


@router.get('/api/studio/matches/{identifier}/teams')
def teams(identifier: str):
    d, m = _analysed(identifier)
    rows = {}
    for half in (m.get('halves') or [identifier]):
        hd = S.dataset_dir(half)
        rows[half] = status(hd, S.read_json(hd / 'analysis.json', {}))
    return {'halves': rows, 'manual': sum(r['tracklets'] for r in rows.values()),
            'stale': any(r['stale'] for r in rows.values())}


@router.post('/api/studio/matches/{identifier}/teams')
def assign(identifier: str, payload: TeamAssignments):
    from .app import start_job
    d, m = _analysed(identifier)
    if m.get('source') == 'Uploaded video' and not (d / 'identities.json').is_file():
        raise HTTPException(409, 'This recording has no analysed players yet.')
    try:
        split_by_half(identifier, payload.assignments)        # reject unknown players before queueing the job
    except ValueError as e:
        raise HTTPException(400, str(e))
    return start_job('team-update', run, identifier=identifier, assignments=payload.assignments)


@router.post('/api/studio/matches/{identifier}/teams/reset')
def forget(identifier: str):
    from .app import start_job
    _analysed(identifier)
    return start_job('team-reset', reset, identifier=identifier)
