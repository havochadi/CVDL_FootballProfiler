import pandas as pd
import pytest

from football_profiler import storage as S
from football_profiler import team_edit as TE


def table():
    return pd.DataFrame({'team': ['A', 'A', 'B', 'referee', None], 'role': ['player', 'player', 'player', 'referee', 'goalkeeper'],
                         'team_confidence': [.4, .5, .6, 1., None]}, index=['t1', 't2', 't3', 't4', 't5'])


def store(tmp_path, marks, raw='run-1'):
    S.write_json(TE.path(tmp_path), {'raw': raw, 'tracklets': marks})


def test_marked_tracklets_take_the_reviewers_team_and_role(tmp_path):
    store(tmp_path, {'t1': 'B', 't3': 'referee', 't4': 'A', 'missing': 'A'})
    out = TE.apply(tmp_path, table(), {'created': 'run-1'})
    assert out.loc['t1', 'team'] == 'B' and out.loc['t1', 'role'] == 'player'
    assert (out.loc['t3', 'team'], out.loc['t3', 'role']) == ('referee', 'referee')
    # a person the detector called a referee becomes a player of the chosen team
    assert (out.loc['t4', 'team'], out.loc['t4', 'role']) == ('A', 'player')
    assert out.loc['t1', 'team_confidence'] == 1 and out.loc['t2', 'team'] == 'A'
    assert table().loc['t1', 'team'] == 'A'                       # the input table is not modified


def test_choices_are_ignored_once_the_detections_were_produced_again(tmp_path):
    store(tmp_path, {'t1': 'B'})
    out = TE.apply(tmp_path, table(), {'created': 'run-2'})
    assert out.loc['t1', 'team'] == 'A'
    assert TE.status(tmp_path, {'created': 'run-2'}) == {'tracklets': 1, 'stale': True}
    assert TE.status(tmp_path, {'created': 'run-1'}) == {'tracklets': 1, 'stale': False}
    assert TE.apply(tmp_path / 'nothing-here', table(), {'created': 'run-1'}).equals(table())


def test_recording_a_choice_adds_it_and_automatic_removes_it(tmp_path, monkeypatch):
    half = S.dataset_dir('half', create=True)
    S.write_json(half / 'analysis.json', {'created': 'run-1'})
    seen = []
    monkeypatch.setattr(TE, 'tracklets_of', lambda identifier, segments: seen.append(set(segments)) or sorted(f'{s}-t' for s in segments))
    assert TE.record('half', {'s1': 'B', 's2': 'B', 's3': 'referee'}) == 3
    assert TE.load(half)['tracklets'] == {'s1-t': 'B', 's2-t': 'B', 's3-t': 'referee'}
    assert TE.record('half', {'s2': 'auto'}) == 2
    assert set(TE.load(half)['tracklets']) == {'s1-t', 's3-t'}
    # choices made on an older detection run are dropped, not mixed with new ones
    S.write_json(half / 'analysis.json', {'created': 'run-2'})
    assert TE.record('half', {'s9': 'A'}) == 1
    assert TE.load(half)['raw'] == 'run-2' and TE.load(half)['tracklets'] == {'s9-t': 'A'}


@pytest.fixture
def whole(isolated_data):
    for identifier, extra in [('match', {'whole_match': True, 'halves': ['match-h1', 'match-h2'],
                                          'kit_mapping_second_half': {'A': 'B', 'B': 'A'}}),
                              ('match-h1', {}), ('match-h2', {})]:
        folder = S.dataset_dir(identifier, create=True)
        S.write_json(folder / 'manifest.json', {'id': identifier, 'analysis': 'full-match-1', **extra})
    S.write_json(S.dataset_dir('match') / 'identities.json', {'segments': {
        'h1:seg-a': {'identity': 'A-7'}, 'h1:seg-b': {'identity': 'A-7'}, 'h2:seg-c': {'identity': 'A-7'},
        'h1:seg-d': {'identity': 'B-9'}}})
    return isolated_data


def test_a_whole_match_choice_reaches_each_half_in_that_halfs_kit_group(whole):
    out = TE.split_by_half('match', {'A-7': 'A', 'B-9': 'referee'})
    # kit groups are swapped in the second half, so whole-match team A is that half's team B
    assert out['match-h1'] == {'seg-a': 'A', 'seg-b': 'A', 'seg-d': 'referee'}
    assert out['match-h2'] == {'seg-c': 'B'}
    assert TE.split_by_half('match', {'A-7': 'auto'})['match-h2'] == {'seg-c': 'auto'}
    with pytest.raises(ValueError):
        TE.split_by_half('match', {'A-99': 'B'})


def test_the_endpoint_rejects_unknown_players_and_queues_a_job(client, whole, monkeypatch):
    queued = []
    from football_profiler import app as application
    monkeypatch.setattr(application, 'start_job', lambda kind, func, **kw: queued.append((kind, kw)) or {'job_id': 'j1'})
    bad = client.post('/api/studio/matches/match/teams', json={'assignments': {'A-99': 'B'}})
    assert bad.status_code == 400 and not queued
    wrong = client.post('/api/studio/matches/match/teams', json={'assignments': {'A-7': 'C'}})
    assert wrong.status_code == 422
    ok = client.post('/api/studio/matches/match/teams', json={'assignments': {'A-7': 'B'}})
    assert ok.status_code == 200 and queued == [('team-update', {'identifier': 'match', 'assignments': {'A-7': 'B'}})]
    state = client.get('/api/studio/matches/match/teams').json()
    assert state['manual'] == 0 and set(state['halves']) == {'match-h1', 'match-h2'}


def test_the_job_stores_each_half_then_reanalyses_and_rebuilds(whole, monkeypatch):
    stored, rebuilt = [], []
    monkeypatch.setattr(TE, 'record', lambda half, wanted: stored.append((half, wanted)) or 1)
    from football_profiler import match_api as MA
    monkeypatch.setattr(MA, '_reanalyse', lambda identifier, halves, progress: rebuilt.append((identifier, halves)) or {'ok': 1})
    assert TE.run('match', {'A-7': 'B'}) == {'dataset_id': 'match'}
    assert stored == [('match-h1', {'seg-a': 'B', 'seg-b': 'B'}), ('match-h2', {'seg-c': 'A'})]
    assert rebuilt == [('match', {'match-h1', 'match-h2'})]
