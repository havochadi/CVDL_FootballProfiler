import importlib

import pandas as pd

from football_profiler import storage as S


def test_match_statistics_use_only_the_video_analysis(client, sample_dataset, monkeypatch):
    from football_profiler import match_context as MC

    identifier, _, manifest, _ = sample_dataset
    folder = S.dataset_dir(identifier)
    manifest = {**manifest, 'analysis': 'full-match-1'}
    S.write_json(folder / 'manifest.json', manifest)
    reference = {'type': 'shot', 'time_s': .7, 'team': 'B'}
    for filename in ('provider_events.json', 'match_events.json', 'aligned_events.json'):
        S.write_json(folder / filename, {'events': [reference]})
    S.write_json(MC.cache_path(manifest), {'event_id': 'reference', 'teams': [
        {'id': 'club', 'name': 'Historical team', 'score': 9, 'players': [],
         'statistics': {'shots': 99, 'possession_share': .99}}]})

    def offline(*args, **kwargs):
        raise AssertionError('Match statistics must work offline')
    monkeypatch.setattr(MC, 'urlopen', offline)
    team = {'team': 'A', 'possession_share': .6,
            'on_ball': {'passes': 1, 'shots': 0, 'carries': 0, 'time_on_ball_s': .3}}
    url = f'/api/studio/matches/{identifier}'
    empty = client.get(url).json()
    assert empty['team_stats'] == [] and empty['events'] == []
    S.write_json(folder / 'match_stats.json', {'teams': [team]})
    S.write_json(folder / 'events.json', {'events': [
        {'type': 'pass', 'source': 'rules', 'time_s': .2, 'team': 'A'}]})
    result = client.get(url).json()
    assert result['team_stats'] == [team]
    assert [(e['type'], e['model'], e['team']) for e in result['events']] == [('pass', 'rules', 'A')]


def test_frame_window_uses_one_pitch_orientation_and_preserves_gaps(client, sample_dataset):
    identifier, _, _, tracks = sample_dataset
    folder = S.dataset_dir(identifier)
    m = S.read_json(folder / 'manifest.json')
    m.update(analysis='full-match-1', video='replay.mp4')
    m['players'][0]['direction'] = 'left'
    S.write_json(folder / 'manifest.json', m)
    tracks.loc[1, 'calibration_valid'] = 0
    tracks.loc[2, 'detected'] = 0
    later = tracks.iloc[[0]].assign(time_s=12)
    S.save_tracks(identifier, pd.concat([tracks, later]))
    url = f'/api/studio/matches/{identifier}/frames'
    frame = client.get(url).json()
    assert frame['players'][0][:4] == [0, 'p1', 75, 34]
    assert frame['players'][1][2:4] == [None, None]
    assert .2 not in [row[0] for row in frame['players']]
    assert len(client.get(url, params={'window': 1}).json()['players']) == 1
    assert client.get(url, params={'window': 2}).json()['players'] == []


def test_camera_fit_only_carries_one_sample_within_a_shot(client, sample_dataset):
    identifier = sample_dataset[0]
    folder = S.dataset_dir(identifier)
    m = S.read_json(folder / 'manifest.json')
    S.write_json(folder / 'manifest.json', {**m, 'analysis': 'full-match-1'})
    data = pd.DataFrame({'sample': range(4), 'shot': [1,1,2,2], 'calibration_attempted': [1,0,0,1],
                         'calibration_valid': [1,0,0,0], 'inliers': [7,0,0,0], 'rmse_px': [1.5,0,0,0]})
    for i in range(9):
        data[f'h{i}'] = int(i in (0, 4, 8))
    data.to_csv(folder / 'raw_frames.csv.gz', index=False)
    r = client.get(f'/api/studio/matches/{identifier}/frames?spatial=true')
    assert [fit[0] for fit in r.json()['calibration']] == [0, .1]


def test_diagnostics_align_halves_and_keep_missing_evidence_distinct(client, sample_dataset):
    identifier = sample_dataset[0]
    folder = S.dataset_dir(identifier)
    m = S.read_json(folder / 'manifest.json')
    halves = ['test-first', 'test-second']
    S.write_json(folder / 'manifest.json', {**m, 'analysis': 'full-match-1', 'halves': halves,
                                            'second_half_offset_s': 15, 'duration_seconds': 45})
    first, second = (folder.parent / half for half in halves)
    for d, hz in [(first, 2), (second, 4)]:
        d.mkdir()
        S.write_json(d / 'manifest.json', {'sampling_hz': hz, 'duration_seconds': 30})
    pd.DataFrame({'sample': [0, 1, 30], 'calibration_attempted': [1, 1, 1],
                  'calibration_valid': [1, 0, 1], 'inliers': [9, 0, 1],
                  'rmse_px': [1.5, 27., 10.]}).to_csv(first / 'raw_frames.csv.gz', index=False)
    pd.DataFrame({'sample': [60, 60], 'conf': [.8, .6], 'cls': [2, 3]}).to_csv(
        second / 'raw_people.csv.gz', index=False)
    bins = client.get(f'/api/studio/matches/{identifier}/diagnostics').json()['bins']
    assert [(b['start'], b['end']) for b in bins] == [(0, 15), (15, 30), (30, 45)]
    assert bins[0] == {'start': 0, 'end': 15, 'samples': 2, 'attempts': 2,
                       'fits': 1, 'error_px': 1.5, 'inliers': 9}
    assert bins[1]['boxes'] == 0 and bins[1]['confidence'] is None
    assert 'attempts' not in bins[1] and 'boxes' not in bins[0]
    assert bins[2]['boxes'] == 2 and bins[2]['confidence'] == .7
    assert bins[2]['outfield'] == bins[2]['referees'] == 1


def test_video_upload_isolated_until_job_finishes(client, monkeypatch):
    application = importlib.import_module('football_profiler.app')
    queued = {}
    def capture(kind, func, **kwargs):
        queued.update(kwargs)
        return {'job_id': 'pending'}
    monkeypatch.setattr(application, 'start_job', capture)
    response = client.post('/api/studio/uploads?filename=clip.mp4', content=b'video bytes',
                           headers={'Content-Type': 'application/octet-stream'})
    assert response.status_code == 202
    assert queued['source'].read_bytes() == b'video bytes'
    assert queued['source'].parent.name == response.json()['dataset_id']
    assert queued['title'] == 'clip'
    S.write_json(queued['source'].parent / 'manifest.json', {'id': queued['identifier'], 'analysis':'full-match-1',
                                                           'video':'replay.mp4','source':'Uploaded video'})
    assert client.get('/api/studio/matches').json() == []
    assert client.post('/api/studio/uploads?filename=empty', content=b'',
                       headers={'Content-Type':'application/octet-stream'}).status_code == 400


def test_possession_spells_are_saved_with_their_true_duration_and_served(client, sample_dataset):
    from football_profiler import match_pipeline as MP

    identifier, _, manifest, _ = sample_dataset
    folder = S.dataset_dir(identifier)
    S.write_json(folder / 'manifest.json', {**manifest, 'analysis': 'full-match-1'})
    url = f'/api/studio/matches/{identifier}/possession'
    assert client.get(url).json() == {'available': False, 'spells': []}          # an analysis made before the file existed
    spells = pd.DataFrame([
        {'start_s': 5.0, 'duration_s': 2.08, 'team': 'B'},
        {'start_s': 1.0, 'duration_s': 0.08, 'team': 'A'},                       # a one-sample spell still lasts a sample
        {'start_s': 9.0, 'duration_s': 1.0, 'team': 'Unassigned'},               # not a kit group: left out
    ])
    MP.write_possession(folder, spells)
    saved = client.get(url).json()
    assert saved['available'] is True
    assert saved['spells'] == [[1.0, 1.08, 'A'], [5.0, 7.08, 'B']]               # sorted; end = start + duration, so the sums are exact
    MP.write_possession(folder, pd.DataFrame(columns=['start_s', 'duration_s', 'team']))
    assert client.get(url).json() == {'available': True, 'spells': []}


def test_player_timeline_ends_on_the_saved_whole_match_figures(client, sample_dataset):
    import numpy as np
    from football_profiler import match_stats as MS
    from football_profiler import studio_timeline as T

    identifier, _, manifest, _ = sample_dataset
    folder = S.dataset_dir(identifier)
    hz = 12.5
    rows = []
    def walk(player, track, start, seconds, speed_ms):
        for k in range(int(seconds * hz)):
            frame = int(start * hz) + k
            rows.append({'frame': frame, 'time_s': frame / hz, 'player_id': player, 'track_id': track,
                         'x': 10 + speed_ms * k / hz, 'y': 20.0})
    walk('A-7', 'seg-1', 0, 20, 5.0)                          # 18 km/h: no sprint
    walk('A-7', 'seg-2', 40, 20, 5.0)                         # seen again after a 20 s gap
    walk('B-9', 'seg-3', 5, 6, 8.0)                           # 28.8 km/h for 6 s: one sprint
    tracks = pd.DataFrame(rows)
    tl = T.build_timeline(tracks, hz, 60.0, 10.0)
    assert tl['players']['A-7']['visible_s'][-1] == 40         # the gap is not time on screen
    assert tl['players']['A-7']['visible_s'][2] == 20 and tl['players']['A-7']['visible_s'][3] == 20
    for pid, pr in tracks.groupby('player_id'):
        rows_mine = pr.assign(segment=pr.track_id, sample=pr.frame, team='A')
        want = MS.physical(rows_mine, hz)
        got = tl['players'][pid]
        assert abs(got['distance_m'][-1] - want['distance_m']) <= .5
        assert got['sprints'][-1] == want['sprints']
        assert abs(got['top_speed_kmh'][-1] - want['top_speed_kmh']) < .06 and want['top_speed_kmh'] is not None
        assert got['top_speed_kmh'][0] is None                   # nothing measured at the first moment
        assert got['distance_m'] == sorted(got['distance_m'])  # a running total never goes down
    assert tl['players']['B-9']['sprints'][-1] == 1 and tl['players']['A-7']['sprints'][-1] == 0
    assert tl['players']['A-7']['distance_m'][1] < tl['players']['A-7']['distance_m'][-1]
    assert tl['step_s'] == 10.0 and len(tl['players']['A-7']['visible_s']) == 7

    S.write_json(folder / 'manifest.json', {**manifest, 'analysis': 'full-match-1', 'sampling_hz': hz, 'duration_seconds': 60.0})
    tracks.to_csv(folder / 'tracks.csv.gz', index=False, compression='gzip')
    served = client.get(f'/api/studio/matches/{identifier}/timeline').json()
    assert served['players']['B-9']['sprints'][-1] == 1
    assert (folder / 'player_timeline.json').is_file()                  # kept for the next request
    assert client.get(f'/api/studio/matches/{identifier}/timeline').json() == served
