import gzip
import json

import numpy as np
import pandas as pd

from football_profiler import storage as S
from football_profiler import studio_insights as SI


def write_csv(path, frame):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        frame.to_csv(f, index=False)


def make_half(identifier, samples=300, hz=12.5):
    folder = S.dataset_dir(identifier, create=True)
    S.write_json(folder / 'manifest.json', {'id': identifier, 'analysis': 'full-match-1', 'video': 'v.mp4',
                                            'sampling_hz': hz, 'duration_seconds': samples / hz})
    S.write_json(folder / 'analysis.json', {'detection': {'wall_seconds': 10.0, 'frames_per_second': 30.0,
                                                          'player_weights': '/w/detector_v3/yolov8x_football/weights/best.pt'}})
    index = np.arange(samples)
    write_csv(folder / 'raw_frames.csv.gz', pd.DataFrame({
        'sample': index, 'shot': index // 100, 'calibration_attempted': index % 2 == 0,
        'calibration_valid': (index % 2 == 0) & (index < 200), 'inliers': 9, 'rmse_px': 2.0}))
    rows = []
    for s in index:
        for k in range(5):
            rows.append((s, f't{k}', 2, 0.8, 80 + k))
        rows.append((s, 'gk', 1, 0.6, 90))
        rows.append((s, 'ref', 3, 0.9, 85))
    write_csv(folder / 'raw_people.csv.gz', pd.DataFrame(rows, columns=['sample', 'track', 'cls', 'conf', 'bbox_h']))
    write_csv(folder / 'raw_ball.csv.gz', pd.DataFrame({'sample': index[::2], 'conf': .5, 'cx': 1, 'cy': 1, 'w': 5, 'h': 5, 'source': 'x'}))
    return folder


def test_half_metrics_count_players_on_pitch_view_frames_only(isolated_data):
    folder = make_half('half')
    m = SI.half_metrics(folder)
    assert m['samples'] == 300 and m['minutes'] == 1
    assert m['players_per_frame']['mean'] == 6          # five outfield players and a goalkeeper; referees are not counted
    assert m['class_counts'] == {'goalkeeper': 300, 'player': 1500, 'referee': 300}
    assert abs(m['pitch']['valid_share'] - 100 / 150) < 1e-3 and m['pitch']['attempted'] == 150
    assert m['cuts'] == 2 and sum(m['cuts_per_minute']) == 2
    assert m['tracklets'] == 6 and m['tracklet_mean_s'] == 300 / 12.5
    assert sum(m['confidence_hist']) == 1800 and m['weights'] == 'yolov8x_football'
    assert m['ball_candidate_share'] == 1.0     # candidates sit on every even sample, which are the pitch-view ones


def test_a_recording_is_measured_from_its_halves_and_cached_until_a_file_changes(client, isolated_data):
    make_half('m-h1'), make_half('m-h2')
    S.write_json(S.dataset_dir('m', create=True) / 'manifest.json', {
        'id': 'm', 'analysis': 'full-match-1', 'whole_match': True, 'video': 'v.mp4', 'halves': ['m-h1', 'm-h2'],
        'duration_seconds': 48, 'players': [{'player_id': 'A-7', 'jersey': 7, 'team_key': 'A', 'visible_seconds': 30, 'role': 'Outfield player'},
                                            {'player_id': 'B-X1', 'jersey': None, 'team_key': 'B', 'visible_seconds': 10, 'role': 'Outfield player'}]})
    S.write_json(S.dataset_dir('m') / 'events.json', {'events': [
        {'type': 'pass', 'team': 'A', 'time_s': 5, 'identity': 'A-7', 'source': 'rules'},
        {'type': 'tackle', 'team': 'B', 'time_s': 400, 'identity': None, 'source': 'action_spotter'}]})
    S.write_json(S.dataset_dir('m') / 'match_stats.json', {'players': [], 'teams': []})
    rows = client.get('/api/studio/insights/corpus').json()['recordings']
    assert [r['id'] for r in rows] == ['m'] and len(rows[0]['halves']) == 2
    assert rows[0]['identity']['named_share'] == 0.75 and rows[0]['identity']['with_number'] == 1
    assert rows[0]['events']['by_type'] == {'pass': {'video': 0, 'rules': 1}, 'tackle': {'video': 1, 'rules': 0}}
    assert rows[0]['events']['credited_share'] == 0.5 and 'players' not in rows[0]
    detail = client.get('/api/studio/insights/recordings/m').json()
    assert detail['players'][0]['id'] == 'A-7'
    cache = json.loads((isolated_data / SI.CACHE_NAME).read_text(encoding='utf-8'))
    assert 'm' in cache['entries']
    # a changed source file invalidates the cached entry
    stamp = cache['entries']['m']['stamp']
    S.write_json(S.dataset_dir('m') / 'events.json', {'events': []})
    assert SI._stamp(S.dataset_dir('m'), ['m-h1', 'm-h2']) != stamp
    assert client.get('/api/studio/insights/recordings/m').json()['events']['total'] == 0


def test_unknown_recordings_and_missing_comparisons_are_handled(client, isolated_data, tmp_path, monkeypatch):
    monkeypatch.setattr(S, 'EVIDENCE', tmp_path / 'evidence')
    assert client.get('/api/studio/insights/recordings/nothing').status_code == 404
    assert client.get('/api/studio/insights/retraining').json() == {}
    assert client.get('/api/studio/insights/corpus').json() == {'recordings': []}
