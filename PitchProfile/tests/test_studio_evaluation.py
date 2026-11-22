from football_profiler import storage as S
from football_profiler.studio_research import collect


def test_corpus_uses_whole_recording_once_and_retains_unpaired_sources(client, isolated_data):
    for identifier, extra in [('whole', {'whole_match': True, 'halves': ['first', 'second']}),
                              ('first', {}), ('second', {}), ('standalone', {'half': 1}),
                              ('uploaded', {'source': 'Uploaded video'})]:
        folder = S.dataset_dir(identifier, create=True)
        S.write_json(folder / 'manifest.json', {'id': identifier, 'analysis': 'full-match-1',
                                                'video': 'replay.mp4', **extra})
    by_id = {r['id']: r for r in client.get('/api/studio/corpus').json()['runs']}
    assert {k: v['scope'] for k, v in by_id.items()} == {'whole': 'match', 'standalone': 'half',
                                                         'uploaded': 'upload'}
    assert by_id['whole']['throughput'] is None and by_id['whole']['identity_share'] is None


def test_study_reads_logged_epochs_and_handles_absent_benchmarks(tmp_path):
    run = tmp_path / 'weights/detector_v3/yolov8x_football'
    run.mkdir(parents=True)
    (run / 'results.csv').write_text('epoch,train/box_loss,val/box_loss,metrics/mAP50(B),metrics/mAP50-95(B)\n'
                                     '1,2,1.5,.7,.5\n2,NaN,3,.9,.6\n')
    result = collect(tmp_path / 'evidence', tmp_path / 'weights')
    assert result['detector_epochs']['yolov8x_football'] == [[1, 2, 1.5, .7, .5]]
    assert not result['spotter'] and not result['detector']
