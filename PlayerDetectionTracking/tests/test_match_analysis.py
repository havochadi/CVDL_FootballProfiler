"""Group A's tests: the camera-cut detector and the detector the pipeline loads (no GPU or match data)."""
import numpy as np

from football_profiler.match_analysis import CutDetector


def test_cut_detector_fires_on_shot_changes_only():
    detect = CutDetector()
    grass = np.zeros((360, 640, 3), np.uint8); grass[:] = (40, 140, 40)
    crowd = np.zeros((360, 640, 3), np.uint8); crowd[:] = (30, 30, 160)
    assert detect(grass) is False
    assert not detect(grass.copy())
    assert detect(crowd)


def test_the_retrained_football_detector_is_the_only_detector_the_pipeline_needs(tmp_path, monkeypatch):
    import inspect
    from football_profiler import football_models as FM
    from football_profiler import match_analysis as MA
    monkeypatch.setenv('PITCHPROFILE_WEIGHTS', str(tmp_path))
    assert FM.player_weights() == tmp_path / FM.PLAYER_WEIGHTS != tmp_path / FM.ROBOFLOW_PLAYER_WEIGHTS
    assert set(FM.availability()) == {'player_detector', 'pitch_keypoints', 'pitch_keypoint_code'}
    assert not FM.availability()['player_detector']
    FM.player_weights().parent.mkdir(parents=True)
    FM.player_weights().write_bytes(b'')
    assert FM.availability()['player_detector']            # no ball-only detector is asked for
    assert 'ball_detector' not in inspect.getsource(MA.detection_pass)
