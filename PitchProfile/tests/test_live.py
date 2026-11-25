"""Live mode with a synthetic video and a fake engine: no GPU and no football models are needed."""
import time

import cv2
import numpy as np
import pytest

from football_profiler import live as L
from football_profiler import storage as S

RED, BLUE = (30, 30, 200), (200, 60, 30)               # BGR kit colours
W, H, FPS, FRAMES, CUT_AT = 320, 180, 25, 100, 50      # 4 s; a hard cut after 2 s


def make_clip(path):
    """Grass with four red and four blue 'players', then a different scene from frame 50 on."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), FPS, (W, H))
    boxes = []
    for i in range(8):
        x = 20 + i * 36
        boxes.append((x, 60, x + 22, 120))
    for n in range(FRAMES):
        frame = np.full((H, W, 3), (40, 120, 40) if n < CUT_AT else (160, 90, 40), np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(frame, (x1, y1), (x2, y2), RED if i % 2 == 0 else BLUE, -1)
        writer.write(frame)
    writer.release()
    return boxes


class FakeEngine:
    detector_name, device = 'fake', 'cpu'

    def __init__(self, boxes, delay=0.0):
        self.boxes, self.delay, self.resets, self.pitch = boxes, delay, 0, False

    def reset(self):
        self.resets += 1

    def step(self, frame):
        time.sleep(self.delay)
        rows = [[x1, y1, x2, y2, i + 1, .9, 2, 0] for i, (x1, y1, x2, y2) in enumerate(self.boxes)]
        return np.array(rows, np.float32), None

    def calibrate(self, frame):
        return None


def session(path, engine, *, speed=4.0, idle=60.0):
    return L.LiveSession(lambda: L.FileSource(path, speed=speed), lambda hz, pitch: engine,
                         label='clip', kind='library', pitch=False, idle_seconds=idle)


def wait(s, seconds=20):
    end = time.time() + seconds
    while not s.finished and time.time() < end:
        s.touch()
        time.sleep(.02)
    assert s.finished, s.status()


def test_cut_ends_tracks_and_two_teams_form(tmp_path):
    clip = tmp_path / 'clip.avi'
    boxes = make_clip(clip)
    engine = FakeEngine(boxes)
    s = session(clip, engine)
    wait(s)
    status = s.status()
    assert status['state'] == 'ended'
    assert status['samples'] + status['dropped'] == FRAMES // 2           # every second frame is a sample
    assert status['camera_cuts'] == 1 and engine.resets == 2               # the start and the cut
    assert sorted(status['players'].values()) == [0, 4, 4] and status['players']['unassigned'] == 0
    assert status['tracks_total'] == 16                                    # 8 tracks in each of the two shots
    jpeg = np.frombuffer(s.jpeg, np.uint8)
    assert cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape[1] == W              # smaller than the limit: kept as is


def test_team_labels_follow_the_kit_colours(tmp_path):
    clip = tmp_path / 'clip.avi'
    boxes = make_clip(clip)
    teams = L.TeamColours()
    img =np.full((H, W, 3), (40, 120, 40), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(img, (x1, y1), (x2, y2), RED if i % 2 == 0 else BLUE, -1)
    for i, box in enumerate(boxes):
        for _ in range(4):
            teams.observe(f's1-t{i + 1}', L.torso_colour(img, box), 0.0)
    teams.refresh(0.0)
    labels = [teams.label(f's1-t{i + 1}') for i in range(8)]
    assert labels[0::2] == [labels[0]] * 4 and labels[1::2] == [labels[1]] * 4 and labels[0] != labels[1]
    assert set(labels) == {'A', 'B'}


def test_samples_are_dropped_when_processing_is_slower_than_the_clock(tmp_path):
    clip = tmp_path / 'clip.avi'
    boxes = make_clip(clip)
    s = session(clip, FakeEngine(boxes, delay=.25), speed=1.0)             # 80 ms between samples, 250 ms of work
    time.sleep(2.2)
    s.touch()
    s.stop()
    wait(s)
    status = s.status()
    assert status['dropped'] > 0 and status['samples'] < 12
    assert status['lag_ms'] is not None and status['lag_ms'] > 100


def test_a_session_nobody_watches_stops_itself(tmp_path):
    clip = tmp_path / 'clip.avi'
    boxes = make_clip(clip)
    s = session(clip, FakeEngine(boxes), speed=1.0, idle=.4)
    time.sleep(1.5)                                                        # no status call, no viewer
    assert s.state == 'stopped' and 'nobody' in s.message.lower()


def test_an_unopenable_source_is_reported_not_raised(tmp_path):
    s = L.LiveSession(lambda: L.FileSource(tmp_path / 'missing.avi'), lambda hz, pitch: FakeEngine([]),
                      label='x', kind='library', pitch=False)
    wait(s)
    assert s.state == 'error' and 'could not be opened' in s.message


@pytest.fixture
def live_client(client, monkeypatch, tmp_path):
    monkeypatch.setattr(L, 'ensure_ready', lambda: None)
    clip_folder = S.dataset_dir('full-1', create=True)
    boxes = make_clip(clip_folder / 'clip.avi')
    S.write_json(clip_folder / 'manifest.json', {'id': 'full-1', 'analysis': 'full-match-1', 'video': 'clip.avi',
                                                 'title': 'Test half', 'duration_seconds': 4.0})
    monkeypatch.setattr(L, 'make_engine', lambda hz, pitch: FakeEngine(boxes))
    monkeypatch.setattr(L, '_session', None)
    yield client
    if L._session is not None:
        L._session.stop()
        L._session.thread.join(timeout=5)


def test_api_replays_a_library_match_and_serves_pictures(live_client):
    sources = live_client.get('/api/live/sources').json()
    assert [r['id'] for r in sources['library']] == ['full-1']
    assert live_client.get('/api/live/status').json() == {'state': 'idle'}
    started = live_client.post('/api/live/start', json={'kind': 'library', 'id': 'full-1', 'speed': 2, 'pitch': False})
    assert started.status_code == 202
    end = time.time() + 15
    status = live_client.get('/api/live/status').json()
    while status['state'] in ('starting', 'running') and time.time() < end:
        time.sleep(.1)
        status = live_client.get('/api/live/status').json()
    assert status['state'] == 'ended' and status['camera_cuts'] == 1
    frame = live_client.get('/api/live/frame.jpg')
    assert frame.status_code == 200 and frame.content[:2] == b'\xff\xd8'
    stopped = live_client.post('/api/live/stop').json()
    assert stopped['state'] == 'ended'


def test_api_streams_motion_jpeg(live_client):
    live_client.post('/api/live/start', json={'kind': 'library', 'id': 'full-1', 'speed': 1, 'pitch': False})
    with live_client.stream('GET', '/api/live/stream') as response:
        assert response.headers['content-type'].startswith('multipart/x-mixed-replace')
        chunk = b''
        for part in response.iter_bytes():
            chunk += part
            if chunk.count(b'--frame') >= 2:
                break
    assert b'Content-Type: image/jpeg' in chunk
    live_client.post('/api/live/stop')


def test_api_rejects_bad_input(live_client, monkeypatch):
    bad = [{'kind': 'url', 'url': 'C:/secret/file.mp4'}, {'kind': 'url', 'url': 'file:///etc/passwd'},
           {'kind': 'url', 'url': ''}, {'kind': 'library'}, {'kind': 'other'}]
    assert [live_client.post('/api/live/start', json=b).status_code for b in bad] == [422] * 5
    assert live_client.post('/api/live/start', json={'kind': 'library', 'id': 'nope'}).status_code == 404

    def missing():
        raise ValueError('Football models are missing (player_detector).')
    monkeypatch.setattr(L, 'ensure_ready', missing)
    response = live_client.post('/api/live/start', json={'kind': 'library', 'id': 'full-1'})
    assert response.status_code == 400 and 'Football models are missing' in response.json()['detail']
    assert L.STREAM_URL.match('rtsp://192.168.0.5/stream') and L.CAMERA_INDEX.match('0')


def _wait_state(client, wanted, seconds=15):
    end, status = time.time() + seconds, client.get('/api/live/status').json()
    while status['state'] not in wanted and time.time() < end:
        time.sleep(.1)
        status = client.get('/api/live/status').json()
    return status


def test_a_youtube_link_without_the_resolver_is_explained(live_client, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'yt_dlp', None)                       # as if it is not installed
    response = live_client.post('/api/live/start', json={'kind': 'url', 'url': 'https://www.youtube.com/watch?v=abc', 'pitch': False})
    assert response.status_code == 202
    status = _wait_state(live_client, ('error',))
    assert status['state'] == 'error' and 'yt-dlp' in status['message'] and 'web pages' in status['message']


def test_a_youtube_link_is_played_through_the_resolver(live_client, monkeypatch):
    clip = S.dataset_dir('full-1') / 'clip.avi'
    monkeypatch.setattr(L, 'open_page_capture', lambda url: cv2.VideoCapture(str(clip)))   # what yt-dlp and ffmpeg would deliver
    assert L.PAGE_URL.match('https://youtu.be/abc') and L.PAGE_URL.match('https://www.twitch.tv/somebody')
    assert not L.PAGE_URL.match('https://example.com/stream.m3u8')
    live_client.post('/api/live/start', json={'kind': 'url', 'url': 'https://www.youtube.com/watch?v=abc', 'pitch': False})
    status = _wait_state(live_client, ('running', 'error', 'ended'))
    assert status['state'] in ('running', 'ended') and status['kind'] == 'url'
    live_client.post('/api/live/stop')


class SlowStartCapture:
    """A stream that takes a moment to deliver its first picture, then 12.5 pictures a second."""

    def __init__(self, clip):
        self.cap, self.first = cv2.VideoCapture(str(clip)), True

    def isOpened(self):
        return True

    def read(self):
        if self.first:
            time.sleep(1.2)
            self.first = False
        time.sleep(.08)
        return self.cap.read()

    def release(self):
        self.cap.release()


def test_waiting_for_a_stream_to_start_is_not_counted_as_skipped(tmp_path):
    clip = tmp_path / 'clip.avi'
    boxes = make_clip(clip)
    s = L.LiveSession(lambda: L.StreamSource('rtsp://example/stream', capture=SlowStartCapture(clip)),
                      lambda hz, pitch: FakeEngine(boxes), label='stream', kind='url', pitch=False)
    end = time.time() + 10
    while s.stats['samples'] < 8 and time.time() < end:
        s.touch()
        time.sleep(.05)
    s.stop()
    wait(s)
    status = s.status()
    assert status['samples'] >= 8 and status['dropped'] == 0, status


def test_a_source_that_never_gives_a_picture_is_an_error(tmp_path):
    class Silent:
        def isOpened(self):
            return True

        def read(self):
            time.sleep(.05)
            return False, None

        def release(self):
            pass
    original = L.StreamSource.read
    s = L.LiveSession(lambda: L.StreamSource('rtsp://example/stream', capture=Silent()),
                      lambda hz, pitch: FakeEngine([]), label='stream', kind='url', pitch=False)
    wait(s, 20)
    assert s.state == 'error' and 'No picture' in s.message and L.StreamSource.read is original
