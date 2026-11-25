"""Live mode: the detector, tracker, camera-cut rule, team colours and pitch fit on a video as it plays.

The batch pipeline (match_analysis.detection_pass and the stages after it) works on a finished half.
Live mode runs the stages that need only the past, frame by frame, at the same 12.5 samples a second:

  YOLO26x detection -> camera-cut rule (tracks end at a cut) -> BoT-SORT tracking
  -> online torso-colour team groups A and B -> optional pitch fit and map

Stages that need the whole half are not live and are left to the batch pipeline: shirt numbers and names,
the ball path, attack direction, events and statistics.

Sources: a match from the Studio library replayed at real time (or faster or slower), an RTSP/HTTP stream, or
a camera. The annotated picture is served as an MJPEG stream (GET /api/live/stream). When processing falls
behind the clock, whole samples are dropped (and counted) rather than letting the delay grow.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from . import fieldcal as FC
from . import football_models as FM
from . import storage as S
from .kits import torso_colour
from .match_analysis import CutDetector, DETECTOR_CONF, _tracker

SAMPLE_HZ = 12.5
MAX_WIDTH = 960               # width of the picture sent to the browser
JPEG_QUALITY = 80
IDLE_SECONDS = 60.0           # a session nobody is watching stops itself
CALIBRATE_EVERY = 4           # samples between pitch fits
HOLD_FIT_SECONDS = 2.0        # how long the last pitch fit is trusted inside a shot
TEAM_MIN_TRACKS = 6           # tracks with colour samples before teams are formed
STREAM_URL = re.compile(r'^(rtsp|rtmp|rtp|udp|srt|http|https)://\S+$', re.I)
CAMERA_INDEX = re.compile(r'^\d{1,2}$')
# Web pages that hold a video, not a video stream: OpenCV cannot open them. yt-dlp (if installed) finds the stream.
PAGE_URL = re.compile(r'^https?://(www\.|m\.)?(youtube\.com|youtu\.be|twitch\.tv)/', re.I)

TEAM_BGR = {'A': (255, 181, 101), 'B': (124, 151, 255)}      # the Studio's blue and orange
KEEPER_BGR, REFEREE_BGR, NEUTRAL_BGR, BALL_BGR = (52, 177, 242), (170, 170, 170), (225, 225, 225), (0, 215, 255)


class TeamColours:
    """Two torso-colour groups built while the video plays. Labels A and B stay with their colours."""

    def __init__(self):
        self.samples, self.seen, self.centres, self.labels = {}, {}, None, {}

    def observe(self, key, colour, now):
        values = self.samples.setdefault(key, [])
        if len(values) < 30:
            values.append(colour)
        self.seen[key] = now

    def refresh(self, now):
        for key in [k for k, t in self.seen.items() if now - t > 90]:      # old shots: forget
            self.seen.pop(key, None)
            self.samples.pop(key, None)
            self.labels.pop(key, None)
        keys = [k for k, v in self.samples.items() if len(v) >= 3]
        if len(keys) < TEAM_MIN_TRACKS:
            return
        x = np.array([np.median(self.samples[k], axis=0) for k in keys], float)
        if self.centres is None:
            first = x[0]
            self.centres = np.array([first, x[np.linalg.norm(x - first, axis=1).argmax()]])
        centres = self.centres.copy()
        for _ in range(20):
            assign = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(1)
            updated = np.array([x[assign == i].mean(0) if (assign == i).any() else centres[i] for i in (0, 1)])
            if np.abs(updated - centres).max() < 1e-3:
                break
            centres = updated
        self.centres = centres
        assign = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(1)
        self.labels = {k: 'AB'[int(i)] for k, i in zip(keys, assign)}

    def label(self, key):
        if key in self.labels:
            return self.labels[key]
        values = self.samples.get(key)
        if self.centres is None or not values:
            return None
        return 'AB'[int(np.linalg.norm(self.centres - np.median(values, axis=0), axis=1).argmin())]


class LiveEngine:
    """The real models: the football detector, the BoT-SORT tracker and the pitch-keypoint network."""

    def __init__(self, sample_hz=SAMPLE_HZ, imgsz=1280, pitch=True):
        from .runtime import torch_device
        FM.require()
        self.device = str(torch_device())
        self.half = self.device.startswith('cuda')
        self.imgsz = imgsz
        self.model = FM.player_detector()
        self.tracker = _tracker(sample_hz)
        self.pitch = pitch
        self.detector_name = FM.player_weights().parent.parent.name
        blank = np.zeros((720, 1280, 3), np.uint8)
        self.model.predict(blank, imgsz=imgsz, half=self.half, device=self.device, verbose=False)   # warm-up
        if pitch:
            FC.calibrate([blank])

    def reset(self):
        self.tracker.reset()

    def step(self, frame):
        det = self.model.predict(frame, imgsz=self.imgsz, conf=DETECTOR_CONF, iou=.5, half=self.half,
                                 device=self.device, verbose=False)[0]
        b = det.boxes.cpu().numpy()
        cls = b.cls.astype(int)
        people = b[np.isin(cls, FM.PEOPLE)]
        tracks = self.tracker.update(people, frame) if len(people) else np.zeros((0, 8), np.float32)
        ball = None
        balls = b[cls == FM.BALL]
        if len(balls):
            j = int(np.argmax(balls.conf))
            ball = (float(balls.xywh[j][0]), float(balls.xywh[j][1]), float(balls.conf[j]))
        return tracks, ball

    def calibrate(self, frame):
        result = FC.calibrate([frame])[0]
        return result['H'] if result and result['valid'] else None


PAGE_FORMAT = ('bestvideo[height<=720][vcodec^=avc1]/best[height<=720][vcodec^=avc1]/'
               'best[height<=720]/best')


def _node():
    return shutil.which('node')


def resolve_page(url):
    """What yt-dlp finds behind a YouTube or Twitch page: the picture size and whether it is a live broadcast.

    yt-dlp is not a requirement of this project: install it (pip install yt-dlp yt-dlp-ejs; YouTube also needs
    Node.js on the PATH) to use these links.
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise ValueError('YouTube and Twitch links are web pages, not video streams. Install the yt-dlp packages '
                         '(pip install yt-dlp yt-dlp-ejs, and Node.js for YouTube) so the app can fetch the stream, '
                         'or enter a direct .m3u8, .mp4 or rtsp:// address.') from exc
    options = {'quiet': True, 'no_warnings': True, 'noplaylist': True, 'skip_download': True, 'format': PAGE_FORMAT}
    if _node():
        options['js_runtimes'] = {'node': {'path': _node()}}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:                      # yt-dlp's messages are long; keep the useful part
        raise ValueError('The link could not be opened by yt-dlp: ' + str(exc).replace('ERROR: ', '')[:240]) from exc
    chosen = (info.get('requested_formats') or [info])[0]
    width, height = chosen.get('width') or info.get('width'), chosen.get('height') or info.get('height')
    if not (width and height):
        raise ValueError('The size of the stream could not be read from that link.')
    return {'width': int(width), 'height': int(height), 'live': bool(info.get('is_live')), 'title': info.get('title')}


class YtdlpCapture:
    """cv2.VideoCapture-like reader: yt-dlp fetches the stream, ffmpeg decodes it to 12.5 pictures a second at the pace
    of the broadcast (-re), and each picture is read from the pipe."""

    def __init__(self, url, width, height, sample_hz=SAMPLE_HZ):
        from imageio_ffmpeg import get_ffmpeg_exe
        self.width, self.height = width, height
        self.size = width * height * 3
        command = [sys.executable, '-m', 'yt_dlp', '-q', '--no-warnings', '--no-playlist', '-f', PAGE_FORMAT, '-o', '-', url]
        if _node():
            command[3:3] = ['--js-runtimes', 'node:' + _node()]
        self.fetch = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.decode = subprocess.Popen([get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-re', '-i', 'pipe:0',
                                        '-vf', f'fps={sample_hz}', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                                       stdin=self.fetch.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.fetch.stdout.close()

    def isOpened(self):
        return self.decode.poll() is None

    def read(self):
        data = self.decode.stdout.read(self.size)
        if len(data) < self.size:
            return False, None
        return True, np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3).copy()

    def release(self):
        for process in (self.decode, self.fetch):
            try:
                process.kill()
            except OSError:
                pass


def open_page_capture(url):
    info = resolve_page(url)
    return YtdlpCapture(url, info['width'], info['height'])


def make_engine(sample_hz, pitch):
    return LiveEngine(sample_hz, pitch=pitch)


def ensure_ready():
    """Raise a ValueError naming the missing football models before a session is started."""
    FM.require()


class FileSource:
    """A video file played back on the wall clock (speed 1 = as it was broadcast)."""

    def __init__(self, path, start_s=0.0, speed=1.0, sample_hz=SAMPLE_HZ):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError('The video could not be opened.')
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.step = max(1, int(round(self.fps / sample_hz)))
        self.sample_hz = self.fps / self.step
        self.speed = max(.05, float(speed))
        self.start_frame = int(max(0.0, start_s) * self.fps)
        self.pos = 0
        while self.pos < self.start_frame:          # counted from the start of the file, never sought
            if not self.cap.grab():
                raise ValueError('The start time is beyond the end of the video.')
            self.pos += 1
        self.k, self.t0 = 0, None

    def read(self, stop):
        """(frame, video_time_s, due_wall_time, dropped_samples), or None at the end or on stop."""
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
        due_k = int(((now - self.t0) * self.speed * self.fps) // self.step)
        k = max(self.k, due_k)
        dropped = k - self.k
        due = self.t0 + k * self.step / self.fps / self.speed
        if due > now and stop.wait(due - now):
            return None
        target = k * self.step
        while self.pos < self.start_frame + target:
            if not self.cap.grab():
                return None
            self.pos += 1
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.pos += 1
        self.k = k + 1
        return frame, (self.start_frame + target) / self.fps, due, dropped

    def close(self):
        self.cap.release()


class StreamSource:
    """A camera or network stream: only the newest frame is kept, a sample is taken every 1/12.5 s."""

    def __init__(self, source, sample_hz=SAMPLE_HZ, capture=None):
        self.cap = capture or cv2.VideoCapture(int(source) if CAMERA_INDEX.match(str(source)) else str(source))
        if not self.cap.isOpened():
            raise ValueError('The stream or camera could not be opened. A web page link (a YouTube or Twitch page, for example) '
                             'is not a video stream: use a direct .m3u8, .mp4 or rtsp:// address, or a camera number.')
        self.sample_hz, self.interval = sample_hz, 1.0 / sample_hz
        self.lock, self.latest, self.closed, self.failed_since = threading.Lock(), None, False, None
        self.t0 = time.perf_counter()
        self.next_due = self.t0
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        while not self.closed:
            ok, frame = self.cap.read()
            now = time.perf_counter()
            if ok:
                self.failed_since = None
                with self.lock:
                    self.latest = (frame, now)
            else:
                self.failed_since = self.failed_since or now
                time.sleep(.05)

    def read(self, stop):
        if self.latest is None:          # waiting for a stream to start is not a skipped sample
            while True:
                with self.lock:
                    first = self.latest
                if first is not None:
                    break
                if (self.failed_since and time.perf_counter() - self.failed_since > 5) or stop.wait(.02):
                    return None
            self.t0 = self.next_due = first[1]
        now = time.perf_counter()
        dropped = 0
        if self.next_due > now:
            if stop.wait(self.next_due - now):
                return None
        else:
            dropped = int((now - self.next_due) // self.interval)
        while True:
            with self.lock:
                latest = self.latest
            if latest is not None:
                break
            if self.failed_since and time.perf_counter() - self.failed_since > 5 or stop.wait(.02):
                return None
        frame, captured = latest
        self.next_due = time.perf_counter() if dropped else self.next_due + self.interval   # behind: no backlog
        return frame.copy(), captured - self.t0, captured, dropped

    def close(self):
        self.closed = True
        self.thread.join(timeout=1)
        self.cap.release()


def draw_pitch_map(img, dots, size=(224, 146), margin=12):
    """A small top-down pitch in the bottom-right corner; dots are (x_m, y_m, bgr)."""
    h, w = img.shape[:2]
    mw, mh = size
    x0, y0 = w - mw - margin, h - mh - margin
    panel = img[y0:y0 + mh, x0:x0 + mw]
    panel[:] = (panel * .25 + np.array((38, 28, 18)) * .75).astype(np.uint8)
    px, py = (mw - 12) / FC.PITCH_LENGTH, (mh - 12) / FC.PITCH_WIDTH

    def at(x, y):
        return int(6 + x * px), int(6 + y * py)

    line = (200, 230, 207)
    cv2.rectangle(panel, at(0, 0), at(FC.PITCH_LENGTH, FC.PITCH_WIDTH), line, 1)
    cv2.line(panel, at(52.5, 0), at(52.5, FC.PITCH_WIDTH), line, 1)
    cv2.circle(panel, at(52.5, 34), int(9.15 * px), line, 1)
    for x_start, x_end in ((0, 16.5), (FC.PITCH_LENGTH - 16.5, FC.PITCH_LENGTH)):
        cv2.rectangle(panel, at(x_start, 13.84), at(x_end, 54.16), line, 1)
    for x, y, colour in dots:
        cv2.circle(panel, at(min(max(x, 0), FC.PITCH_LENGTH), min(max(y, 0), FC.PITCH_WIDTH)), 4, colour, -1, cv2.LINE_AA)


def annotate(frame, tracks, teams, shot, ball, hud, dots=None, max_width=MAX_WIDTH, quality=JPEG_QUALITY):
    """Boxes in team colours with the tracker's ID, the ball, a status line and (optionally) the pitch map."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / w)
    img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy()
    for x1, y1, x2, y2, tid, _score, c, _ in tracks:
        c = int(c)
        key = f's{shot}-t{int(tid)}'
        team = teams.label(key) if c == FM.PLAYER else None
        colour = REFEREE_BGR if c == FM.REFEREE else KEEPER_BGR if c == FM.GOALKEEPER else TEAM_BGR.get(team, NEUTRAL_BGR)
        a, b, d, e = (int(v * scale) for v in (x1, y1, x2, y2))
        cv2.rectangle(img, (a, b), (d, e), colour, 2, cv2.LINE_AA)
        if c != FM.REFEREE:
            text = f'{int(tid)}'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
            cv2.rectangle(img, (a, b - th - 6), (a + tw + 6, b), colour, -1)
            cv2.putText(img, text, (a + 3, b - 4), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    if ball is not None and ball[2] >= .3:
        cv2.circle(img, (int(ball[0] * scale), int(ball[1] * scale)), 7, BALL_BGR, 2, cv2.LINE_AA)
    if dots:
        draw_pitch_map(img, dots)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (16, 18, 22), -1)
    cv2.putText(img, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (225, 235, 235), 1, cv2.LINE_AA)
    ok, data = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else None


class LiveSession:
    """One live run: reads a source in real time, processes it and keeps the newest annotated picture."""

    def __init__(self, source_factory, engine_factory, *, label, kind, pitch=True, max_width=MAX_WIDTH,
                 idle_seconds=IDLE_SECONDS, sample_hz=SAMPLE_HZ):
        self.source_factory, self.engine_factory = source_factory, engine_factory
        self.label, self.kind, self.pitch, self.max_width = label, kind, pitch, max_width
        self.idle_seconds, self.sample_hz = idle_seconds, sample_hz
        self.stop_event = threading.Event()
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0
        self.state, self.message = 'starting', 'Loading the models'
        self.started = time.time()
        self.last_seen = time.time()
        self.lag, self.times, self.work = deque(maxlen=50), deque(maxlen=60), deque(maxlen=50)
        self.stats = {'samples': 0, 'dropped': 0, 'shots': 0, 'tracks_total': 0, 'video_time_s': 0.0,
                      'shot_started_s': 0.0, 'players': {'A': 0, 'B': 0, 'unassigned': 0}, 'goalkeepers': 0,
                      'referees': 0, 'ball': False, 'pitch_fit': False, 'detector': None, 'device': None}
        self.seen_tracks = set()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # -- control and reading -------------------------------------------------
    def touch(self):
        self.last_seen = time.time()

    def stop(self, message='Stopped'):
        self.stop_event.set()
        if self.state in ('starting', 'running'):
            self.message = message

    @property
    def finished(self):
        return self.state in ('ended', 'stopped', 'error')

    def status(self):
        self.touch()
        times = list(self.times)
        rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] > times[0] else 0.0
        lag = list(self.lag)
        s = self.stats
        return {'state': self.state, 'message': self.message, 'source': self.label, 'kind': self.kind,
                'elapsed_s': round(time.time() - self.started, 1), 'video_time_s': round(s['video_time_s'], 1),
                'samples': s['samples'], 'dropped': s['dropped'], 'samples_per_second': round(rate, 1),
                'target_samples_per_second': self.sample_hz,
                'lag_ms': round(float(np.mean(lag)), 0) if lag else None,
                'lag_ms_max': round(float(max(lag)), 0) if lag else None,
                'work_ms': round(float(np.mean(self.work)), 0) if self.work else None,
                'camera_cuts': max(0, s['shots'] - 1), 'shot_seconds': round(s['video_time_s'] - s['shot_started_s'], 1),
                'tracks_total': s['tracks_total'], 'players': s['players'], 'goalkeepers': s['goalkeepers'],
                'referees': s['referees'], 'ball': s['ball'], 'pitch_fit': s['pitch_fit'] if self.pitch else None,
                'detector': s['detector'], 'device': s['device'], 'has_frame': self.jpeg is not None}

    def wait_frame(self, last, timeout=1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last or self.finished, timeout=timeout)
            return self.jpeg, self.seq

    # -- the worker ----------------------------------------------------------
    def _publish(self, jpeg):
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()

    def _run(self):
        source = engine = None
        try:
            engine = self.engine_factory(self.sample_hz, self.pitch)
            self.stats['detector'] = getattr(engine, 'detector_name', None)
            self.stats['device'] = getattr(engine, 'device', None)
            source = self.source_factory()
            self.sample_hz = getattr(source, 'sample_hz', self.sample_hz)
            self.state, self.message = 'running', 'Live'
            self._loop(source, engine)
            if self.state == 'running' and not self.stop_event.is_set() and self.stats['samples'] == 0:
                raise ValueError('No picture arrived from that source.')
            if self.state == 'running':
                self.state, self.message = ('stopped', self.message) if self.stop_event.is_set() else ('ended', 'The video ended')
        except BaseException as exc:                      # shown to the user instead of dying silently
            self.state, self.message = 'error', str(exc) or exc.__class__.__name__
        finally:
            for closer in (source, ):
                try:
                    closer and closer.close()
                except Exception:
                    pass
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            with self.cond:
                self.cond.notify_all()

    def _loop(self, source, engine):
        cuts, teams = CutDetector(), TeamColours()
        shot, first, fit, fit_time, since_fit = 0, True, None, -1e9, 0
        s = self.stats
        while not self.stop_event.is_set():
            if time.time() - self.last_seen > self.idle_seconds:
                self.stop('Stopped: nobody was watching')
                return
            item = source.read(self.stop_event)
            if item is None:
                return
            began = time.perf_counter()
            frame, video_time, due, dropped = item
            s['dropped'] += dropped
            cut = cuts(frame)
            if cut or first:
                engine.reset()
                shot, fit = shot + 1, None
                s['shots'], s['shot_started_s'] = shot, video_time
                first = False
            if self.pitch and (fit is None or s['samples'] % CALIBRATE_EVERY == 0):
                found = engine.calibrate(frame)
                if found is not None:
                    fit, fit_time = found, video_time
            tracks, ball = engine.step(frame)
            now = time.perf_counter()
            for x1, y1, x2, y2, tid, _score, c, _ in tracks:
                key = f's{shot}-t{int(tid)}'
                if key not in self.seen_tracks:
                    self.seen_tracks.add(key)
                    s['tracks_total'] += 1
                if int(c) == FM.PLAYER and s['samples'] % 2 == 0:
                    colour = torso_colour(frame, (x1, y1, x2, y2))
                    if colour is not None:
                        teams.observe(key, colour, now)
            if s['samples'] % 12 == 0:
                teams.refresh(now)
            counts = {'A': 0, 'B': 0, 'unassigned': 0}
            dots = []
            usable = fit is not None and video_time - fit_time <= HOLD_FIT_SECONDS
            for x1, y1, x2, y2, tid, _score, c, _ in tracks:
                if int(c) == FM.PLAYER:
                    team = teams.label(f's{shot}-t{int(tid)}')
                    counts[team or 'unassigned'] += 1
                if usable and int(c) in (FM.PLAYER, FM.GOALKEEPER):
                    x, y = FC.to_pitch([((x1 + x2) / 2, y2)], fit)[0]
                    if -5 <= x <= FC.PITCH_LENGTH + 5 and -5 <= y <= FC.PITCH_WIDTH + 5:
                        team = teams.label(f's{shot}-t{int(tid)}') if int(c) == FM.PLAYER else None
                        dots.append((float(x), float(y), KEEPER_BGR if int(c) == FM.GOALKEEPER else TEAM_BGR.get(team, NEUTRAL_BGR)))
            s.update(samples=s['samples'] + 1, video_time_s=float(video_time), players=counts,
                     goalkeepers=int((tracks[:, 6] == FM.GOALKEEPER).sum()) if len(tracks) else 0,
                     referees=int((tracks[:, 6] == FM.REFEREE).sum()) if len(tracks) else 0,
                     ball=bool(ball and ball[2] >= .3), pitch_fit=bool(usable))
            done = time.perf_counter()
            self.lag.append((done - due) * 1000.0)
            self.work.append((done - began) * 1000.0)
            self.times.append(done)
            rate = (len(self.times) - 1) / (self.times[-1] - self.times[0]) if len(self.times) > 2 and self.times[-1] > self.times[0] else 0
            lag = float(np.mean(self.lag))
            mark = 'REPLAY' if self.kind == 'library' else 'LIVE'
            hud = f'{mark}  shot {shot}  {rate:.1f}/s  lag {lag:.0f} ms' + (f'  dropped {s["dropped"]}' if s['dropped'] else '')
            jpeg = annotate(frame, tracks, teams, shot, ball, hud, dots if self.pitch and usable else None, self.max_width)
            if jpeg:
                self._publish(jpeg)


# -- web API ------------------------------------------------------------------
router = APIRouter()
_session = None
_lock = threading.Lock()


class StartBody(BaseModel):
    kind: str                    # 'library' (replay a match from the Studio) or 'url' (stream or camera)
    id: str | None = None
    start_s: float = 0.0
    url: str | None = None
    speed: float = 1.0
    pitch: bool = True


def library_videos():
    rows = []
    for m in S.datasets():
        if str(m.get('analysis', '')).startswith('full-match') and m.get('video'):
            scope = 'upload' if m.get('source') == 'Uploaded video' else 'match' if m.get('whole_match') else 'half'
            rows.append({'id': m['id'], 'title': m.get('title') or m['id'], 'scope': scope,
                         'duration_seconds': m.get('duration_seconds')})
    return rows


def _library_path(identifier):
    d = S.dataset_dir(identifier)
    m = S.read_json(d / 'manifest.json', {})
    if not m.get('video'):
        raise HTTPException(404, 'That match has no video to replay.')
    path = S.video_path(d, m)
    if not path.is_file():
        raise HTTPException(404, 'The video file for that match is missing.')
    return m, path


@router.get('/api/live/sources')
def live_sources():
    return {'library': library_videos(),
            'stream_hint': 'rtsp://, rtmp://, udp:// or a direct http(s) .m3u8/.mp4 address, a YouTube or Twitch link (needs yt-dlp and Node.js), or a camera number such as 0.',
            'notice': 'Live mode shows detection, tracking, camera cuts, team colours and a pitch map. Shirt numbers, '
                      'names, events and statistics need the whole half and come from the analysis afterwards.'}


@router.post('/api/live/start', status_code=202)
def live_start(body: StartBody):
    global _session
    try:
        ensure_ready()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    speed = min(2.0, max(.25, body.speed))
    if body.kind == 'library':
        if not body.id:
            raise HTTPException(422, 'Choose a match to replay.')
        m, path = _library_path(body.id)
        offset = float(m.get('source_offset_s') or 0.0) + max(0.0, body.start_s)
        label = m.get('title') or body.id
        factory = lambda: FileSource(path, start_s=offset, speed=speed)       # noqa: E731
    elif body.kind == 'url':
        url = (body.url or '').strip()
        if not (STREAM_URL.match(url) or CAMERA_INDEX.match(url)):
            raise HTTPException(422, 'Enter an rtsp://, rtmp://, http(s):// or udp:// address, or a camera number such as 0.')
        label = 'Camera ' + url if CAMERA_INDEX.match(url) else url
        if PAGE_URL.match(url):
            factory = lambda: StreamSource(url, capture=open_page_capture(url))   # noqa: E731
        else:
            factory = lambda: StreamSource(url)                              # noqa: E731
    else:
        raise HTTPException(422, "kind must be 'library' or 'url'.")
    with _lock:
        if _session is not None and not _session.finished:
            _session.stop('Replaced by a new session')
            _session.thread.join(timeout=10)
        _session = LiveSession(factory, make_engine, label=label, kind=body.kind, pitch=body.pitch)
        return _session.status()


@router.post('/api/live/stop')
def live_stop():
    with _lock:
        if _session is None:
            return {'state': 'idle'}
        _session.stop()
        _session.thread.join(timeout=10)
        return _session.status()


@router.get('/api/live/status')
def live_status():
    return _session.status() if _session is not None else {'state': 'idle'}


@router.get('/api/live/frame.jpg')
def live_frame():
    if _session is None or _session.jpeg is None:
        raise HTTPException(404, 'No live picture yet.')
    _session.touch()
    return Response(_session.jpeg, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@router.get('/api/live/stream')
def live_stream():
    session = _session
    if session is None:
        raise HTTPException(404, 'No live session is running.')

    def frames():
        last = 0
        while True:
            jpeg, last_seq = session.wait_frame(last, timeout=1.0)
            session.touch()
            if jpeg is not None and last_seq != last:
                last = last_seq
                yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n'
            elif session.finished:
                return

    return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame',
                             headers={'Cache-Control': 'no-store'})
