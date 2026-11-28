"""Check the INT8 pipeline models against the original PyTorch models, on held-out data.

  pitch       share of frames whose homography is valid with both, and the pitch distance between
              their projections of the image's lower half (metres)
  identity    agreement of the read shirt digits, cosine similarity of the embeddings, goalkeeper score gap
  legibility  agreement of the legible / not legible call, probability gap

Also times each INT8 model on 4 CPU threads (about what a desktop browser's WebAssembly gets).
Writes <evidence>/pipeline_models_check.json.

Usage (from PitchProfile/): python deploy/check_pipeline_models.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_models import held_out_frames  # noqa: E402
from export_pipeline_models import OUT, _crops  # noqa: E402
from football_profiler import fieldcal as FC  # noqa: E402
from football_profiler import storage as S  # noqa: E402

THREADS = 4


def session(name):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    return ort.InferenceSession(str(OUT / name), o, providers=['CPUExecutionProvider'])


def timed(fn, items):
    out, ts = [], []
    for it in items:
        t = time.perf_counter()
        out.append(fn(it))
        ts.append(1000 * (time.perf_counter() - t))
    return out, round(statistics.median(ts), 1)


def pitch():
    import torch
    frames = [cv2.imread(str(f)) for f in held_out_frames(40, seed=11)]
    ref = FC.calibrate(frames)
    sess = session('pitch_hrnet_960x540_int8.onnx')

    def run(frame):
        x = cv2.cvtColor(cv2.resize(frame, FC.NET_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        hm = sess.run(None, {'input': np.ascontiguousarray(x.transpose(2, 0, 1)[None].astype(np.float32) / 255)})[0]
        kp = FC.decode(torch.from_numpy(hm))[0]
        h, w = frame.shape[:2]
        ok = FC.GROUND & np.isfinite(kp[:, 0])
        return FC.fit(kp[ok, :2] * [w / FC.NET_SIZE[0], h / FC.NET_SIZE[1]], FC.KEYPOINTS[ok], frame.shape)
    got, ms = timed(run, frames)
    both, gaps, agree = 0, [], 0
    for f, a, b in zip(frames, ref, got):
        va, vb = bool(a and a['valid']), bool(b and b['valid'])
        agree += va == vb
        if va and vb:
            both += 1
            h, w = f.shape[:2]
            pts = np.array([[x, y] for x in np.linspace(.1, .9, 9) * w for y in np.linspace(.55, .95, 5) * h])
            gaps.append(float(np.median(np.linalg.norm(FC.to_pitch(pts, a['H']) - FC.to_pitch(pts, b['H']), axis=1))))
    return {'frames': len(frames), 'valid_pytorch': sum(bool(a and a['valid']) for a in ref),
            'valid_int8': sum(bool(b and b['valid']) for b in got), 'validity_agrees': agree,
            'median_pitch_gap_m': round(statistics.median(gaps), 3) if gaps else None, 'int8_ms': ms}


def identity():
    from football_profiler import identity_model as IM
    crops = _crops(150, seed=21)
    lt, lu, emb, gk = IM.predict(crops)
    sess = session('identity_vitb16_int8.onnx')

    def run(c):
        x = IM.to_tensor([IM.letterbox(c)]).numpy()
        return sess.run(None, {'input': x})
    got, ms = timed(run, crops)
    t8 = np.array([g[0][0].argmax() for g in got]); u8 = np.array([g[1][0].argmax() for g in got])
    e8 = np.stack([g[2][0] for g in got]); k8 = 1 / (1 + np.exp(-np.array([g[3][0] for g in got])))
    return {'crops': len(crops), 'digits_agree': round(float(((t8 == lt.argmax(1)) & (u8 == lu.argmax(1))).mean()), 3),
            'embedding_cosine_median': round(float(np.median((e8 * emb).sum(1))), 4),
            'keeper_gap_max': round(float(np.abs(k8 - gk).max()), 3), 'int8_ms': ms}


def legibility():
    from football_profiler import jersey as J
    crops = _crops(150, seed=31)
    net, _, device = J.models()
    ref = J._legibility(crops, net, device)
    sess = session('legibility_resnet34_int8.onnx')

    def run(c):
        x = cv2.resize(c[:, :, ::-1], J.LEGIBILITY_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((x - J.MEAN) / J.STD).transpose(2, 0, 1)[None].astype(np.float32)
        return float(1 / (1 + np.exp(-sess.run(None, {'input': x})[0].ravel()[0])))
    got, ms = timed(run, crops)
    got = np.array(got)
    return {'crops': len(crops), 'call_agrees': round(float(((got >= J.LEGIBLE) == (ref >= J.LEGIBLE)).mean()), 3),
            'probability_gap_median': round(float(np.median(np.abs(got - ref))), 4), 'int8_ms': ms}


if __name__ == '__main__':
    result = {'threads': THREADS}
    for name in ('pitch', 'identity', 'legibility'):
        result[name] = globals()[name]()
        print(name, json.dumps(result[name]), flush=True)
    (S.DATA.parent / 'evidence' / 'pipeline_models_check.json').write_text(json.dumps(result, indent=2))
