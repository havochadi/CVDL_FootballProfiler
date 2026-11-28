"""Speed and accuracy of each deployed form of the detector, on the same held-out frames.

Frames come from the five SoccerNet tracking clips held out when the detector was trained
(never trained on), with SoccerNet's hand-drawn boxes as the truth. Every variant runs the same
pre- and post-processing (deploy/detector_core.py; Ultralytics' own for the PyTorch rows), and is
scored the same way: mAP50 and mAP50-95 over the four classes, and the share of true player boxes
found at IoU 0.5 (scores of 0.3 and up, as the demos draw them).

CPU rows use 2 threads, the size of a free Hugging Face Space (2 vCPU), so the latency is what the
cloud deployment should see. GPU rows use the RTX 3090.

Usage (from PitchProfile/): python deploy/benchmark.py [--frames 150] [--only onnx_cpu int8_cpu]
Writes <evidence>/deployment_benchmark.json.
"""
from __future__ import annotations

import argparse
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
import detector_core as D  # noqa: E402
from export_models import CPU_NAME, CPU_SIZE, GPU_NAME, GPU_SIZE, INT8_NAME, held_out_frames  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import storage as S  # noqa: E402

THREADS = 2


def truth(path):
    label = path.parents[2] / 'labels' / 'val' / (path.stem + '.txt')
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    rows = np.loadtxt(label, ndmin=2) if label.exists() and label.stat().st_size else np.zeros((0, 5))
    boxes = np.c_[(rows[:, 1] - rows[:, 3] / 2) * w, (rows[:, 2] - rows[:, 4] / 2) * h,
                  (rows[:, 1] + rows[:, 3] / 2) * w, (rows[:, 2] + rows[:, 4] / 2) * h]
    return img, boxes, rows[:, 0].astype(int)


def score(results):
    """mAP over classes with Ultralytics' metric code, plus player recall at IoU 0.5."""
    import torch
    from ultralytics.utils.metrics import ap_per_class, box_iou
    iouv = torch.linspace(0.5, 0.95, 10)
    stats, found, players = [], 0, 0
    for dets, gt_boxes, gt_cls in results:
        pred = torch.tensor(dets[:, :4]) if len(dets) else torch.zeros((0, 4))
        gtb = torch.tensor(gt_boxes, dtype=torch.float32)
        correct = np.zeros((len(dets), len(iouv)), bool)
        if len(dets) and len(gtb):
            iou = box_iou(gtb, pred).numpy()
            same = gt_cls[:, None] == dets[:, 5].astype(int)[None]
            iou = iou * same
            for j, t in enumerate(iouv.numpy()):
                g, p = np.nonzero(iou >= t)
                if len(g):
                    m = np.c_[g, p, iou[g, p]]
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[m[:, 2].argsort()[::-1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    correct[m[:, 1].astype(int), j] = True
            shown = dets[:, 4] >= D.SHOW_CONF
            pl = gt_cls == D.PLAYER
            if pl.any():
                hit = (box_iou(gtb[pl], pred[shown]).numpy() >= 0.5).any(1) if shown.any() else np.zeros(pl.sum(), bool)
                found += int(hit.sum())
        players += int((gt_cls == D.PLAYER).sum())
        stats.append((correct, dets[:, 4] if len(dets) else np.zeros(0), dets[:, 5] if len(dets) else np.zeros(0), gt_cls))
    tp, conf, pcls, tcls = (np.concatenate([s[i] for s in stats]) for i in range(4))
    out = ap_per_class(tp, conf, pcls, tcls)
    ap = out[5]          # (classes, 10 thresholds)
    return {'map50': round(float(ap[:, 0].mean()), 4), 'map50_95': round(float(ap.mean()), 4),
            'players_found': round(found / max(1, players), 4)}


def run(name, infer, frames, warm=3):
    for img, *_ in frames[:warm]:
        infer(img)
    times, results = [], []
    for img, gtb, gtc in frames:
        t = time.perf_counter()
        dets = infer(img)
        times.append(time.perf_counter() - t)
        results.append((dets, gtb, gtc))
    row = {'variant': name, 'frames': len(frames), 'median_ms': round(1000 * statistics.median(times), 1),
           'p90_ms': round(1000 * float(np.percentile(times, 90)), 1), **score(results)}
    print(json.dumps(row), flush=True)
    return row


def ultralytics_infer(path, size, device, half):
    import torch
    from ultralytics import YOLO
    model = YOLO(path)
    threads = THREADS if device == 'cpu' else None

    def infer(img):
        if threads:
            torch.set_num_threads(threads)    # Ultralytics raises it to 8 on every call
        r = model.predict(img, imgsz=size, conf=D.CONF, iou=D.IOU, half=half, device=device, verbose=False)[0]
        b = r.boxes
        return np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()].astype(np.float32)
    return infer


def torchscript_infer(path, size):
    """Exactly what TorchServe runs: the handler's Detector (GPU-side scaling and filtering)."""
    from torch_detector import Detector
    det = Detector(path, size=size)

    def infer(img):
        return det(np.ascontiguousarray(img[:, :, ::-1]))
    return infer


def onnx_infer(path, size):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name

    def infer(img):
        batch, geo = D.letterbox(img[:, :, ::-1], size)
        return D.postprocess(sess.run(None, {name: batch})[0], geo, img.shape)
    return infer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--frames', type=int, default=150)
    p.add_argument('--only', nargs='+')
    a = p.parse_args()
    import torch
    deploy = FM.weights_dir() / 'deploy'
    frames = [truth(f) for f in held_out_frames(a.frames, seed=7)]
    variants = {
        'pytorch_fp32_gpu_1280': lambda: ultralytics_infer(FM.player_weights(), GPU_SIZE[1], 0, False),
        'pytorch_fp16_gpu_1280 (pipeline)': lambda: ultralytics_infer(FM.player_weights(), GPU_SIZE[1], 0, True),
        'torchscript_fp16_gpu_1280 (TorchServe)': lambda: torchscript_infer(deploy / GPU_NAME, GPU_SIZE),
        'pytorch_fp32_cpu_960': lambda: ultralytics_infer(FM.player_weights(), CPU_SIZE[1], 'cpu', False),
        'onnx_fp32_cpu_960': lambda: onnx_infer(deploy / CPU_NAME, CPU_SIZE),
        'onnx_int8_cpu_960 (cloud)': lambda: onnx_infer(deploy / INT8_NAME, CPU_SIZE),
    }
    rows = []
    for name, make in variants.items():
        if a.only and not any(o in name for o in a.only):
            continue
        torch.set_num_threads(THREADS if 'cpu' in name else 8)
        rows.append(run(name, make(), frames))
    out = S.DATA.parent / 'evidence' / 'deployment_benchmark.json'
    old = json.loads(out.read_text()) if out.exists() else {}
    merged = {r['variant']: r for r in old.get('rows', [])}
    merged.update({r['variant']: r for r in rows})
    out.write_text(json.dumps({'frames': a.frames, 'cpu_threads': THREADS, 'rows': list(merged.values())}, indent=2))
    print('wrote', out)


if __name__ == '__main__':
    main()
