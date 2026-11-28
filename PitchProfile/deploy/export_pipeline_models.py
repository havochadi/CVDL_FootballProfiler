"""Export the pipeline's other models to ONNX for the in-browser pipeline (deploy/cloud).

  pitch       NBJW HRNetV2-W48 pitch keypoints (57 points + background), input 960 x 540
  identity    our identity model: CLIP ViT-B/16 with shirt-digit, appearance and goalkeeper heads, 224 x 224
  legibility  the shirt-legibility ResNet-34, 256 x 256

Each is written in FP32 and quantised to INT8: static QDQ for the two convolutional networks
(calibrated on held-out frames or crops), dynamic for the transformer (its MatMuls). The browser
runs the INT8 files with ONNX Runtime Web.

Usage (from PitchProfile/): python deploy/export_pipeline_models.py [--only pitch identity legibility]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_models import held_out_frames  # noqa: E402
from football_profiler import fieldcal as FC  # noqa: E402
from football_profiler import football_models as FM  # noqa: E402

OUT = FM.weights_dir() / 'deploy'


def _export(net, dummy, path, names_out, dynamic_batch=False):
    import torch
    axes = {'input': {0: 'batch'}, **{n: {0: 'batch'} for n in names_out}} if dynamic_batch else None
    torch.onnx.export(net.float().cpu().eval(), dummy, str(path), input_names=['input'], output_names=names_out,
                      opset_version=17, dynamic_axes=axes, do_constant_folding=True, dynamo=False)
    import onnx
    from onnxslim import slim
    onnx.save(slim(str(path)), str(path))
    print('wrote', path, f'{path.stat().st_size / 1e6:.0f} MB', flush=True)


def _static_int8(fp32, target, batches, exclude=()):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = fp32.with_name('prepared.onnx')
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(batches)

        def get_next(self):
            b = next(self.it, None)
            return None if b is None else {'input': b}
    quantize_static(str(prepared), str(target), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    nodes_to_exclude=list(exclude))
    prepared.unlink()
    print('wrote', target, f'{target.stat().st_size / 1e6:.0f} MB', flush=True)


def _crops(n=200, seed=3):
    """Player crops (BGR) from held-out frames, using their labelled boxes."""
    out = []
    for f in held_out_frames(60, seed=seed):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        lab = f.parents[2] / 'labels' / 'val' / (f.stem + '.txt')
        for c, x, y, bw, bh in np.loadtxt(lab, ndmin=2):
            if int(c) != 2 or bh * h < 60:
                continue
            x1, y1, x2, y2 = int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)
            out.append(img[max(0, y1):y2, max(0, x1):x2])
        if len(out) >= n:
            break
    return out[:n]


def pitch():
    import torch
    net, _ = FM.pitch_keypoint_model()
    net = net.float().cpu()
    fp32 = OUT / 'pitch_hrnet_960x540.onnx'
    _export(net, torch.zeros(1, 3, 540, 960), fp32, ['heatmaps'])
    batches = []
    for f in held_out_frames(40, seed=5):
        img = cv2.cvtColor(cv2.resize(cv2.imread(str(f)), FC.NET_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        batches.append(np.ascontiguousarray(img.transpose(2, 0, 1)[None].astype(np.float32) / 255))
    _static_int8(fp32, OUT / 'pitch_hrnet_960x540_int8.onnx', batches)


def identity():
    import torch
    from football_profiler import identity_model as IM
    net, _ = IM.model()
    fp32 = OUT / 'identity_vitb16.onnx'
    _export(net, torch.zeros(1, 3, 224, 224), fp32, ['tens', 'units', 'embedding', 'keeper'], dynamic_batch=True)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    target = OUT / 'identity_vitb16_int8.onnx'
    quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    print('wrote', target, f'{target.stat().st_size / 1e6:.0f} MB', flush=True)


def legibility():
    import torch
    from football_profiler import jersey as J
    net, _, _ = J.models()
    fp32 = OUT / 'legibility_resnet34.onnx'
    _export(net, torch.zeros(1, 3, 256, 256), fp32, ['logit'], dynamic_batch=True)
    batches = []
    for c in _crops(120):
        x = cv2.resize(c[:, :, ::-1], J.LEGIBILITY_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        batches.append(np.ascontiguousarray(((x - J.MEAN) / J.STD).transpose(2, 0, 1)[None].astype(np.float32)))
    _static_int8(fp32, OUT / 'legibility_resnet34_int8.onnx', batches)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='+', choices=('pitch', 'identity', 'legibility'),
                   default=('pitch', 'identity', 'legibility'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in a.only:
        globals()[k]()


if __name__ == '__main__':
    main()
