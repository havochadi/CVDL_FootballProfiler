"""Export the football detector (YOLO26x) to the formats the two deployments serve.

  torchscript  FP16 TorchScript at 1280 x 736, for TorchServe on the GPU (local deployment)
  onnx         FP32 ONNX at 960 x 544, graph simplified, for ONNX Runtime on CPU (cloud deployment)
  int8         The ONNX model quantised to INT8 (static, QDQ), calibrated on held-out SoccerNet frames

Every export returns the raw head output, shape (1, 8, N): box centre, size and the four class
scores. deploy/detector_core.py applies the pipeline's confidence floor and NMS.

Usage (from PitchProfile/, with Ultralytics 8.4):
  python deploy/export_models.py                  # all three, into <weights>/deploy/
  python deploy/export_models.py --only onnx int8
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from football_profiler import football_models as FM  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector_core import letterbox  # noqa: E402

# (height, width). Broadcast video is 16:9, so a 16:9 input wastes no work on padding, as the
# pipeline's own rectangular inference does: 1280 px wide is its detection size, and 960 px (the
# cloud's) is about 0.56 times the work and keeps most small players.
GPU_SIZE = (736, 1280)
CPU_SIZE = (544, 960)
GPU_NAME = f'yolo26x_{GPU_SIZE[1]}x{GPU_SIZE[0]}_fp16.torchscript'
CPU_NAME = f'yolo26x_{CPU_SIZE[1]}x{CPU_SIZE[0]}.onnx'
INT8_NAME = f'yolo26x_{CPU_SIZE[1]}x{CPU_SIZE[0]}_int8.onnx'
CALIBRATION_FRAMES = 120


def held_out_frames(n, seed=0):
    """Frames of the detector set's held-out clips (never trained on), for calibration and checks."""
    root = Path(FM.S.DATA).parents[1] / 'SoccerNet' / 'sn-tracking-2023' / 'yolo_detector' / 'images' / 'val'
    frames = sorted(root.glob('*.jpg'))
    random.Random(seed).shuffle(frames)
    return frames[:n]


def export(kind, out):
    from ultralytics import YOLO
    source = FM.player_weights()
    if kind == 'torchscript':
        made = YOLO(source).export(format='torchscript', imgsz=GPU_SIZE, half=True, device=0)
        target = out / GPU_NAME
    elif kind == 'onnx':
        made = YOLO(source).export(format='onnx', imgsz=CPU_SIZE, simplify=True, opset=17, device='cpu')
        target = out / CPU_NAME
    else:
        return quantise(out)
    shutil.move(made, target)
    print('wrote', target, f'{target.stat().st_size / 1e6:.0f} MB', flush=True)
    return target


def quantise(out):
    import cv2
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    fp32 = out / CPU_NAME
    if not fp32.exists():
        export('onnx', out)
    prepared = out / 'prepared.onnx'
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)

    class Frames(CalibrationDataReader):
        def __init__(self):
            self.it = iter(held_out_frames(CALIBRATION_FRAMES, seed=1))

        def get_next(self):
            path = next(self.it, None)
            if path is None:
                return None
            batch, _ = letterbox(cv2.imread(str(path))[:, :, ::-1], CPU_SIZE)
            return {'images': batch}

    target = out / INT8_NAME
    # The detection head (model.23) decodes boxes and scores; quantising it costs accuracy for little speed.
    import onnx
    head = [n.name for n in onnx.load(str(prepared)).graph.node if '/model.23/' in n.name]
    quantize_static(str(prepared), str(target), Frames(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    nodes_to_exclude=head)
    prepared.unlink()
    print('wrote', target, f'{target.stat().st_size / 1e6:.0f} MB', flush=True)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=FM.weights_dir() / 'deploy')
    p.add_argument('--only', nargs='+', choices=('torchscript', 'onnx', 'int8'),
                   default=('torchscript', 'onnx', 'int8'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for kind in a.only:
        export(kind, a.out)


if __name__ == '__main__':
    main()
