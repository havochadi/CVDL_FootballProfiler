"""Train the football detector (ball, goalkeeper, player, referee) on SoccerNet tracking clips.

Trains every layer on the frames written by scripts/training/prepare_detector_training.py. The pipeline's
detector is a YOLO26x started from its COCO weights (--base yolo26x.pt, Ultralytics 8.4, the file in
<weights>/detector_v3/). The YOLOv8x it replaced started from Roboflow's football detector as downloaded
(--base roboflow --name yolov8x_football, scripts/fetch_football_models.py).

Weights and training curves go to <weights>/detector_v3/<name>/ on the data drive; the pipeline
loads <weights>/detector_v3/yolo26x/weights/best.pt (football_models.PLAYER_WEIGHTS).
Measure the result with scripts/evaluation/evaluate_ball_detection.py, scripts/evaluation/evaluate_tracking_sn.py and
scripts/evaluation/evaluate_detector_footpass.py.

Usage (from PitchProfile/):
  .\\.venv\\Scripts\\python.exe scripts\\training\\train_football_detector.py [--epochs 12]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from football_profiler import football_models as FM  # noqa: E402
from football_profiler import soccernet as SN  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='yolo26x')
    p.add_argument('--base', default='yolo26x.pt',
                   help="weights to start from: a file under <weights>/detector_v3/, or 'roboflow' for the "
                        "downloaded football detector")
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--imgsz', type=int, default=1280)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--overwrite', action='store_true', help='train again over weights that already exist under --name')
    args = p.parse_args()
    data = SN.root() / 'sn-tracking-2023' / 'yolo_detector' / 'data.yaml'
    trained = FM.weights_dir() / 'detector_v3' / args.name / 'weights' / 'best.pt'
    if trained.is_file() and not args.overwrite:
        raise SystemExit(f'{trained} exists. Give another --name, or --overwrite to train over it.')
    start = FM.weights_dir() / (FM.ROBOFLOW_PLAYER_WEIGHTS if args.base == 'roboflow' else 'detector_v3/' + args.base)
    model = FM._yolo(start)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                project=str(FM.weights_dir() / 'detector_v3'), name=args.name, exist_ok=True, cos_lr=True,
                close_mosaic=2, plots=False, verbose=False)


if __name__ == '__main__':
    main()
