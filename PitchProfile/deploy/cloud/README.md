---
title: PitchProfile Football Detector
emoji: ⚽
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: YOLO26x football detector, INT8 ONNX in the browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# PitchProfile football detector (cloud demo)

The first model of PitchProfile, an AAI3001 Computer Vision and Deep Learning project that turns
football broadcast video into player statistics. This Space runs our YOLO26x football detector,
retrained on 9,776 hand-labelled SoccerNet broadcast frames, to find players, goalkeepers,
referees and the ball. It then splits the players into two teams by shirt colour.

The detector is quantised to INT8 (static, calibrated on 120 held-out frames). This static Space
serves the 67 MB model and ONNX Runtime Web, and the visitor's browser runs it with WebAssembly, so
no server, GPU or upload is involved. On held-out SoccerNet frames, with 2 CPU threads:

| | Size | Time a frame | mAP50 | Players found |
| --- | --- | --- | --- | --- |
| PyTorch FP32, 960 px | 223 MB | 860 ms | 0.833 | 97.0% |
| ONNX INT8, 960 px (this Space) | 67 MB | 353 ms | 0.832 | 96.9% |

The full pipeline (tracking, pitch mapping, player names, events, statistics, live mode) needs a
GPU and runs locally; it is also served there on TorchServe with an FP16 TorchScript model at
27 ms a frame.

Files: `index.html`, `style.css`, `app.js` (the page), `detector.js` (pre- and post-processing, a
port of the project's `detector_core.py`), `yolo26x_960x544_int8.onnx` (the model), `ort/` (ONNX
Runtime Web), `examples/` (see `CREDITS.md`). The cross-origin headers above let WebAssembly use
several threads.
