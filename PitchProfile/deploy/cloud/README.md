---
title: PitchProfile Football Detector
emoji: ⚽
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: Football video to player stats, run in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# PitchProfile: football video to player statistics, in your browser

PitchProfile (AAI3001 Computer Vision and Deep Learning) turns football broadcasts into player
statistics. This Space runs its pipeline on a short clip entirely in the visitor's browser, with four
INT8 models and ONNX Runtime Web:

- **A** our YOLO26x detector (retrained on 9,776 SoccerNet frames), camera-cut detection, tracking with
  camera-motion compensation;
- **B** NBJW pitch keypoints and a RANSAC homography (positions in metres), kit-colour teams, the ball path;
- **C** our CLIP ViT-B/16 identity model and a shirt-legibility model (shirt numbers);
- **D** possession rules for passes, carries, interceptions, recoveries, clearances and pressures;
- **E** per-player and per-team statistics.

A second tab runs the detector alone on one picture. Nothing is uploaded: the models are downloaded
(245 MB, once) and run on your device. The full app, which runs whole matches on a GPU and adds the T-DEED
action spotter, is local; its detector is also served by TorchServe.

On held-out SoccerNet frames the INT8 detector scores mAP50 0.832 against 0.833 for FP32, at 2.5 times
the speed on CPU. The pitch, identity and legibility models agree with their originals on 40 of 40
fits, 98% of shirt digits and 98.7% of legibility calls.

The pitch fit needs broadcast-style footage (a high, wide camera). The example clip, the only openly
licensed match footage found, is filmed from pitch level, so its pitch is rarely fitted; upload a
broadcast clip for positions and events.

Files: `index.html`, `style.css`, `app.js`, `detector.js`, `pipeline/` (the pipeline in JavaScript),
the four `.onnx` models, `ort/` (ONNX Runtime Web), `examples/` (see `CREDITS.md`). The cross-origin
headers above let WebAssembly use several threads.
