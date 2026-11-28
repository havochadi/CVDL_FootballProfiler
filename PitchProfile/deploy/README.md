# Deploying PitchProfile's models

PitchProfile is deployed three ways, each with models optimised for where they run:

| | Local app | Local model server | Cloud |
| --- | --- | --- | --- |
| What runs | The whole pipeline on whole matches, the Studio and the review desk | The detector | The whole pipeline on short clips, except the action spotter (below) |
| Where | This machine's NVIDIA GPU | This machine's GPU, in Docker | The visitor's browser, from a free static Hugging Face Space |
| Serving | FastAPI app (`start.ps1`) | TorchServe 0.12 | ONNX Runtime Web 1.31 (WebAssembly, multi-threaded) |
| Models | PyTorch, FP16 and bfloat16 | YOLO26x as FP16 TorchScript, 1280 x 736 | Four INT8 ONNX models: YOLO26x, pitch keypoints, identity, legibility (245 MB) |
| Speed | 25 to 30 minutes per half | 27 ms a frame (21 ms inside TorchServe) | About 2 minutes per 10 s of video on a desktop |
| Address | `http://127.0.0.1:8000` | `http://127.0.0.1:8090/predictions/football_detector` | https://huggingface.co/spaces/havochadi/pitchprofile-football-detector |

## How the models were optimised, and what it cost

`benchmark.py` runs every form of the detector on the same 150 frames from the five SoccerNet tracking
clips held out from training, with SoccerNet's hand-drawn boxes as the truth. CPU rows use 2 threads,
the size of a free cloud CPU. Measured on 28 November 2026 (`evidence/deployment_benchmark.json`):

| Form | Runs on | Median time a frame | mAP50 | mAP50-95 | Players found |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32, 1280 px | RTX 3090 | 35.7 ms | 0.839 | 0.502 | 97.0% |
| PyTorch FP16, 1280 px (the app's pipeline) | RTX 3090 | 22.1 ms | 0.838 | 0.497 | 97.1% |
| TorchScript FP16, 1280 x 736 (TorchServe) | RTX 3090 | 27.3 ms | 0.841 | 0.502 | 97.0% |
| PyTorch FP32, 960 px | 2 CPU threads | 860 ms | 0.833 | 0.493 | 97.0% |
| ONNX FP32, 960 x 544 | 2 CPU threads | 892 ms | 0.833 | 0.493 | 97.0% |
| ONNX INT8, 960 x 544 (cloud) | 2 CPU threads | 353 ms | 0.832 | 0.493 | 96.9% |

- **FP16 on the GPU** is 1.6 times faster than FP32 with no loss of accuracy. TorchServe's path is a
  few milliseconds slower than the app's because the request's JPEG is decoded and resized on the CPU.
- **INT8 on the CPU** is 2.5 times faster than FP32 and 3.3 times smaller, for 0.001 mAP50. The
  detection head is left in FP32 (its box decoding loses accuracy when quantised and costs little).
  Calibration used 120 other held-out frames.
- **A 16:9 input** (1280 x 736, 960 x 544) instead of a square wastes nothing on padding for broadcast
  video, the same trick as the app's rectangular inference; it cut the CPU time by about 40%.
- **960 px for the cloud** keeps 97% of players found; small, distant players are what it loses first.

## Files

| File | What it does |
| --- | --- |
| `export_models.py` | Exports the trained detector to TorchScript FP16, ONNX FP32 and ONNX INT8 into `<weights>/deploy/` |
| `benchmark.py` | The table above |
| `detector_core.py` | Pre- and post-processing shared by every deployment: letterbox, the pipeline's thresholds (confidence 0.1, NMS IoU 0.5), class-aware NMS, two teams by shirt colour, drawing |
| `torch_detector.py` | The TorchScript model with GPU-side scaling and filtering (used by TorchServe and the benchmark) |
| `torchserve/` | TorchServe handler, `config.properties`, `Dockerfile`, `serve.ps1` (archive, build, run) and `client.py` |
| `export_pipeline_models.py`, `check_pipeline_models.py` | Export the pitch-keypoint, identity and legibility models to INT8 ONNX, and check them against the originals |
| `cloud/` | The static page (`index.html`, `app.js`, `detector.js`), the browser pipeline (`pipeline/`: models, motion, tracker, calib, homography, ball, identity, events, stats, run, viewer), the Space card, examples with credits, and `publish.py` |

## Local: TorchServe on the GPU

Needs Docker Desktop with the WSL 2 backend and GPU support.

```powershell
# from PitchProfile/, with the Ultralytics 8.4 environment
python deploy/export_models.py --only torchscript
.\deploy\torchserve\serve.ps1          # model archive, image, container on ports 8090-8092
python deploy/torchserve/client.py frame.jpg --out annotated/ --repeat 30
.\deploy\torchserve\serve.ps1 -Stop
```

`serve.ps1` builds `football_detector.mar` with `torch-model-archiver` (the TorchScript weights, the
handler, `detector_core.py` and `torch_detector.py`), builds an image from `pytorch/torchserve:latest-gpu`
with OpenCV added, and starts it with `--gpus all`. TorchServe's own ports 8080 to 8082 are published on
8090 to 8092, because 8081 is often taken.

Request: `POST /predictions/football_detector` with the JPEG or PNG as the body. Add the header
`X-Draw: 1` to get the annotated image back as base64. A real reply for a 1080p frame (only the first
detection shown):

```json
{"detections": [{"box": [1073.8, 544.1, 1135.7, 700.9], "score": 0.894, "class": "player", "team": "A"}],
 "summary": {"players": 18, "team_a": 10, "team_b": 8, "goalkeepers": 1, "referees": 1, "ball": true},
 "timing_ms": {"decode": 17.3, "detector": 22.2, "teams": 1.7},
 "model": "YOLO26x football detector, FP16 TorchScript, 1280 x 736"}
```

Measured with `client.py` over 87 requests of three 1080p frames: 20.9 ms median in the detector,
57 ms median round trip over HTTP. Management API on 8091 (`GET /models`), metrics on 8092.

## Cloud: the pipeline in the browser

```powershell
python deploy/export_models.py --only int8                 # the detector
python deploy/export_pipeline_models.py                    # pitch keypoints, identity, legibility
python deploy/check_pipeline_models.py                     # INT8 against the original models
python deploy/cloud/publish.py --space <user>/pitchprofile-football-detector
```

Hugging Face now charges for Spaces that run a server (Gradio, Docker), even on its free CPU, while
static Spaces stay free. So the cloud deployment is a static site: the page downloads four INT8 models
(245 MB, from Hugging Face's CDN, once per visit) and runs the pipeline in the visitor's browser with ONNX
Runtime Web. Nothing is uploaded, so it costs nothing and scales with its visitors. The Space card sets
the cross-origin isolation headers that let WebAssembly use several threads; the same folder works on
Vercel, Netlify or GitHub Pages with those headers.

### What runs in the browser

| Stage | In the browser | Port of |
| --- | --- | --- |
| A | Our YOLO26x (INT8); the HSV-histogram camera-cut detector (same bins and threshold); tracking with the BoT-SORT settings (two-stage matching, score fusion, about a second of memory) and camera-motion compensation | `match_analysis.py`, `config/botsort_match.yaml` |
| B | NBJW HRNetV2-W48 pitch keypoints (INT8), the same peak decoding, RANSAC homography and validity checks; homographies carried between fits by the measured camera motion; shirt-colour K-means teams; the same one-ball-per-frame path search; attack direction | `fieldcal.py`, `kits.py`, `match_post.py` |
| C | Our CLIP ViT-B/16 identity model and the ResNet-34 legibility model (INT8): legible thumbnails vote on shirt numbers; segments grouped into players by number and appearance | `identity_model.py`, `match_identity.py` |
| D | The possession rules: touches, spells, deflections, passes (complete, intercepted), carries, interceptions, recoveries, clearances, pressures | `match_events.py` |
| E | Distance, top speed and on-ball counts per player; possession, passes and the rest per team | `match_stats.py` |

The page draws every model's output on the clip (boxes in kit colours, pitch lines from the homography,
the ball, shirt numbers, the current event), with a pitch map, an event feed, and team and player tables.

### The INT8 models against the originals

`check_pipeline_models.py`, held-out SoccerNet frames and player crops, 4 CPU threads
(`evidence/pipeline_models_check.json`):

| Model | FP32 to INT8 | Agreement with the PyTorch model | Time on 4 threads |
| --- | --- | --- | --- |
| Pitch keypoints | 264 to 68 MB | Valid fit on 40 of 40 frames (as PyTorch); projected points within 0.17 m (median) | 0.81 s a frame |
| Identity | 345 to 89 MB | Same shirt digits on 98% of crops; embedding cosine 0.988 | 36 ms a crop |
| Legibility | 85 to 21 MB | Same legible or not legible call on 98.7% of crops | 6 ms a crop |

The JavaScript keypoint decoding matches the Python decoding exactly on the same heatmaps (same
keypoints, 0 px difference), and the JavaScript homography fit recovers a known homography exactly with
outliers rejected.

### The browser pipeline against the Python pipeline

The same 16 seconds of Chelsea v Manchester United (match time 2:28 to 2:44), both at 12.5 samples a
second; the browser run on the project machine in Chrome (`evidence/browser_pipeline_check.json`):

| | In the browser | Python pipeline |
| --- | --- | --- |
| Tracklets | 37 | 38 |
| Pitch fitted | 62 of 67 attempts | every frame mapped |
| Ball found | 181 of 200 frames | 197 of 199 |
| Possession spells | 7 | 9 |
| Passes, carries, pressures | 5, 2, 4 | 8, 5, 6 |
| Interceptions, recoveries | 2, 4 | 1, 2 |
| Shirt numbers read | 8, all worn in that match (Darmian 36, Fellaini 27, Carrick 16, Azpilicueta 28, Mikel 12, Matić 21, Zouma 5, Fàbregas 4) | 23 players named, with the line-up |

It took 193 s (177 s for detection, cuts, tracking and calibration, 16 s for identity): about 0.44 s a
frame for the detector and 1.0 s per pitch fit, which runs every fourth frame. On the live Space, a 10 s
clip took 135 s, including 21 s to download and prepare the models.

### Limits

- **The action spotter stays local.** T-DEED reads 100 frames of 796 x 448 at once. Exported to ONNX it
  matches PyTorch exactly and takes 3.1 s per clip on 4 threads, but it needs about 5 GB of memory per
  clip, beyond WebAssembly's 4 GB. So shots, tackles, headers, blocks and crosses come only from the local
  app; the browser's events come from the possession rules.
- **Names from line-ups stay local**; the browser shows shirt numbers.
- **The pitch needs to be in view.** The keypoint network was trained on broadcast cameras. The page's
  example clip (*U19 Inter v Ajax*, CC BY 2.0, filmed from pitch level) shows too few pitch markings:
  the pitch was fitted on 0 of 32 attempts in its first 10 s, and the Python pipeline fits only 2 or 3 of
  33 of its frames. Detection, tracking, teams, the ball and identity still run; positions, distances and
  events need the fit, and the page says so. Openly licensed broadcast footage could not be found and
  SoccerNet video cannot be published, so the broadcast results above come from the local run.
- **Clips are short** (up to 30 s): all four models run on the visitor's processor.

## What is not deployed in the cloud

The action spotter and line-up names (above), whole matches (a half takes 25 to 30 minutes even on a
GPU), the review desk, and SoccerNet video, which cannot be redistributed.
