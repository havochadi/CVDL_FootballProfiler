# Deploying the football detector

The detector (our retrained YOLO26x) is deployed two ways, each with a model optimised for where it runs:

| | Local | Cloud |
| --- | --- | --- |
| Where | This machine's NVIDIA GPU, in Docker | Hugging Face Space (static, free), run in the visitor's browser |
| Serving | TorchServe 0.12 | ONNX Runtime Web 1.31 (WebAssembly, multi-threaded) |
| Model | TorchScript, FP16, 1280 x 736 input | ONNX, INT8 (static QDQ quantisation), 960 x 544 input |
| Size | 112 MB | 67 MB |
| Time a frame | 27 ms (21 ms inside TorchServe) | 353 ms on 2 CPU threads; about 0.7 s in a desktop browser |
| Address | `http://127.0.0.1:8090/predictions/football_detector` | https://huggingface.co/spaces/havochadi/pitchprofile-football-detector |

The full PitchProfile app (all five model groups, the Studio and the review desk) is a third, local
deployment: see [../README.md](../README.md).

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
| `cloud/` | The static web page (`index.html`, `app.js`, `detector.js`, a JavaScript port of `detector_core.py`), its Space card, example images with credits, and `publish.py` |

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

## Cloud: a static Space, run in the browser

```powershell
python deploy/export_models.py --only int8
python deploy/cloud/publish.py --space <user>/pitchprofile-football-detector
```

Hugging Face now charges for Spaces that run a server (Gradio, Docker), even on its free CPU, but
static Spaces stay free. So the cloud deployment is a static site: the page downloads the INT8 model
(67 MB, from Hugging Face's CDN) and runs it in the browser with ONNX Runtime Web. Nothing is uploaded,
so it scales with its visitors at no cost. The Space card sets the cross-origin isolation headers that
let WebAssembly use several threads. The same folder works on Vercel, Netlify or GitHub Pages with
those two headers set.

Tested on the live Space (28 November 2026, Chrome): model ready in 7 to 10 s, 8 threads; the
Manchester derby example finds 14 players split 8 and 6 between the kits and the ball, in 0.75 s; the
crowd-only example finds no players.

The detector is trained on broadcast camera angles. Elevated, wide shots work; pitch-side photos and
close-ups do not (on two such photos it found 2 and 3 players), which the page says.

## What is not deployed

The cloud page runs the detector and the team split only. Tracking, pitch mapping, identity, the action
spotter and the statistics need the whole half and a GPU, and stay in the local app. SoccerNet video
cannot be redistributed, so the cloud page ships openly licensed example photos instead.
