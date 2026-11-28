# Local verification

What was run and measured on the project machine (Windows 11, AMD Ryzen 9 7950X, NVIDIA RTX 3090
24 GB, data on `D:\CVDL Football Data`), newest first. Measurements behind each model are in
[EXPERIMENTS.md](EXPERIMENTS.md) (detection and tracking), [DETECTION_RESEARCH.md](DETECTION_RESEARCH.md)
(identity and the action spotter) and [docs/GROUP_D_EVENTS.md](docs/GROUP_D_EVENTS.md) (events). Report
files are in `D:\CVDL Football Data\PitchProfile\evidence`.

## How to repeat the checks

```powershell
.\.venv\Scripts\python.exe scripts\doctor.py                       # GPU, ffmpeg, weights, data folder
.\.venv\Scripts\python.exe -m pytest -q                             # automated tests (disposable data folders)
.\.venv\Scripts\python.exe scripts\check_ui_smoke.py                # the real interface in a browser, read-only
.\.venv\Scripts\python.exe scripts\evaluate_events_soccertrack.py   # event logic against SoccerTrack ground truth
.\.venv\Scripts\python.exe scripts\evaluate_jersey_reader.py        # shirt-number reader against SN-Jersey-2023
.\.venv\Scripts\python.exe scripts\evaluation\evaluate_tracking_sn.py   # detector and tracker against SoccerNet labels
.\.venv\Scripts\python.exe deploy\benchmark.py                      # every deployed form of the detector
```

## 28 November 2026: deployment and clean-up

| Check | Result |
| --- | --- |
| Detector exported (`deploy/export_models.py`) | TorchScript FP16 at 1280 x 736 (112 MB), ONNX FP32 at 960 x 544 (223 MB), ONNX INT8 at 960 x 544 (67 MB, static QDQ, calibrated on 120 held-out frames) |
| Each form scored on 150 held-out SoccerNet frames (`deploy/benchmark.py`, `evidence/deployment_benchmark.json`) | PyTorch FP16 GPU 22.1 ms, mAP50 0.838; TorchScript FP16 GPU 27.3 ms, 0.841; ONNX FP32 on 2 CPU threads 892 ms, 0.833; ONNX INT8 on 2 CPU threads 353 ms, 0.832. Players found 96.9% to 97.1% in every form |
| TorchServe 0.12 in Docker with the GPU (`deploy/torchserve/serve.ps1`) | Healthy; 87 requests of three 1080p frames: detector 20.9 ms median, HTTP round trip 57 ms median; annotated replies checked by eye (teams, goalkeeper, referee and ball right) |
| Cloud page, local container test | The same page served with cross-origin isolation headers: model ready, 8 WebAssembly threads; Manchester derby example 14 players (8 and 6 by kit) and the ball; crowd-only example no players; a 5 s clip, 16 frames at 712 ms each |
| Cloud page, live on Hugging Face | https://huggingface.co/spaces/havochadi/pitchprofile-football-detector: model downloaded and ready in 7 to 10 s; same results as above in 0.72 to 0.78 s an image; thumbnails and preview load, no console errors |
| JavaScript port against Python | On the same frame both split the 16 players into the same two groups but one |
| Pipeline models in INT8 (`deploy/check_pipeline_models.py`) | Pitch keypoints: valid on 40 of 40 held-out frames, as PyTorch, projections within 0.17 m; identity: same digits on 98% of crops, embedding cosine 0.988; legibility: same call on 98.7%. 0.81 s, 36 ms and 6 ms on 4 threads |
| The whole pipeline in the browser against the Python pipeline, same 16 s of Chelsea v Manchester United, 12.5 samples a second | Tracklets 37 against 38; pitch fitted on 62 of 67 attempts; ball in 181 of 200 frames (Python 197 of 199); possession spells 7 against 9; 8 shirt numbers read, all worn in that match (`evidence/browser_pipeline_check.json`) |
| The whole pipeline on the live Space | 10 s clip in 135 s, including 21 s to download and prepare the four models; no console errors |
| Action spotter in the browser, tried | T-DEED exported to ONNX matches PyTorch exactly, 3.1 s per clip on 4 threads, but needs about 5 GB of memory per clip; not deployed in the cloud |
| Code clean-up | Removed the unused PFF FC importer and its test, the SkillCorner-only "earlier matches" panel and endpoint, the prototype's demo builder and the Studio's unreachable diagnostics dialog; Studio benchmark figures moved to YOLO26x |
| Tests after the clean-up | `pytest`: **218 passed** (224 before; the six removed tests covered the PFF importer) |

## 25 November 2026: live mode, detector confidence, tracker comparison

| Check | Result |
| --- | --- |
| Live mode (`scripts/evaluation/measure_live.py`, E18) | 3 minutes of Chelsea v Manchester United: 12.51 of 12.5 samples a second, none skipped, mean delay 52 ms; a YouTube link 12.49 samples a second with 47 ms of work per sample |
| Why the detector's mean confidence fell (E19) | Scores shifted, not quality: on the same 206,559 people the retrained boxes fit the labels better (IoU 0.793 to 0.833) and find 14 points more people |
| BoT-SORT against other trackers on the same boxes (E20) | HOTA 62.8 (optical flow), 62.9 (ORB, 4 times slower), 52.5 (no camera motion), 50.4 (ByteTrack) |
| Tests | `pytest`: 224 passed; `check_ui_smoke.py` passed |

## 22 and 23 November 2026: switch to YOLO26x and six matches re-run

| Check | Result |
| --- | --- |
| Detector switch | `football_models.PLAYER_WEIGHTS` points at the YOLO26x; Ultralytics 8.4.214; weights published as GitHub release `detector-v4` and fetched with a SHA-256 check |
| Re-run | Villarreal v Real Madrid, Dortmund v Wolfsburg, Barcelona v Celtic, Tottenham v Liverpool, Chelsea v Manchester United, Benfica v Bayer Leverkusen: 12 halves and 6 whole matches, one detector job at a time (about 30 samples a second) |
| Against the same halves with the YOLOv8x | Players per half 419 to 462 (summed), named players 216 to 221, action spots identical, no kit groups flipped |

## 16 to 18 November 2026: the retrained football detector

| Check | Result |
| --- | --- |
| Training (`scripts/training/train_football_detector.py`) | YOLOv8x and YOLO26x, 12 epochs at 1280 px on 9,776 curated SoccerNet frames, about 3 hours each; mAP50 on held-out clips 0.865 and 0.874 |
| 49 SoccerNet tracking test clips (E13) | HOTA 48.4 (Roboflow) to 62.4 (YOLOv8x) and 62.8 (YOLO26x); ball right 38.6% to 78.1% and 81.6% |
| 3 FOOTPASS games end to end (E13) | Player time detected 89.7% to 93.4% and 94.1%; passes to the right player 35.4% to 40.3% and 37.7% |
| Whole FOOTPASS halves, per camera shot (E16) | HOTA 52.9 to 56.8 with segment joining; identity switches down 64% |
| Group D merged (17 November) | 16 commits applied without conflicts; `pytest` 186 passed; live model view and model performance page checked on the demo match |
| Own labelled clip (`scripts/own_labels.py`, C9) | 31 actions: 61% found, 89% of those with the right team, 1 of 17 with the right player |
| Partial-label loss ablation (`scripts/run_loss_ablation.py`, C3) | FOOTPASS mAP 0.597 with the loss and 0.628 without; BAS 0.645 and 0.636: no gain from the loss |

## 1 October 2026: identity model on 48 games, whole matches

| Check | Result |
| --- | --- |
| Identity model retrained on all 48 FOOTPASS training games (6.0 million thumbnails, 10,000 steps) | Right name 48.9% to 53.0% of player time on FOOTPASS validation, 71.8% to 75.7% on SoccerNet tracking clips |
| Whole matches (`scripts/build_whole_matches.py`) | Both halves joined without re-encoding, kit groups matched by colour, names carried across halves: +7.6% of visible player time named right, +1.2% wrong |
| Line-up check on naming | With each team's true squad as the line-up: right names 53.0% to 64.2%, wrong 3.0% to 2.7% |

## 30 September 2026: who is who

| Check | Result |
| --- | --- |
| 3 held-out FOOTPASS games, whole pipeline | Right player for 49.8% of visible player time (26.2% on 29 September); 94.9% of given identities right; goalkeepers 89% (45%) |
| Actions credited to the right named player | Passes 17.1% to 31.6%, carries 17.2% to 32.1% |
| Identity model retrained on legible thumbnails only | Legible-thumbnail vote right for 88% of grouped time (74% before); appearance matching 98.2% of held-out tracklets; goalkeepers 90% recall at 99% precision |
| All 22 working-set halves | Detected outfield time in a player 49.8% to 87.5%; named players hold a median 59% of tracked player time |

## 29 September 2026: fine-tuned action spotter

| Check | Result |
| --- | --- |
| SoccerNet NDA data | SN-BAS-2025 and FOOTPASS unpacked on D: with the password entered at a terminal; packed at 12.5 frames a second |
| Fine-tuned spotter (`scripts/finetune_action_spotter.py`, 3,000 steps, about 3 h) | Mean average precision 0.61 to 0.63 (BAS test), 0.48 to 0.60 (FOOTPASS validation); blocks 0.18 to 0.34, headers 0.64 to 0.76, tackles 0.02 to 0.10 |
| All 22 halves re-spotted | Blocks 3.2 to 11.8 per team per half (reference 12.2), headers 3.2 to 14.0, lofted passes 6.9 to 14.4 |

## 24 to 28 September 2026: the full-match pipeline

| Check | Result |
| --- | --- |
| Event logic on SoccerTrack v2 match 117092 ground truth | Passes precision 0.69/0.66, recall 0.70/0.69 (halves 1/2); per-player pass counts r = 0.89 |
| Shirt-number reader | 80.3% of 1,211 SN-Jersey-2023 test tracklets read correctly |
| Attack direction | Correct in all 8 halves with a calibrated kick-off view |
| Action spotter, published weights, held-out SoccerNet halves | Shots 0.78 precision / 0.63 recall (the shot classifier then in use: 0.35 / 0.56; it was retired on 8 October) |
| Working set | 11 of 23 matches (22 halves): 7 train, 2 validation and 2 test matches, 6 competitions |
| Batch analysis | 15 to 25 sampled frames a second on the RTX 3090, about 30 minutes a half |
