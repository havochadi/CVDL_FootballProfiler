# Rubric evidence

The AAI3001 project rubric has five criteria. For each one this page lists what the Excellent column asks for and where the evidence sits in this repository. Where something is still missing, it says so.

| Criterion | Excellent column asks for | Status |
| --- | --- | --- |
| Dataset | Own or curated dataset; annotate own or existing data | Met |
| Model development | Architectures not previously used for the task; novel training strategies | Met |
| Model deployment | Both cloud and local deployment, with optimised models | Met |
| User interface | Intuitive, well designed, outstanding usability | Met |
| Scalability | Clear avenues for enhancement and growth | Met |

## Dataset

*Excellent: acquired own dataset or curated existing dataset; annotated own or existing dataset.*

- Our own annotation: a 10-minute clip of Chelsea v Manchester United labelled by hand, 31 actions with team and shirt number ([`labels/own_labels.csv`](../PitchProfile/labels/own_labels.csv)), plus the tool that cuts, templates and scores such clips ([`scripts/own_labels.py`](../PitchProfile/scripts/own_labels.py)).
- Human labels inside the product: the review desk and Studio record identity links, line-up bindings, team assignments and reviewed shot outcomes, which are applied every time a match is processed.
- Existing datasets curated into three training sets made for this pipeline: a 9,776-frame detector set with our class mapping, mixed 720p and 1080p frames and clip-level splits; a 6.0-million-thumbnail identity set filtered by shirt legibility; and a 53-game action-spotting set with coarse labels mapped onto finer classes.
- 23 full SoccerNet matches acquired at 720p, organised into an 11-match working set that keeps the official splits and six competitions.

Detail and measured effect: [OUR_DATA.md](OUR_DATA.md).

## Model development

*Excellent: model architectures not previously used for the similar task; any novel training strategies (loss functions, optimisers etc.).*

| Model | What is new about it | Evidence |
| --- | --- | --- |
| YOLO26x football detector | YOLO26, Ultralytics' newest family (8.4), trained by us from its COCO weights on our curated set. Roboflow's football pipeline is built on YOLOv8, and the past AAI3001 projects in the briefing name YOLO or YOLOv8. Compared head to head with a retrained YOLOv8x on 24 measures before adoption. | [EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md) E13 |
| Player identity model | Our own multi-task design on a CLIP ViT-B/16 backbone fine-tuned end to end: separate tens and units digit heads, a 256-d supervised-contrastive appearance embedding that uses team-mates in the same kit as negatives, and a goalkeeper head. Digits are learned only from thumbnails a legibility classifier passes. | [MODELS.md](../PitchProfile/MODELS.md), [DETECTION_RESEARCH.md](../PitchProfile/DETECTION_RESEARCH.md) section 6 |
| Action spotter | T-DEED (SoccerNet 2025 team ball-action baseline) fine-tuned on 53 games with a partial-label loss we wrote: a coarse FOOTPASS "pass" may be any of pass, lofted pass or free kick, so the loss accepts any of them instead of forcing one. Rare classes weighted, early backbone stages frozen. | [docs/GROUP_D_EVENTS.md](../PitchProfile/docs/GROUP_D_EVENTS.md) C3 |

Training strategies used across the three: class mapping and resolution mixing for the domain (E13), legibility-filtered supervision and team-mate hard negatives (identity), partial-label loss and class weighting (spotter), and held-out checkpoint selection throughout.

We also tested whether each strategy earned its place. The partial-label loss was put through an ablation (train with and without it, same settings): it did not beat plain labels on FOOTPASS, and helped only on the classes it targets in BAS. We kept the result in the record rather than dropping it. The same goes for the 20 detection and tracking experiments in [EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md), several of which were rejected on evidence.

## Model deployment

*Excellent: both cloud and local deployments with optimised models (for example TorchServe or a free cloud tier).*

Full guide and measurements: [PitchProfile/deploy/README.md](../PitchProfile/deploy/README.md).

| | Local | Cloud |
| --- | --- | --- |
| Optimised model | YOLO26x as FP16 TorchScript, 1280 x 736 | YOLO26x quantised to INT8 (static QDQ, calibrated), 960 x 544 ONNX |
| Served by | **TorchServe** 0.12 in Docker with the GPU (`deploy/torchserve/`) | **ONNX Runtime Web** in the visitor's browser, from a free static **Hugging Face Space** (`deploy/cloud/`) |
| Speed | 27 ms a frame (21 ms inside TorchServe, 57 ms over HTTP) | 353 ms a frame on 2 CPU threads; about 0.75 s in a desktop browser |
| Accuracy (mAP50, held-out frames) | 0.841 (the app's PyTorch FP16: 0.838) | 0.832 (FP32: 0.833) |
| Address | `http://127.0.0.1:8090/predictions/football_detector` | https://huggingface.co/spaces/havochadi/pitchprofile-football-detector |

How the models were optimised, each measured on the same 150 held-out SoccerNet frames
(`deploy/benchmark.py`):

- FP16 on the GPU: 1.6 times faster than FP32, same accuracy.
- INT8 on the CPU: 2.5 times faster and 3.3 times smaller (223 MB to 67 MB) than FP32, for 0.001 mAP50.
  The detection head stays in FP32, where quantisation would cost accuracy for little speed.
- 16:9 inputs instead of squares: broadcast frames need no padding, which cut CPU time by about 40%.

Why the cloud runs in the browser: Hugging Face now charges for Spaces that run a server (Gradio or
Docker), even on its free CPU, while static Spaces are free. A static site that ships the INT8 model and
runs it client-side is also how a model is deployed on Vercel, the briefing's example; the same folder
works there. No server, GPU or upload is needed, so it scales with its visitors at no cost.

The whole app is a third, local deployment: a FastAPI web app on the GPU machine.

- One-command setup and start (`setup.ps1`, `start.ps1`), an environment check (`scripts/doctor.py`),
  218 automated tests (`pytest`) and a browser smoke test against the real data (`scripts/check_ui_smoke.py`).
- Weights are published as GitHub release assets (`detector-v4`) and fetched with SHA-256 checks by
  `scripts/fetch_football_models.py`.
- Optimised inference: FP16 detection in batches of 8, FP16 pitch-keypoint network, bfloat16 identity
  model, mixed-precision action spotter, and a background frame reader that made the spotter 1.45 times
  faster with identical output (Group D, C5a).
- Real time: Live mode runs detection, cut detection, tracking, team colours and the pitch map at 12.5
  of 12.5 samples a second with 33 to 49 ms of work per sample on one RTX 3090
  ([EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md) E18).

## User interface

*Excellent: intuitive and well designed, with an outstanding user experience and usability.*

- **Studio** (`/`): match library with upload of any length; **Match centre** with replay, interactive tactical map, event feed and model estimates all on one video clock; model overlay with per-group toggles; **Match stats** with team comparison and sortable player tables; **Live**; and a page per model group showing benchmark results, this match's charts and the annotated replay.
- **Review desk** (`/review`): a player queue, footage beside each player, a searchable identity picker with line-up cards and portraits, bulk naming, event maps with outcome filters, percentile profiles, and a Model performance page.
- Small touches that matter in use: keyboard shortcuts (Space or K to play, J and L to seek five seconds), figures that follow the playhead ("21 of 45 passes"), plain-language reasons when a model has nothing to show ("no pitch lines or shirt numbers in this shot"), corrections that survive re-analysis, and review pages checked at phone width (390 px) with no sideways scrolling.
- Checked by `scripts/check_ui_smoke.py`, which drives the real interface in a browser against the real data and fails on any script error, failed request or unexpected write.

Screenshots: [README](../README.md#the-app).

## Scalability

*Excellent: great scalability, with clear avenues for future enhancement and growth.*

- Any length, any source: uploads of any duration, whole matches built from halves, and live input from files, streams and cameras. The upload path has also analysed an 8.5-minute 30 fps futsal video, a different format of the game from the broadcast football the models were trained on.
- Separable stages: each stage reads the previous stage's saved files, so one model can be retrained and swapped without re-running the GPU detection pass. Models load from one place (`football_models.py`) and a new detector is a weights path and a release tag.
- An open data contract: the importer takes any provider's tracking data as a documented CSV and JSON manifest (see [PitchProfile/README.md](../PitchProfile/README.md#import-tracking-data)), so statistics can also be computed from non-video sources.
- A measured growth path: the weak points are measured, so the next steps are specific: a multi-frame ball detector, more tackle labels from `own_labels.py`, retraining identity on review-desk corrections, re-tuning naming thresholds for YOLO26x, and a model that credits players directly (the SoccerNet 2026 task).
- Beyond football: detection, tracking with camera-cut handling, homography to a known playing surface and event spotting carry over to other broadcast sports with a fixed field (futsal, hockey, rugby, basketball) by retraining the detector and the keypoint model on that sport's field.
