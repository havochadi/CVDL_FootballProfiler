# PitchProfile: football broadcast video to player statistics

PitchProfile watches a full football broadcast and works out, for every player it can see, who they are, what they did with the ball and how they moved. It turns 90 minutes of TV footage into named player profiles with heatmaps, distance and sprints, passes, carries, shots, tackles, headers, pressures, off-ball runs and percentile rankings against players in the same position. It runs on one NVIDIA GPU, from the video alone, and can also follow a match live.

AAI3001 Computer Vision and Deep Learning, Group project.

<p align="center">
  <img src="docs/media/live-mode.gif" width="720" alt="Live mode: YOLO26x detection, BoT-SORT tracking, team colours and a pitch map running in real time on a broadcast">
  <br><sub>Live mode on Chelsea v Manchester United: our YOLO26x detector, tracker, team colours and pitch map at 12.5 samples a second on one RTX 3090.</sub>
</p>

**Demo video (4 min):** [docs/media/demo.mp4](docs/media/demo.mp4) walks through the match library, the match centre with every model's overlay, the five model pages, match stats, live mode on a YouTube match, TorchServe, and the pipeline published on Hugging Face running in the browser on a second match (Barcelona v Celtic).
**Published on Hugging Face, try it in your browser:** [huggingface.co/spaces/havochadi/pitchprofile-football-detector](https://huggingface.co/spaces/havochadi/pitchprofile-football-detector) (free, no install). Detection, tracking, the pitch map, teams, the ball, shirt numbers, events and statistics run on your own device, on a clip you choose.

[![Demo video: the PitchProfile Studio with the model overlay](docs/media/demo-poster.jpg)](docs/media/demo.mp4)

## Contents

- [What it does](#what-it-does)
- [The app](#the-app)
- [How it works](#how-it-works)
- [Our own data and labels](#our-own-data-and-labels)
- [Models we trained](#models-we-trained)
- [Results](#results)
- [Deployment](#deployment)
- [How it compares](#how-it-compares)
- [Run it](#run-it)
- [Repository map](#repository-map)
- [Team](#team)
- [Limitations and next steps](#limitations-and-next-steps)

## What it does

- A YOLO26x detector we retrained on curated SoccerNet frames finds players, goalkeepers, referees and the ball. BoT-SORT with camera-motion cancelling tracks them, and a camera-cut detector restarts tracking at each of the 700 or so cuts in a broadcast match.
- A 57-point pitch-keypoint network fits a homography, so every player and the ball get a position in metres on a 105 by 68 m pitch. Kit colours split the players into two teams.
- Shirt numbers are read from each player's thumbnails, our fine-tuned CLIP identity model links the same player across camera cuts, and the match-day line-up turns numbers into names and portraits.
- A fine-tuned T-DEED video model spots shots, tackles, blocks, headers, crosses and throw-ins. Possession rules over the tracked positions find passes, carries, take-ons, interceptions, recoveries and pressures. Each action is credited to a player.
- The events and movement become over 40 statistics per player and per team, per 90 minutes on screen or per 100 touches, with percentile profiles by position.
- Every model has a page in the app with its benchmark scores and what it did on the current match. A review desk lets a person correct identities and teams, and the corrections survive re-analysis.

## The app

| Match centre | Live mode |
| --- | --- |
| ![Match centre: replay with the model overlay, tactical map, model estimates and event feed on one clock](docs/media/match-centre.png) | ![Live mode: real-time detection, tracking, team colours and pitch map with speed and delay readouts](docs/media/live-mode.png) |
| Replay, tactical map, event feed and statistics on one video clock. The overlay draws detections, team colours, shirt numbers, events and speed, each switchable. | Detector, tracker, cut detector, team colours and pitch map running on a replay, stream, camera or YouTube link, with the delay and processing rate shown. |
| **Match stats** | **Player review desk** |
| ![Match stats: team comparison bars for possession, passing, attacking, defending and movement](docs/media/match-stats.png) | ![Review desk: player queue, match footage with the player highlighted, identity confirmed by a reviewer](docs/media/review-desk.png) |
| Both teams side by side and a sortable table of every player. | Work through each player with their footage, confirm or correct who they are, and check their event maps and percentile profile. |
| **A model's page (detection and tracking)** | **Match library** |
| ![Detection and tracking page: HOTA, IDF1, player time detected, ball found, plus this match's charts](docs/media/model-detection.png) | ![Match library: six analysed matches and an upload panel](docs/media/match-library.png) |
| Each of the five model groups has a dashboard: held-out benchmark results, this recording's charts, and the annotated replay. | Open a saved analysis or upload footage of any length. |

More screenshots: [pitch mapping](docs/media/model-pitch.png), [player identity](docs/media/model-identity.png), [events](docs/media/model-events.png), [all models at the playhead](docs/media/all-models.png).

## How it works

```mermaid
flowchart LR
    V["Broadcast video<br>25 fps, 720p"] --> S["Sample<br>12.5 per second"]
    S --> D["A · Detect<br>YOLO26x, retrained"]
    D --> C["A · Camera cuts<br>HSV histogram"]
    C --> T["A · Track<br>BoT-SORT + optical flow"]
    T --> P["B · Pitch mapping<br>HRNet keypoints, homography"]
    P --> K["B · Teams, ball path<br>kit clustering, shortest path"]
    K --> I["C · Identity<br>shirt numbers, CLIP ViT-B/16,<br>line-ups"]
    V --> SP["D · Action spotter<br>T-DEED, fine-tuned"]
    K --> R["D · Event rules<br>possession, passes, carries"]
    SP --> M["D · Merge and credit<br>each action to a player"]
    R --> M
    I --> M
    M --> ST["E · Statistics<br>per player, per team,<br>percentile profiles"]
    ST --> APP["Studio and review desk"]
    H["Human review<br>identities, teams"] -.-> I
    H -.-> K
```

| Stage | What happens | Model or method | Owner |
| --- | --- | --- | --- |
| A. Detect and track | Players, goalkeepers, referees and the ball in every sampled frame; tracklets within each camera shot; camera cuts; tracklets joined across short gaps | YOLO26x (ours), BoT-SORT with sparse optical-flow camera compensation, HSV-histogram cut detector | Hadi |
| B. Pitch and teams | Positions in metres, team from kit colour, attack direction, one ball path per half | No-Bells-Just-Whistles HRNetV2-W48 (57 keypoints), RANSAC homography with smoothing, CIELAB K-means, global shortest path | Fazil |
| C. Identity | Shirt numbers read per segment; segments linked across cuts by number and appearance; numbers mapped to the match-day line-up | ResNet-34 legibility + PARSeq reader, CLIP ViT-B/16 identity model (ours) | Aamir |
| D. Events | Actions spotted from video and found from possession, merged and credited to a player | T-DEED (fine-tuned by us), hand-written possession rules | Hasif |
| E. Statistics | Per-player and per-team statistics, off-ball runs, percentile profiles by position | `match_stats.py`, `match_movement.py`, `match_profiles.py` | Danish |

Detection is the only slow GPU stage (25 to 30 minutes per half on an RTX 3090). Its raw output is saved, so every later stage can be re-run from it in a few minutes. `PitchProfile/football_profiler/match_pipeline.py` runs the stages in order.

## Our own data and labels

The full write-up is in **[docs/OUR_DATA.md](docs/OUR_DATA.md)**. In brief:

### A clip we labelled ourselves

Ten minutes of Chelsea v Manchester United, labelled frame by frame: 31 actions with time, team, shirt number and player ([`labels/own_labels.csv`](PitchProfile/labels/own_labels.csv)). `scripts/own_labels.py` scores the app against it in seconds. It confirmed that the app finds actions at the right moment and gives them the right team (61% found, 89% right team) and showed that crediting the right named player is the weak stage. That finding, broken down by `credit_reasons.py`, points the next round of work at the ball detector and crediting rather than the action model.

### Labels made in the app

The review desk records identity links, line-up bindings, team assignments and reviewed shot outcomes. They are applied each time a match is processed, so a person's correction changes the statistics directly. The team made 58 identity links and 33 line-up bindings on the working set.

### Training sets we curated

We built three training sets from SoccerNet and FOOTPASS for this pipeline:

| Training set | What we did to it | Effect, measured on unseen footage |
| --- | --- | --- |
| Detector: 9,776 frames, 166,300 boxes | Mapped SoccerNet track roles to four classes, mixed 720p and 1080p frames to match our footage, held out whole clips | Tracking HOTA 48.4 to 62.8; ball found 38.6% to 81.6%; tracklets for the same people halved |
| Identity: 6.0 million thumbnails, 1,485 players | Shirt digits learned only from thumbnails a legibility model passes; team-mates as hard negatives | Visible player time correctly named 26.2% to 52.3% from the identity work alone, 57.6% with the retrained YOLO26x detector added |
| Action spotting: 53 games | Coarse FOOTPASS labels mapped onto finer classes; rare tackles and blocks weighted | Mean average precision 0.478 to 0.604 (FOOTPASS), 0.606 to 0.628 (SoccerNet BAS) |

## Models we trained

| Model | Base | How we trained it | Weights |
| --- | --- | --- | --- |
| Football detector | YOLO26x (Ultralytics 8.4), COCO weights | 12 epochs at 1280 px on our detector set, mosaic, colour jitter, flips; compared against a retrained YOLOv8x on 24 measures before adoption (it led 18) | GitHub release `detector-v4`, fetched with a SHA-256 check |
| Player identity model | CLIP ViT-B/16 | Fine-tuned end to end with three heads: tens and units digits, a 256-d supervised-contrastive embedding with team-mates as negatives, and a goalkeeper head; 10,000 steps on 48 games | Trained locally (`scripts/train_identity_models.py`); not published |
| Action spotter | T-DEED (SoccerNet 2025 team ball-action baseline) | 3,000 steps on 5 BAS and 48 FOOTPASS games, our partial-label loss for coarse labels, class weighting, early backbone frozen | Trained locally (`scripts/finetune_action_spotter.py`); the app falls back to the published baseline without it |

Pretrained as downloaded: the pitch-keypoint network, the shirt-number legibility classifier and PARSeq reader. All models and their licences: [PitchProfile/MODELS.md](PitchProfile/MODELS.md).

We tested our own ideas as hard as the models. The partial-label loss was ablated and did not beat plain labels on FOOTPASS; a fine-tuned ball-only detector was better on its own test and worse end to end; tuned tracker settings raised HOTA on clips without improving identities. All of these are recorded, with numbers, in [PitchProfile/EXPERIMENTS.md](PitchProfile/EXPERIMENTS.md) (20 experiments) and [PitchProfile/docs/GROUP_D_EVENTS.md](PitchProfile/docs/GROUP_D_EVENTS.md).

## Results

All figures are on data the models did not train on.

| What | Test set | Result |
| --- | --- | --- |
| Tracking quality | 49 SoccerNet test clips, hand-labelled | HOTA 62.8, MOTA 89.8, IDF1 71.3 (Roboflow detector: 48.4, 68.1, 56.0) |
| Ball found in frame | Same clips | 81.6%, with 90.4% of reported balls right |
| Player boxes found | 3 FOOTPASS games, 2.0 million player-frames | 94.1% of visible player time |
| Camera cuts | SoccerNet camera-change labels, 3 matches | 97% of abrupt cuts and logo wipes, 89% of fades, 1.2% false |
| Pitch calibration | Chelsea v Burnley, fixed image points | Jitter 0.18 m (90th percentile), down from 1.1 m |
| Attack direction | 8 halves with a visible kick-off | 8 of 8 |
| Shirt numbers | SN-Jersey-2023 test, 1,211 tracklets | 80.3% read correctly |
| Identity | 3 FOOTPASS games | Names right when given: about 95%; goalkeepers found at 90% recall and 99% precision |
| Action spotting | FOOTPASS / SoccerNet BAS held-out games | mAP 0.604 / 0.628; passes and carries AP about 0.9 |
| Shots | SoccerNet labels, held-out test halves | Precision 0.78, recall 0.63 |
| Pass logic on perfect positions | SoccerTrack v2 | Precision 0.69, recall 0.70; per-player pass counts r = 0.89 |
| Live speed | Chelsea v Manchester United, RTX 3090 | 12.5 of 12.5 samples a second, 0 skipped, 52 ms mean delay |

## Deployment

### Published on Hugging Face

PitchProfile is published as a public Hugging Face Space, free for anyone to open:
**[huggingface.co/spaces/havochadi/pitchprofile-football-detector](https://huggingface.co/spaces/havochadi/pitchprofile-football-detector)**

The Space runs the PitchProfile pipeline on a short clip inside the visitor's browser. Open the page,
choose a clip (or the example) and press **Run the pipeline**. The page downloads four INT8 models once
(245 MB, from Hugging Face's CDN) and runs them on your own device with ONNX Runtime Web; the video is
never uploaded. Ten seconds of video take about two minutes on a desktop.

| Stage | What runs in the browser |
| --- | --- |
| A. Detect and track | Our YOLO26x detector (INT8), the camera-cut detector, tracking with the app's BoT-SORT settings and camera-motion compensation |
| B. Pitch and teams | The pitch-keypoint network (INT8) and a RANSAC homography, so every player and the ball have positions in metres; kit-colour teams; the ball path; attack direction |
| C. Identity | Our identity model and the shirt-legibility model (INT8): shirt numbers, players grouped by number and appearance |
| D. Events | The app's possession rules: passes, carries, interceptions, recoveries, clearances, pressures |
| E. Statistics | Distance, top speed and on-ball counts per player; possession and passes per team |

The result is the clip with every model's output drawn on it (boxes in kit colours, shirt numbers, the
fitted pitch lines, the ball, the current event), a pitch map, the event feed, and team and player
tables. A second tab runs the detector alone on one image.

![The Hugging Face page: the pipeline running in the browser, with boxes in kit colours, shirt numbers, the fitted pitch lines, the ball, a pitch map and the event feed](docs/media/cloud-pipeline.png)

Checked against the original models and the Python pipeline:

- The INT8 detector scores mAP50 0.832 against 0.833 in FP32 on held-out SoccerNet frames, 2.5 times faster on CPU and 3.3 times smaller. The pitch, identity and legibility models agree with their originals on 40 of 40 pitch fits, 98% of shirt digits and 98.7% of legibility calls.
- On the same 16 seconds of Chelsea v Manchester United, the browser made 37 tracklets against the Python pipeline's 38, fitted the pitch on 62 of 67 attempts and read 8 shirt numbers, all worn in that match.
- On the live Space a 10-second clip took 135 seconds, including 21 seconds to download and prepare the models.

What it does not do:

- **No action spotter.** T-DEED needs about 5 GB of memory per 8-second clip, more than a browser allows, so shots, tackles, headers, blocks and crosses come only from the local app.
- **No names from line-ups**; the page shows shirt numbers.
- **The pitch fit needs a broadcast-style view.** The example clip is the only openly licensed match footage we found and is filmed from pitch level, so its pitch is rarely fitted and it shows detection, tracking, teams, the ball and identity but few positions or events. A broadcast clip gives the full result. SoccerNet video cannot be published.
- **Short clips only** (up to 30 seconds), since the models run on the visitor's processor.

Hugging Face now charges for Spaces that run a server, while static Spaces stay free, so the page is a
static site whose visitors run the models themselves. It would deploy the same way on Vercel.

### Locally

- **The app** runs the whole pipeline on whole matches on the GPU, with the Studio and the review desk (see [Run it](#run-it)).
- **TorchServe** serves the detector as an FP16 TorchScript model in Docker on the GPU: 27 ms a frame (21 ms inside the server), mAP50 0.841 against the app's 0.838.

Build steps, every benchmark and the file layout: **[PitchProfile/deploy/README.md](PitchProfile/deploy/README.md)**.

## How it compares

PitchProfile against the past AAI3001 projects in the course briefing and Roboflow's open-source football pipeline. The full table, with sources and caveats, is in **[docs/COMPARISON.md](docs/COMPARISON.md)**.

| | PitchProfile | Football Detection & Segmentation (past) | Roboflow `sports` | Traffic Flow (past) | 3D Print Failure (past) |
| --- | --- | --- | --- | --- | --- |
| Detect and track | Yes, retrained YOLO26x + BoT-SORT, HOTA 62.8 | Detection | Yes | Detection | Detection |
| Pitch coordinates | Yes, metres | Radar | Radar | n/a | n/a |
| Teams | Yes, with manual fix | Yes (I-JEPA) | Yes (SigLIP) | n/a | n/a |
| Names each player | Yes | Not shown | No | n/a | n/a |
| Actions credited to players | Yes, 15 types | Not shown | No | n/a | n/a |
| Per-player statistics | 40+, percentiles | Not shown | No | Counts | n/a |
| Full matches with camera cuts | Yes | Not shown | No | n/a | n/a |
| Own annotation | Yes | Not shown | No | Yes | Yes |
| Measured on held-out labels | Yes, end to end | Not shown | Partly | Not shown | Not shown |
| Real time | Yes, 12.5 samples/s | Not shown | No | n/a | Yes |
| Deployed locally and in the cloud | Yes: TorchServe (GPU) and the pipeline in the browser | Not shown | No | Not shown | Hosted web app |

The past football project and the Roboflow demo answer "where are the players, and which team". PitchProfile answers "who did what, and how well", on whole matches rather than clips, and measures each step against ground truth.

## Run it

Windows, Python 3.12 or 3.13, an NVIDIA GPU (developed on an RTX 3090, 24 GB). From `PitchProfile/`:

```powershell
.\setup.ps1 -Dev                                              # venv, CUDA PyTorch, dependencies
.\.venv\Scripts\python.exe scripts\fetch_football_models.py   # weights, SHA-256 checked
.\start.ps1                                                   # http://127.0.0.1:8000
```

Then:

- Analyse a match: upload a video in **Match library**, or run `.\.venv\Scripts\python.exe scripts\analyse_matches.py` for the SoccerNet working set (about 30 minutes per half).
- Go live: open **Live**, pick an analysed match or paste a stream address, press Start. YouTube links need `pip install -r requirements-live.txt` and Node.js.
- Check it: `.\.venv\Scripts\python.exe -m pytest -q`, `scripts\doctor.py`, `scripts\check_ui_smoke.py`.
- Score it against our labels: `.\.venv\Scripts\python.exe scripts\own_labels.py check --dataset sn-20160207-chelsea-manchester-united --labels labels\own_labels.csv --clip-start 15:00 --clip-length 10:00 --sample`

Match video, weights and analysis outputs are not in git (size and the SoccerNet NDA). They live on a data drive set in `PitchProfile/.data-location`. Full setup, data layout and commands: [PitchProfile/README.md](PitchProfile/README.md).

## Repository map

```
README.md                       this page
docs/
  OUR_DATA.md                   our labels, curated training sets, test sets
  COMPARISON.md                 competitor analysis
  media/                        screenshots, the live-mode clip and the demo video
PitchProfile/                   the app
  football_profiler/            pipeline, models' code, web server (FastAPI)
  static/                       Studio and review desk (HTML, JS, CSS)
  scripts/                      analysis, training, evaluation, data download
    training/                   detector training set and training
    evaluation/                 tracking, ball, cuts, live speed, tracker comparison
  labels/own_labels.csv         our hand-labelled clip
  config/                       tracker settings
  deploy/                       model export, benchmark, TorchServe (local) and the in-browser Space (cloud)
  tests/                        automated tests
  docs/                         group notes (detection and tracking, events)
  EXPERIMENTS.md                every detection and tracking experiment
  FULL_MATCH_ANALYSIS.md        how a half is analysed, every statistic's definition
  DETECTION_RESEARCH.md         research behind the changes, identity measurements
  MODELS.md                     every model, what was retired, licences
PitchProfileDeck/SOURCES.md     sources for the presentation
```

Further reading:

| Topic | Document |
| --- | --- |
| Detection and tracking (Group A) | [PitchProfile/docs/GROUP_A_DETECTION_TRACKING.md](PitchProfile/docs/GROUP_A_DETECTION_TRACKING.md), [PitchProfile/EXPERIMENTS.md](PitchProfile/EXPERIMENTS.md) |
| Events and action spotting (Group D) | [PitchProfile/docs/GROUP_D_EVENTS.md](PitchProfile/docs/GROUP_D_EVENTS.md) |
| Statistics definitions, live mode, accuracy | [PitchProfile/FULL_MATCH_ANALYSIS.md](PitchProfile/FULL_MATCH_ANALYSIS.md) |
| Identity and research notes | [PitchProfile/DETECTION_RESEARCH.md](PitchProfile/DETECTION_RESEARCH.md) |
| Models and licences | [PitchProfile/MODELS.md](PitchProfile/MODELS.md), [PitchProfile/THIRD_PARTY_NOTICES.md](PitchProfile/THIRD_PARTY_NOTICES.md) |
| What was run on the project machine | [PitchProfile/LOCAL_VERIFICATION.md](PitchProfile/LOCAL_VERIFICATION.md) |
| Deployment of the detector | [PitchProfile/deploy/README.md](PitchProfile/deploy/README.md) |
| Quick start | [PitchProfile_Start_Here.md](PitchProfile_Start_Here.md) |

## Team

<p align="center">
  <img src="docs/media/team.jpg" width="720" alt="Team 25 from the Singapore Institute of Technology: Hasif, Danish, Hadi, Fazil and Aamir">
  <br><sub>Team 25, Singapore Institute of Technology. From left: Hasif, Danish, Hadi, Fazil, Aamir.</sub>
</p>

| Member | Part |
| --- | --- |
| Hadi | A. Detection, tracking, camera cuts, segment joining; integration, Studio, live mode and deployment |
| Fazil | B. Pitch mapping, teams, ball path |
| Aamir | C. Player identity |
| Hasif | D. Events and action spotting; own labelled clip; model performance page |
| Danish | E. Statistics and profiles |

## Limitations and next steps

- It only sees what the camera shows. Players off screen get no events or distance, so figures are per minute on screen.
- Naming is partial. About 58% of visible player time is correctly named on FOOTPASS; the rest keeps team-level statistics. The naming thresholds were tuned on the earlier detector and are due to be re-tuned for YOLO26x.
- Crediting is the weak link. Actions are found at the right moment, but the right named player is credited for 38% to 40% of passes on FOOTPASS and 1 of 17 actions on our clip, mostly because the ball is not seen at that moment.
- Tackles are rare in every dataset and the spotter's tackle AP is about 0.1. More labelled tackles are the fix.
- The cloud deployment runs short clips and leaves out the action spotter and line-up names; it needs broadcast-style footage for the pitch fit.

Next steps, in order of measured value: a multi-frame ball detector, more own-labelled clips (tackles first), retraining identity on review-desk corrections, and a model that credits players directly.

## Licences and acknowledgements

Our code builds on Ultralytics YOLO (AGPL-3.0), No-Bells-Just-Whistles (GPL-2.0), the jersey-number pipeline of Koshkina and Elder (CC BY-NC 3.0 weights), PARSeq (Apache-2.0), SoccerNet's T-DEED baseline (GPL-3.0), TrackEval, TorchServe (Apache-2.0) and ONNX Runtime (MIT). Data from SoccerNet, FOOTPASS and SoccerTrack v2 is used for research under their terms and is not redistributed here. Details: [PitchProfile/THIRD_PARTY_NOTICES.md](PitchProfile/THIRD_PARTY_NOTICES.md).
