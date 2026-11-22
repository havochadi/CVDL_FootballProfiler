# Group A — Detection & Tracking (Hadi)

Group A's part of the AIFootballProfiler repo, and only that part: the detector, the BoT-SORT tracker, segment joining and the camera-cut detector, with the scripts that train and test them and the record of every experiment. `PlayerDetectionTracking/` here is `PitchProfile/` in that repo. The other groups' code (pitch mapping, teams, ball path, identity, events, statistics) and the app's shared modules are in the main repo.

```
PlayerDetectionTracking/
  docs/               EXPERIMENTS.md (start here), DETECTION_RESEARCH.md, MODELS.md, THIRD_PARTY_NOTICES.md
  football_profiler/  match_analysis.py, football_models.py, match_events.py (segment joining only)
  config/             botsort_match.yaml (tracker settings)
  scripts/
    fetch_football_models.py   download the detector's weights, including the YOLO26x detector
    training/          prepare_detector_training.py, train_football_detector.py
    evaluation/        evaluate_*.py, analyse_footpass.py
  tests/              test_match_analysis.py (cut detector, detector), conftest.py
  requirements.txt, requirements-tracking-eval.txt
```

Weights are not in the repo's files (GitHub takes no file over 100 MB). The pipeline's detector, `weights\detector_v3\yolo26x\weights\best.pt` (118 MB), is attached to the repository's release `detector-v4`; `scripts/fetch_football_models.py` downloads it and checks its SHA-256, or it can be downloaded from the release page and saved under that path. It is a YOLO26x trained from its COCO weights by `scripts/training/train_football_detector.py`, and it needs Ultralytics 8.4 (`requirements.txt`). The YOLOv8x it replaced on 22 November 2026 is release `detector-v3`.

**Start with `PlayerDetectionTracking/docs/EXPERIMENTS.md`**: every Group A experiment, what it measured and what was kept, with the pipeline's results from the first measurement (29 September 2026) to now.

## Where each Group A piece lives

| Piece (from the guide) | File | What to look at |
|---|---|---|
| YOLO26x football detector (1280px, conf 0.1, NMS IoU 0.5), trained on the SoccerNet tracking clips; it also finds the ball | `football_profiler/match_analysis.py` | `detection_pass()` — the `player_model.predict(...)` call and the ball candidates taken from it; `football_models.PLAYER_WEIGHTS` |
| Model loading, class ids (BALL/GK/PLAYER/REFEREE), weight paths | `football_profiler/football_models.py` | `player_detector()`, `_yolo()`, `PLAYER_WEIGHTS` |
| BoT-SORT tracker (Kalman + optical-flow GMC, re-ID off) | `match_analysis.py` + `config/botsort_match.yaml` | `_tracker()`, `_TrackWorker._process()`; `with_reid: false`, `gmc_method: sparseOptFlow`, `match_thresh: 0.85`, `track_high_thresh 0.25 / track_low_thresh 0.1` |
| Camera-cut detector (160x90 HSV histogram, Bhattacharyya > 0.35) | `match_analysis.py` | `CutDetector`, `CUT_THRESHOLD = 0.35`; tracker reset on cut in `_TrackWorker._process()` |
| 12.5 Hz sampling (every 2nd frame of 25fps) | `match_analysis.py` | `target_hz=12.5`, `step = round(fps / target_hz)` |
| Segment joining (gap <= 1.2s, dist <= 1.8m + 7.5m/s x gap) | `football_profiler/match_events.py` | `STITCH_MAX_GAP_S`, `STITCH_BASE_M`, `STITCH_SPEED`, `stitch()`. In the main repo this file also holds Group D's event rules; only the segment joining is kept here |

Two files hold small pieces of other groups' work because the detection pass needs them: `detection_pass()` calls Group B's pitch calibration and samples shirt colours for Group B's team assignment, and `football_models.py` also loads Group B's pitch-keypoint network. `match_analysis.py` imports the main repo's `storage`, `runtime`, `vision`, `fieldcal` and `kits`, so the code runs from the main repo with these files laid over it.

The second, ball-only detector the pipeline used to run was dropped in November 2026 (EXPERIMENTS.md E15).

## Scripts (evidence behind the numbers)

These train and test the pipeline as it is now. Scripts written only for experiments that were not adopted (the ball-only detector and its fine-tune, the ball gate, ball-path costs, tracker settings) were removed; their results are in EXPERIMENTS.md and the report files it lists.

| Script | Backs which claim |
|---|---|
| `scripts/evaluation/analyse_footpass.py` | Runs the pipeline on FOOTPASS games — the 89.7% detection / 2.03M-sample evaluation (93.4% with the retrained YOLOv8x, 94.1% with YOLO26x) |
| `scripts/evaluation/evaluate_identity_footpass.py` | Detection share, `segment_purity` (96.6%) and `detected_but_in_no_segment` (2.6%), and passes credited to the right track |
| `scripts/evaluation/evaluate_ball_detection.py` | The detector's ball class on the 49 SoccerNet tracking test clips: recall and precision per confidence threshold (81.6% / 90.4% at 0.1) |
| `scripts/evaluation/evaluate_tracking.py` | TrackEval HOTA/CLEAR/Identity harness |
| `scripts/evaluation/evaluate_tracking_sn.py` | Runs the detector, cut detector and tracker on the SoccerNet tracking test clips (hand-annotated by SoccerNet) and scores them with that harness: HOTA 62.8, MOTA 89.8, IDF1 71.3 |
| `scripts/evaluation/evaluate_tracking_footpass.py` | Tracking on the six whole FOOTPASS halves, scored per camera shot, before and after segment joining: HOTA 57.2, IDF1 66.6 for the pipeline's segments (52.9 / 58.5 for the Roboflow detector's tracklets); segment joining adds 1.0 to 1.3 HOTA and 2.0 to 2.7 IDF1 (EXPERIMENTS.md E16) |
| `scripts/evaluation/evaluate_detector_footpass.py` | The detector on FOOTPASS footage it was not trained on: players found against FOOTPASS's boxes (95.4%) and how often a ball is reported (66.5% of frames), per game |
| `scripts/evaluation/evaluate_cuts.py` | Cut detector against SoccerNet's camera-change labels: recall by kind of change, false cuts, repeated firing (`evidence/cut_detection.json`) |
| `scripts/training/prepare_detector_training.py`, `scripts/training/train_football_detector.py` | Build the training images from the SoccerNet tracking training clips and train the pipeline's detector: YOLO26x from its COCO weights, 12 epochs (`--base roboflow --name yolov8x_football` trains the YOLOv8x it replaced). The 89.7% / 97.1% and other working-set figures are from halves analysed with the Roboflow detectors as downloaded |
| `scripts/fetch_football_models.py` | Downloads Roboflow's football detector and the pipeline's own detector (release `detector-v4`), each SHA-256 checked |

Note: the script behind the original "115/133 cuts vs 19" measurement is not in the repo; that figure is only recorded as a comment above `CUT_THRESHOLD` in `match_analysis.py` and on the `d_tracker` slide. `scripts/evaluation/evaluate_cuts.py` now measures the cut detector on three labelled matches.

## Tests, requirements

- `PlayerDetectionTracking/tests/test_match_analysis.py` — the cut detector (`test_cut_detector_fires_on_shot_changes_only`) and the check that the retrained detector is the only detector the pipeline loads, and a check that the tracker keeps about a second of lost-track memory under Ultralytics 8.3 and 8.4.
- `PlayerDetectionTracking/requirements.txt` (what Group A's code needs), `requirements-tracking-eval.txt` (TrackEval)

## Docs

- `PlayerDetectionTracking/docs/EXPERIMENTS.md` — every Group A experiment and the results from start to now
- `PlayerDetectionTracking/docs/DETECTION_RESEARCH.md` — what September and October measured about detection and tracking, and the full November tables
- `PlayerDetectionTracking/docs/MODELS.md` — the detector, the non-learned parts and what was retired
- `PlayerDetectionTracking/docs/THIRD_PARTY_NOTICES.md` — licences of the SoccerNet code, the tracker settings' origin (football-player-tracking, MIT), Roboflow's weights and TrackEval

Two figures of 26.2% appear in the project: right identity on 29 September (EXPERIMENTS.md section 1) and passes credited to the right player with the rejected ball fine-tune (EXPERIMENTS.md E4; Appendix D.3 of the Model Documentation).

## In the main repo, not in this branch

- `Documentation/PitchProfile_Model_Documentation.docx`, `Documentation/PitchProfile Match Analysis.pdf`
- `PitchProfile_Model_Ownership_and_Mastery_Guide.pdf` — the brief
- Slides touching Group A (`PitchProfileDeck/slides/`): `d_detector` (Problem 1 · seeing), `d_tracker` (Problem 2 · following), `seeing`, `perf_see` (89.7% / 97.1%), `pretrained`, `models`, `models_detail`, `hard` (cuts every ~8s), `pipeline`, `appendix_retired` (fine-tuned ball detector). They still describe the two Roboflow detectors.
- The other groups' code and documents, the app's shared modules, and the scripts of experiments that were not adopted.
