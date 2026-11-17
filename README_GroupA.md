# Group A — Detection & Tracking (Hadi)

Extract of the AIFootballProfiler repo. Paths are the same as in the repo, so files can be dropped back in place.
Weights are not in the repo's files (GitHub takes no file over 100 MB). The pipeline's detector, `weights\detector_v3\yolov8x_football\weights\best.pt` (137 MB), is attached to the repository's release `detector-v3`; `scripts/fetch_football_models.py` downloads it and checks its SHA-256, or it can be downloaded from the release page and saved under that path. It is Roboflow's `football-player-detection.pt` trained further by `scripts/train_football_detector.py`.

**Start with `PitchProfile/EXPERIMENTS.md`**: every Group A experiment, what it measured and what was kept, with the pipeline's results from the first measurement (29 September 2026) to now.

## Where each Group A piece lives

| Piece (from the guide) | File | What to look at |
|---|---|---|
| YOLOv8x football detector (1280px, conf 0.1, NMS IoU 0.5), retrained on the SoccerNet tracking clips; it also finds the ball | `PitchProfile/football_profiler/match_analysis.py` | `detection_pass()` — the `player_model.predict(...)` call and the ball candidates taken from it; `football_models.PLAYER_WEIGHTS` |
| Model loading, class ids (BALL/GK/PLAYER/REFEREE), weight paths | `football_profiler/football_models.py` | `player_detector()`, `_yolo()`, `PLAYER_WEIGHTS` |
| BoT-SORT tracker (Kalman + optical-flow GMC, re-ID off) | `match_analysis.py` + `config/botsort_match.yaml` | `_tracker()`, `_TrackWorker._process()`; `with_reid: false`, `gmc_method: sparseOptFlow`, `match_thresh: 0.85`, `track_high_thresh 0.25 / track_low_thresh 0.1` |
| Camera-cut detector (160x90 HSV histogram, Bhattacharyya > 0.35) | `match_analysis.py` | `CutDetector`, `CUT_THRESHOLD = 0.35`; tracker reset on cut in `_TrackWorker._process()` |
| 12.5 Hz sampling (every 2nd frame of 25fps) | `match_analysis.py` | `target_hz=12.5`, `step = round(fps / target_hz)` |
| Segment joining (gap <= 1.2s, dist <= 1.8m + 7.5m/s x gap) | `football_profiler/match_events.py` | `STITCH_MAX_GAP_S`, `STITCH_BASE_M`, `STITCH_SPEED`, `stitch()` (lines ~19-22, ~65-105). Rest of this file is Group D (events). |
| Where detection_pass is called from | `football_profiler/match_pipeline.py` | `analyse()`, `analyse_soccernet()`; whole-file is mixed groups |

Supporting modules imported by `match_analysis.py` (needed to run it): `storage.py`, `kits.py`, `fieldcal.py` (Group B's calibration, called inside `detection_pass`), `vision.py`, `runtime.py`.

The second, ball-only detector the pipeline used to run was dropped in November 2026 (EXPERIMENTS.md E15).

## Scripts (evidence behind the numbers)

These train and test the pipeline as it is now. Scripts written only for experiments that were not adopted (the ball-only detector and its fine-tune, the ball gate, ball-path costs, tracker settings, YOLO26) were removed; their results are in EXPERIMENTS.md and the report files it lists.

| Script | Backs which claim |
|---|---|
| `scripts/analyse_footpass.py` | Runs `detection_pass` on FOOTPASS games — the 89.7% detection / 2.03M-sample evaluation (93.4% with the retrained detector) |
| `scripts/evaluate_identity_footpass.py` | `segment_purity` (97.1%) and `detected_but_in_no_segment` (2.8%) — see ~lines 183-205 |
| `scripts/evaluate_ball_detection.py` | The detector's ball class on the 49 SoccerNet tracking test clips: recall and precision per confidence threshold (78.1% / 85.6% at 0.1) |
| `scripts/evaluate_tracking.py` | TrackEval HOTA/CLEAR/Identity harness |
| `scripts/evaluate_tracking_sn.py` | Runs the detector, cut detector and tracker on the SoccerNet tracking test clips (hand-annotated by SoccerNet) and scores them with that harness: HOTA 62.4, MOTA 89.0, IDF1 71.1 |
| `scripts/prepare_detector_training.py`, `scripts/train_football_detector.py` | Build the training images from the SoccerNet tracking training clips and train the pipeline's detector: Roboflow's YOLOv8x football detector, 12 more epochs. The 89.7% / 97.1% and other working-set figures in this file are from halves analysed with the Roboflow detectors as downloaded |
| `scripts/evaluate_detector_footpass.py` | The detector on FOOTPASS footage it was not trained on: players found against FOOTPASS's boxes (94.9%) and how often a ball is reported (63.8% of frames), per game |
| `scripts/evaluate_cuts.py` | Cut detector against SoccerNet's camera-change labels: recall by kind of change, false cuts, repeated firing (`evidence/cut_detection.json`) |
| `scripts/diagnose_coverage.py` | Tracklet fragmentation / coverage diagnostics |
| `scripts/fetch_football_models.py` | Downloads the pretrained weights and the project's own retrained detector (release `detector-v3`), each SHA-256 checked |

Note: the script behind the original "115/133 cuts vs 19" measurement is not in the repo; that figure is only recorded as a comment above `CUT_THRESHOLD` in `match_analysis.py` and on the `d_tracker` slide. `scripts/evaluate_cuts.py` now measures the cut detector on three labelled matches. Unit test for the detector is `test_cut_detector_fires_on_shot_changes_only` in `tests/test_match_analysis.py`.

## Tests, requirements

- `PitchProfile/tests/test_match_analysis.py` (+ `conftest.py`) — contains the CutDetector test; the rest of the file tests other groups.
- `PitchProfile/requirements.txt`, `requirements-tracking-eval.txt`

## Docs

- `PitchProfile/EXPERIMENTS.md` — every Group A experiment and the results from start to now
- `PitchProfile/MODELS.md` — model table (YOLOv8x, BoT-SORT, licences)
- `PitchProfile/THIRD_PARTY_NOTICES.md` — football-player-tracking (MIT) tracker config origin, AGPL notes
- `PitchProfile/DETECTION_RESEARCH.md`, `PitchProfile/FULL_MATCH_ANALYSIS.md`, `PitchProfile/LOCAL_VERIFICATION.md` (its 26.2% is the 29 September identity figure, not the pass-credit one; the pass-credit 26.2% vs 34.2% of the rejected ball fine-tune is in Appendix D.3 of the Model Documentation and EXPERIMENTS.md E4)
- `Documentation/PitchProfile_Model_Documentation.docx`, `Documentation/PitchProfile Match Analysis.pdf`
- `PitchProfile_Model_Ownership_and_Mastery_Guide.pdf` — the brief

## Slides touching Group A (`PitchProfileDeck/slides/`)

`d_detector` (Problem 1 · seeing), `d_tracker` (Problem 2 · following), `seeing`, `perf_see` (89.7% / 97.1%), `pretrained`, `models`, `models_detail`, `hard` (cuts every ~8s), `pipeline`, `appendix_retired` (fine-tuned ball detector).

## Deliberately left out

`yolo11n.pt` (legacy COCO detector from the removed short-clip path), identity / events / stats code (Groups C, D, E), the app UI and API, and the scripts of experiments that were not adopted.
