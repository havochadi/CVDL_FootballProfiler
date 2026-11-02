# Group A — Detection & Tracking (Hadi)

Extract of the AIFootballProfiler repo. Paths are the same as in the repo, so files can be dropped back in place.
Weights (`football-player-detection.pt`, `football-ball-detection.pt`) are not in the repo; `scripts/fetch_football_models.py` downloads them.

## Where each Group A piece lives

| Piece (from the guide) | File | What to look at |
|---|---|---|
| YOLOv8x football detector (1280px, conf 0.1, NMS IoU 0.5) | `PitchProfile/football_profiler/match_analysis.py` | `detection_pass()` — the `player_model.predict(...)` call |
| Second, ball-only YOLOv8x (runs only when main detector finds no ball) | `match_analysis.py` | `need_ball` / `ball_model.predict(...)` in `detection_pass()`; `redetect_ball()` for re-running it alone |
| Model loading, class ids (BALL/GK/PLAYER/REFEREE), weight paths | `football_profiler/football_models.py` | `player_detector()`, `ball_detector()`, `_yolo()` |
| BoT-SORT tracker (Kalman + optical-flow GMC, re-ID off) | `match_analysis.py` + `config/botsort_match.yaml` | `_tracker()`, `_TrackWorker._process()`; `with_reid: false`, `gmc_method: sparseOptFlow`, `match_thresh: 0.85`, `track_high_thresh 0.25 / track_low_thresh 0.1` |
| Camera-cut detector (160x90 HSV histogram, Bhattacharyya > 0.35) | `match_analysis.py` | `CutDetector`, `CUT_THRESHOLD = 0.35`; tracker reset on cut in `_TrackWorker._process()` |
| 12.5 Hz sampling (every 2nd frame of 25fps) | `match_analysis.py` | `target_hz=12.5`, `step = round(fps / target_hz)` |
| Segment joining (gap <= 1.2s, dist <= 1.8m + 7.5m/s x gap) | `football_profiler/match_events.py` | `STITCH_MAX_GAP_S`, `STITCH_BASE_M`, `STITCH_SPEED`, `stitch()` (lines ~19-22, ~65-105). Rest of this file is Group D (events). |
| Where detection_pass is called from | `football_profiler/match_pipeline.py` | `analyse()`, `analyse_soccernet()`; whole-file is mixed groups |

Supporting modules imported by `match_analysis.py` (needed to run it): `storage.py`, `kits.py`, `fieldcal.py` (Group B's calibration, called inside `detection_pass`), `vision.py`, `runtime.py`.

## Scripts (evidence behind the numbers)

| Script | Backs which claim |
|---|---|
| `scripts/analyse_footpass.py` | Runs `detection_pass` on FOOTPASS games — the 89.7% detection / 2.03M-sample evaluation |
| `scripts/evaluate_identity_footpass.py` | `segment_purity` (97.1%) and `detected_but_in_no_segment` (2.8%) — see ~lines 183-205 |
| `scripts/evaluate_ball_detection.py` | Measures ball-detector recall/precision per confidence threshold. (The exact 47.2% / 72.1% and 58.8% figures are not in any repo text file — they appear in the Model Documentation .docx / slides; check there.) |
| `scripts/prepare_ball_training.py`, `scripts/train_ball_detector.py` | The fine-tuned ball detector that was tried and NOT adopted (Appendix D.3) |
| `scripts/measure_shot_credit.py` | Full-pipeline pass-credit comparison (26.2% vs 34.2%) that led to not adopting it |
| `scripts/evaluate_tracking.py`, `scripts/prepare_detector_data.py` | TrackEval HOTA/CLEAR/Identity harness; MOT -> YOLO data conversion |
| `scripts/diagnose_coverage.py` | Tracklet fragmentation / coverage diagnostics |
| `scripts/fetch_football_models.py` | Downloads the pretrained weights (SHA-256 checked) |

Note: I did not find where the "115/133 cuts vs 19" measurement script lives — it is only recorded as a comment above `CUT_THRESHOLD` in `match_analysis.py` and on the `d_tracker` slide. Unit test for the detector is `test_cut_detector_fires_on_shot_changes_only` in `tests/test_match_analysis.py`.

## Tests, requirements

- `PitchProfile/tests/test_match_analysis.py` (+ `conftest.py`) — contains the CutDetector test; the rest of the file tests other groups.
- `PitchProfile/requirements.txt`, `requirements-tracking-eval.txt`

## Docs

- `PitchProfile/MODELS.md` — model table (YOLOv8x, BoT-SORT, licences)
- `PitchProfile/THIRD_PARTY_NOTICES.md` — football-player-tracking (MIT) tracker config origin, AGPL notes
- `PitchProfile/DETECTION_RESEARCH.md`, `PitchProfile/FULL_MATCH_ANALYSIS.md`, `PitchProfile/LOCAL_VERIFICATION.md` (contains the 26.2% pass-credit figure)
- `Documentation/PitchProfile_Model_Documentation.docx`, `Documentation/PitchProfile Match Analysis.pdf`
- `PitchProfile_Model_Ownership_and_Mastery_Guide.pdf` — the brief

## Slides touching Group A (`PitchProfileDeck/slides/`)

`d_detector` (Problem 1 · seeing), `d_tracker` (Problem 2 · following), `seeing`, `perf_see` (89.7% / 97.1%), `pretrained`, `models`, `models_detail`, `hard` (cuts every ~8s), `pipeline`, `appendix_retired` (fine-tuned ball detector).

## Deliberately left out

`yolo11n.pt` (legacy COCO detector from the removed short-clip path), identity / events / stats code (Groups C, D, E), the app UI and API.
