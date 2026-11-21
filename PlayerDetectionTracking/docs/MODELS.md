# Models used by Group A (detection and tracking)

Every model runs locally, on the machine's NVIDIA GPU. No cloud AI service or language model is
used. Weights live on the data drive (`D:\CVDL Football Data\PitchProfile\weights`), not inside
the project, and are fetched by `scripts\fetch_football_models.py` (SHA-256 checked). Licences
differ per model; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before any non-research use.
The other groups' models (pitch keypoints, shirt-number reading, the identity model, the action
spotter) are described in the main repository's copy of this file.

## The detector

| Stage | Model | Architecture | Source | Licence |
| --- | --- | --- | --- | --- |
| Player, goalkeeper, referee and ball detection | Roboflow's football detector, trained further by this project (below). It finds the ball as well | YOLOv8x, 1280 px input, four classes | [roboflow/sports](https://github.com/roboflow/sports) | AGPL-3.0 (Ultralytics) |

| Model | What it does | Method | Status |
| --- | --- | --- | --- |
| Football detector (retrained) | The detection pass's only detector: players, goalkeepers, referees and the ball (`weights\detector_v3\yolov8x_football\weights\best.pt`, `football_models.PLAYER_WEIGHTS`) | The Roboflow YOLOv8x trained for 12 more epochs at 1280 px on the hand-labelled SoccerNet tracking training clips (52 clips, 9,776 images, ball, goalkeeper, player, referee; `scripts/training/prepare_detector_training.py`, `scripts/training/train_football_detector.py`) | In the code of the Group A branch since 17 November 2026; the halves analysed before have not been run again. On the 49 SoccerNet tracking test clips HOTA 62.4 against 48.4 and the ball right in 78.1% of frames against 51.1% for both downloaded detectors together; on the six FOOTPASS validation halves passes credited to the right player 40.3% against 35.4%. The ball-only detector added under a point beside it and was dropped. A YOLO26x trained the same way scored HOTA 62.8 and 37.7% and was not taken (it needs Ultralytics 8.4). DETECTION_RESEARCH.md section 7 |

## Not learned

- **Tracking** (BoT-SORT, `config/botsort_match.yaml`) is not a learned model in this
  configuration: appearance re-identification is off, and motion association uses sparse
  optical-flow camera-motion compensation only. On the 49 hand-annotated SoccerNet tracking test
  clips the detector and tracker together scored HOTA 48.4, MOTA 68.1 and IDF1 56.0 with the
  downloaded Roboflow detector, and score HOTA 62.4, MOTA 89.0 and IDF1 71.1 with the retrained
  one, before segment joining (`scripts/evaluation/evaluate_tracking_sn.py`).
- **Camera cuts**: distance between HSV histograms of consecutive samples above 0.35
  (`match_analysis.CutDetector`); the tracker restarts at a cut.
- **Segment joining**: tracklets joined across gaps up to 1.2 s when the positions agree
  (`match_events.stitch`). On the six FOOTPASS validation halves, scored per camera shot, it
  raises HOTA from 55.8 to 56.8 and IDF1 from 64.3 to 66.3
  (`scripts/evaluation/evaluate_tracking_footpass.py`, EXPERIMENTS.md E16).

Every experiment on detection and tracking is listed in [EXPERIMENTS.md](EXPERIMENTS.md).

## Retired

| Retired | Replaced by | Why |
| --- | --- | --- |
| Roboflow's ball-only detector (YOLOv8x), run beside the football detector, and a fine-tune of it | The football detector's own ball class, once that detector was trained further on SoccerNet's tracking clips | On the 49 SoccerNet tracking test clips the retrained detector alone finds the ball in 78.1% of frames against 51.1% for the two downloaded detectors together. Beside it the ball-only detector moved passes credited to the right track by 0.9 points at best on the FOOTPASS validation halves, for as much GPU time again. Its fine-tune had already lost end to end in October (26.2% against 34.2% of passes credited to the right player). EXPERIMENTS.md E4, E6, E15. |
| Short-clip analysis: upload dialog, short-interval analysis, manual calibration and the YOLO11n (COCO) detector | Full-match and full-half analysis with the YOLOv8x pipeline | The models are built and tested on whole halves and matches. The short-clip path used a different detector and none of the identity, event or action models. Its weights file (`models/yolo11n.pt`) and `scripts/train_detector.py` were deleted from the repository. |

## Where to look in the code

- `football_profiler/football_models.py`: model loading and weight paths.
- `football_profiler/match_analysis.py`: sampling, detection, tracking and cut detection.
- `football_profiler/match_events.py`: segment joining.
