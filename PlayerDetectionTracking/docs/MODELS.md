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
| Player, goalkeeper, referee and ball detection | YOLO26x trained by this project from its COCO weights (below). It finds the ball as well | YOLO26x, 1280 px input, four classes. Needs Ultralytics 8.4 or later | [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 (Ultralytics) |

| Model | What it does | Method | Status |
| --- | --- | --- | --- |
| Football detector (YOLO26x) | The detection pass's only detector: players, goalkeepers, referees and the ball (`weights\detector_v3\yolo26x\weights\best.pt`, `football_models.PLAYER_WEIGHTS`; release `detector-v4`) | YOLO26x from its COCO weights, 12 epochs at 1280 px on the hand-labelled SoccerNet tracking training clips (52 clips, 9,776 images; ball, goalkeeper, player, referee; `scripts/training/prepare_detector_training.py`, `scripts/training/train_football_detector.py`) | The pipeline's detector since 22 November 2026. On the 49 SoccerNet tracking test clips HOTA 62.8 against 48.4 for the downloaded Roboflow detectors, and the ball right in 81.6% of frames against 51.1% for both downloaded detectors together; on the six FOOTPASS validation halves passes credited to the right track 64.4% against 59.9%, to the right player 37.9% against 35.4%. EXPERIMENTS.md E13, E17 |
| Football detector (YOLOv8x), the one before | The pipeline's detector from 17 to 22 November: Roboflow's YOLOv8x football weights trained for 12 more epochs on the same images (`weights\detector_v3\yolov8x_football\weights\best.pt`, `football_models.PREVIOUS_PLAYER_WEIGHTS`; release `detector-v3`) | `train_football_detector.py --base roboflow --name yolov8x_football` | Replaced. A near tie with the YOLO26x: HOTA 62.4, ball right 78.1%, passes to the right player 40.3% (it names players and goalkeepers a little better), passes to the right track 63.8%. It loads under Ultralytics 8.3 and 8.4 |

The ball-only detector added under a point beside either detector and was dropped (E15). The
halves analysed before 22 November hold the YOLOv8x's output.

## Not learned

- **Tracking** (BoT-SORT, `config/botsort_match.yaml`) is not a learned model in this
  configuration: appearance re-identification is off, and motion association uses sparse
  optical-flow camera-motion compensation only. On the 49 hand-annotated SoccerNet tracking test
  clips the detector and tracker together scored HOTA 48.4, MOTA 68.1 and IDF1 56.0 with the
  downloaded Roboflow detector, and score HOTA 62.8, MOTA 89.8 and IDF1 71.3 with the YOLO26x
  (62.4, 89.0 and 71.1 with the YOLOv8x before it), before segment joining
  (`scripts/evaluation/evaluate_tracking_sn.py`). The call that builds the tracker
  (`match_analysis._tracker`) runs under Ultralytics 8.3 and 8.4, which take the lost-track
  memory differently; both keep about one second.
- **Camera cuts**: distance between HSV histograms of consecutive samples above 0.35
  (`match_analysis.CutDetector`); the tracker restarts at a cut.
- **Segment joining**: tracklets joined across gaps up to 1.2 s when the positions agree
  (`match_events.stitch`). On the six FOOTPASS validation halves, scored per camera shot, it
  raises HOTA from 55.8 to 56.8 and IDF1 from 64.3 to 66.3 with the YOLOv8x's tracks
  (`scripts/evaluation/evaluate_tracking_footpass.py`, EXPERIMENTS.md E16).

Every experiment on detection and tracking is listed in [EXPERIMENTS.md](EXPERIMENTS.md).

## Retired

| Retired | Replaced by | Why |
| --- | --- | --- |
| Roboflow's ball-only detector (YOLOv8x), run beside the football detector, and a fine-tune of it | The football detector's own ball class, once that detector was trained further on SoccerNet's tracking clips | On the 49 SoccerNet tracking test clips the retrained detector alone finds the ball in 78.1% (YOLOv8x) or 81.6% (YOLO26x) of frames against 51.1% for the two downloaded detectors together. Beside it the ball-only detector moved passes credited to the right track by 0.9 points at best on the FOOTPASS validation halves, for as much GPU time again. Its fine-tune had already lost end to end in October (26.2% against 34.2% of passes credited to the right player). EXPERIMENTS.md E4, E6, E15. |
| Short-clip analysis: upload dialog, short-interval analysis, manual calibration and the YOLO11n (COCO) detector | Full-match and full-half analysis with the football detector | The models are built and tested on whole halves and matches. The short-clip path used a different detector and none of the identity, event or action models. Its weights file (`models/yolo11n.pt`) and `scripts/train_detector.py` were deleted from the repository. |

## Where to look in the code

- `football_profiler/football_models.py`: model loading and weight paths.
- `football_profiler/match_analysis.py`: sampling, detection, tracking and cut detection.
- `football_profiler/match_events.py`: segment joining.
