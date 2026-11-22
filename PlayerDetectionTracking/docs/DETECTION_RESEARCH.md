# Detection and tracking: research and measurements

> **Note, 18 November 2026.** This report first covered the whole pipeline. The Group A branch
> keeps its detection and tracking parts: a summary of what September and October measured
> (section 1) and the November measurements in full (section 7, numbered as in the original).
> The parts on action spotting, identity and statistics belong to other groups and are in the
> main repository's copy. Scripts and functions named here for experiments that were not adopted
> (the ball-only detector and its fine-tune, the ball gate, the ball-path costs, the tracker
> settings, `redetect_ball`, `retrack`) have been removed from the branch; their results are in
> [EXPERIMENTS.md](EXPERIMENTS.md) and in the report files it lists.
>
> **Note, 22 November 2026.** The pipeline's detector is now the YOLO26x of section 7, no longer
> the retrained YOLOv8x that section 7's "What the code does now" describes (EXPERIMENTS.md E17).
> The figures in this report are the ones measured at the time and are kept as they were.

## 1. September and October: what was measured about detection and tracking

All numbers were measured on this project's footage or on annotated ground truth.

- **Baseline on the 22 working-set halves** (`evidence/coverage_diagnostics.json`, label
  `baseline`): about 14 outfield players were detected per frame, so detection was not the
  bottleneck. The broadcast cuts every 3.5 s (median). Within a view tracking was reasonable: 66%
  of detections were in joined segments of 5 s or more. Across cuts only a readable shirt number
  links a player, which is the identity stage's job (Group C).
- **What the research says about the ball.** Dedicated sports-ball detectors (WASB,
  TrackNet-style heatmaps) and tiled high-resolution inference (SAHI) raise ball recall.
- **First FOOTPASS measurement** (29 September; three held-out validation games, six halves, 2.0
  million true player-frames, boxes matched at IoU 0.5 or more;
  `scripts/evaluation/analyse_footpass.py`, `scripts/evaluation/evaluate_identity_footpass.py`):
  89.7% of visible player time was detected. 10% of visible player time was never detected, and
  boxes over 150 pixels tall (close-ups) were detected only 64% of the time.
- **The ball** (1 October). On the first 10 SoccerNet tracking clips at 720p the pipeline found
  the ball in 44% of the frames where it is visible, with 62% of its balls right. Those clips hold
  only 3 frames with a ball under 10 pixels; section 7 has all 49 clips. A ball detector
  fine-tuned on the SoccerNet tracking clips was trained and measured (EXPERIMENTS.md E4).
- **Why the ball matters downstream.** Even with perfect identities, 59% of labelled passes land
  on the right player's track. A quarter of the passes and carries the action spotter finds cannot
  be given to a player, and the most common reason (38%) is that no ball was found at that moment.
  Wider search windows and looser boxes gained 1 to 3 points each at a similar loss of precision,
  so better ball detection is the lever.

## 7. Detection and tracking, measured again (15 to 17 November)

[EXPERIMENTS.md](EXPERIMENTS.md) puts every experiment of this section and the earlier ones in
one list, with the pipeline's figures from the first measurement to now.

Questions about the detection pass, each answered on labelled footage. Reports are in
`evidence/`: `ball_detection_*.json`, `identity_footpass_ballgate_*.json`, `tracking_sn_*.json`
and `cut_detection.json`.

**The ball model on every frame (15 November; the ball model left the pipeline on 17 November,
below).** The detection pass used to run the dedicated ball
model only on frames where the player model reported no ball at all, so one weak false ball from
the player model kept the better detector out. On the six FOOTPASS validation halves that
happened on 59% of frames, and on 38% of those the player model's ball scored under 0.5.

On all 49 SoccerNet tracking test clips at 720p (7,350 frames, the ball visible in 6,766), taking
the most confident ball per frame (`scripts/evaluation/evaluate_ball_detection.py --detector current --gate`):

| | Right at confidence 0.1 | Precision at 0.1 | Right at 0.5 | Precision at 0.5 |
| --- | --- | --- | --- | --- |
| Player model alone | 38.6% | 63.1% | 23.4% | 83.5% |
| Ball model alone | 47.2% | 72.1% | 40.7% | 86.9% |
| Both, ball model only where the player model reports no ball (until now) | 48.5% | 60.5% | 30.4% | 81.4% |
| Both, ball model skipped where the player model's ball reaches 0.5 | 50.7% | 63.2% | 42.8% | 81.2% |
| **Both, ball model on every frame** | **51.1%** | **63.8%** | **43.2%** | **82.0%** |

With every frame, a right ball is among the stored candidates in 54.3% of frames (51.0% before),
and balls under 10 pixels (290 frames) are found 40.3% of the time. The gain is largest among
confident balls, which the ball-path search trusts most.

End to end on the six FOOTPASS validation halves (3,059 labelled passes, 2,470 carries;
`scripts/measure_ball_gate.py`, which adds the ball model's candidates on the skipped frames
without repeating player detection and tracking):

| Ball model skipped where the player model's ball reaches | Passes: right player | Passes: right track | Carries: right player | Carries: right track |
| --- | --- | --- | --- | --- |
| 0.1 (any ball; until now) | 34.3% | 58.5% | 35.1% | 59.4% |
| 0.3 | 34.7% | 59.0% | 35.3% | 59.6% |
| 0.5 | 35.0% | 59.5% | 35.5% | 60.0% |
| **never (every frame)** | **35.4%** | **59.9%** | **36.0%** | **60.6%** |

The gain is about one point and uneven: passes credited to the right player rose 3.7 points on
one game, stayed level on another and fell 1 point on the third, where the ball model finds
little. It costs about 10 more minutes of GPU per half. It was the pipeline's rule from 15 to
17 November (`match_analysis.BALL_GATE_CONF`, since removed with the ball model). The six
FOOTPASS halves were put back as they were, with the every-frame candidates beside them
(`raw_ball_every_frame.csv.gz`).

**Tiled ball detection does not help these weights.** Same 10 clips (1,396 frames with a visible
ball), ball model alone, at confidence 0.1:

| How the frame is given to the ball model | Right | Precision |
| --- | --- | --- |
| Whole frame at 1280 (the pipeline) | 48.4% | 66.3% |
| 640-pixel tiles at 640, as roboflow/sports runs it | 48.7% | 63.4% |
| 640-pixel tiles enlarged to 1280, plus the whole frame (30 September) | 41.9% | 43.0% |
| Whole frame enlarged to 1920 (30 September) | 36.5% | 44.6% |
| 2 x 2 tiles stretched to 640 x 640, as Roboflow describes its training images | 3.1% | 4.4% |

Enlarging the ball adds false balls faster than true ones. Over all 49 clips the ball model's
recall hardly depends on ball size (37.9% under 10 pixels, 41–49% above), so size is not what
limits it.

**Why the fine-tuned ball detector lost end to end** (Appendix D.3 of the model documentation).
On the six FOOTPASS halves it reported a candidate on 46% of frames against 67% for the default
detectors, and on one game on 18–19% against about 60%: it did not carry over from the SoccerNet
tracking clips it was trained on. A quarter of its best candidates scored under 0.135, where the
ball-path search (`match_post.select_ball`: cost -0.5 ln confidence against 1.0 for a frame
without a ball) prefers leaving the frame empty. Its training log was still improving at the last
of its 8 epochs, 3 of which were warm-up.

**The ball-path search's costs are not what limits the ball** (`scripts/tune_ball_path.py`,
`evidence/ball_path_search.json`, `identity_footpass_ballpath_*.json`). On every sampled frame of
the 49 SoccerNet tracking test clips (18,375 frames, the ball visible in 16,910), with both
detectors on every frame: the most confident candidate per frame is right in 50.6% of
visible-ball frames (63.3% of reported balls right); the search's picks 49.1% (77.9%); the path
with its short gaps interpolated 57.0% (63.2%). Over 135 combinations of the confidence weight,
restart cost, step limit and bridged gap, none lifts the path above 57.9% without lowering its
precision; stricter costs only trade one for the other (52.1% at 81.9%).

End to end on the six FOOTPASS halves, with the ball model on every frame:

| Ball path | Passes: right player | Passes: right track | Carries: right player | Carries: right track |
| --- | --- | --- | --- | --- |
| Current costs (gaps up to 8 samples bridged, 0.8 s interpolated) | 35.4% | 59.9% | 36.0% | 60.6% |
| Gaps up to 16 samples bridged, 0.8 s interpolated | 35.6% | 60.2% | 36.4% | 61.1% |
| Gaps up to 16 samples bridged, 1.3 s interpolated | 36.0% | 60.8% | 37.0% | 61.7% |
| Gaps up to 32 samples bridged, 2.6 s interpolated | 36.2% | 61.1% | 37.1% | 61.8% |
| Current costs, fine-tuned detector added as a third source | 35.4% | 59.9% | 36.4% | 60.9% |

Bridging and interpolating longer gaps is the only change that helps, by under a point for passes
and about a point for carries, on all three games. It has a price: on the hand-labelled clips the
path's precision falls from 63.2% to 58.9% (16 samples, 1.3 s) for 1.1 points more recall, since
most of the added positions are wrong or fall where the ball is hidden, and 2 of the 13 correctly
credited shots (of 67) are lost. It was not adopted. The confidence weight (0.35 to 0.7), restart
cost (2 to 8) and step limit (60 to 200 pixels) each moved passes credited to the right player by
0.3 points or less; a weight of 0.2 or bridging only 4 samples lost 1 to 2 points (measured with
the spotter's default thresholds, so only the differences count). The step limit is in pixels
whatever the resolution, but scaling it for the 1080p FOOTPASS footage changed nothing.

The fine-tuned detector as a third source raises the clips' path to 67.6% (68.6%), but those
clips are from the dataset it was trained on; on FOOTPASS it changes nothing for passes. What
limits the ball is the detectors on footage unlike their training footage, not the search.

**Tracking against hand-made labels.** FOOTPASS's boxes score detection and identity, but the
SoccerNet tracking test clips are the ones boxed and numbered by hand: 49 clips of 30 seconds,
1,146 people, 265,218 boxes on the sampled frames. `scripts/evaluation/evaluate_tracking_sn.py` runs the
detection pass's cut detector, detector and tracker on them at 720p and scores the tracklets with
TrackEval, before segment joining:

| | HOTA | Detection (DetA) | Association (AssA) | MOTA | IDF1 | Tracklets |
| --- | --- | --- | --- | --- | --- | --- |
| The pipeline (12.5 frames/s) | 48.4 | 58.6 | 40.0 | 68.1 | 56.0 | 5,780 |
| Lost tracks remembered for 2 s instead of 1 s | 48.3 | 58.6 | 40.0 | 68.1 | 56.0 | 5,610 |
| Every frame (25 frames/s) | 48.9 | 58.5 | 41.0 | 67.2 | 56.2 | 8,878 |

79.6% of true boxes have a tracked box (88.7% of tracked boxes are a true one). A person gets
about five tracklets per 30 seconds although no cut was detected in any clip, so tracklets break
inside a view, not only at cuts. They rarely mix people (association precision 75.9, recall
42.9), which agrees with the 97.1% segment purity on FOOTPASS. Neither a longer memory for lost
tracks nor every frame changes this, so sampling at 12.5 frames/s costs nothing here. The
detector's own boxes cover 82.0% of the true boxes at its confidence floor of 0.1 (80.2% at 0.25,
77.3% at 0.5): detection is limited by the detector, not by the tracker's thresholds.

**Tracker settings** (same clips; the detector's boxes are kept, so a setting needs no GPU).
Fifteen single settings and seven combinations were scored:

| | HOTA | Association (AssA) | Association precision | IDF1 | Identity switches | Tracklets |
| --- | --- | --- | --- | --- | --- | --- |
| The pipeline | 48.4 | 40.0 | 75.9 | 56.0 | 3,595 | 5,780 |
| Camera-motion compensation off | 41.7 | 31.1 | 76.3 | 46.5 | 6,023 | 6,896 |
| Match threshold 0.7 (0.85 now) | 45.0 | 35.4 | 79.4 | 50.8 | 6,175 | 9,475 |
| Match threshold 0.95 | 49.5 | 42.0 | 74.5 | 57.7 | 3,401 | 4,746 |
| New tracks only from boxes scoring 0.6 or more (0.25 now) | 49.2 | 41.2 | 76.0 | 57.6 | 2,927 | 4,402 |
| Overlapping boxes suppressed across classes | 49.4 | 41.2 | 76.1 | 57.5 | 2,975 | 5,003 |
| The last two together | 50.0 | 42.1 | 76.1 | 58.8 | 2,605 | 4,028 |
| All three together | 51.3 | 44.3 | 74.7 | 60.9 | 2,409 | 3,360 |

The camera-motion compensation is worth 6.7 points of HOTA. The other single settings (match
thresholds of 0.8 and 0.9, the confidence a box needs to continue a track, a lower detector floor, no score fusion, a shorter
memory) stayed between 47.9 and 49.1, and a match threshold of 0.98 or a longer memory added
nothing to the best combination. Suppression across classes inside the detector gives the same
scores as applying it to the kept boxes.

End to end on the six FOOTPASS validation halves (`scripts/measure_tracker.py`;
`match_analysis.retrack` detects and tracks the people again and reuses the stored frames,
camera shots, calibration and ball candidates; with the pipeline's settings it reproduced a
half's 396,554 boxes and 11,013 tracklets exactly). The ball model is on every frame throughout:

| | The pipeline | Suppressed across classes | and new tracks at 0.6 | and match threshold 0.95 |
| --- | --- | --- | --- | --- |
| Segments per player-minute | 9.44 | 7.61 | 7.49 | 7.28 |
| Visible time in segments of 10 s or longer | 66.7% | 71.0% | 71.5% | 72.3% |
| Segment purity | 97.1% | 96.9% | 96.8% | 96.3% |
| Visible player time with the right identity | 52.3% | 50.0% | 51.1% | 53.3% |
| Identity right when one is given | 95.0% | 93.9% | 95.1% | 92.9% |
| Passes credited to the right player | 35.4% | 33.8% | 34.9% | 36.3% |
| Passes credited to the right track | 59.9% | 59.8% | 59.6% | 59.4% |

Segments become about a fifth fewer with all three, but identities do not follow. The loosest
setting names more player time and gets more of it wrong (wrong names 2.8% to 4.1% of visible
time); the other two name less. Single halves move by up to 11 points either way (one half's
right-identity share is 64.4% with the pipeline, 53.2% with suppression across classes and 68.8%
with all three), more than any difference between the columns, and the naming thresholds were
set on these halves with the pipeline's tracker. Crediting to the right track, which does not
depend on naming, is unchanged. None of the settings was adopted: `config/botsort_match.yaml` is
as it was and `match_analysis.AGNOSTIC_NMS` is off. A tracker change would have to be judged
together with the identity thresholds. (In the two middle columns 33 of about 28,000 detector
batches per run hit the detector's time limit while the GPU was shared, so about 0.1% of frames
lost boxes.)

**A football detector retrained on hand-labelled clips, as YOLOv8x and as YOLO26x (16 November).**
The tracking table above says the detector is what limits detection. A four-class detector
(ball, goalkeeper, player, referee) was therefore trained on the SoccerNet tracking training
clips: 52 clips, every fourth frame, half of them at 720p and half at 1080p (9,776 images), with
5 more clips (940 images) held out, for 12 epochs at 1280 pixels
(`scripts/training/prepare_detector_training.py`, `scripts/training/train_football_detector.py`). It was trained
twice: as YOLOv8x starting from the football weights in use (3.1 hours; mAP50 0.865 on the
held-out clips) and as YOLO26x starting from its COCO weights (3.4 hours; 0.874). The weights are
in `weights\detector_v3\`. Reports: `tracking_sn_det_*.json`, `ball_detection_yolo*.json`,
`detector_footpass_*.json` and `identity_footpass_detector_*.json`.

YOLO26 needs Ultralytics 8.4 and the pipeline is pinned to 8.3.199, so YOLO26x ran in a second
environment. The detectors and tracker in use score the same under 8.4 (HOTA 48.4, ball 51.1% at
63.8%), so the newer release changes nothing by itself. Its tracker takes the lost-track memory
in frames and no frame rate; `match_analysis._tracker` accepts either.

On the 49 SoccerNet tracking test clips (other matches than the training clips, the same kind of
broadcast), ball figures at confidence 0.1 with precision in brackets:

| | Detectors in use | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| True boxes the detector covers | 82.0% (76.3%) | 96.2% (89.0%) | 96.6% (90.8%) |
| HOTA | 48.4 | 62.4 | 62.8 |
| Detection (DetA) | 58.6 | 73.8 | 74.0 |
| Association (AssA) | 40.0 | 53.0 | 53.4 |
| MOTA | 68.1 | 89.0 | 89.8 |
| IDF1 | 56.0 | 71.1 | 71.5 |
| Tracklets | 5,780 | 2,585 | 2,522 |
| Ball right, the detector's own ball class alone | 38.6% (63.1%) | 78.1% (85.6%) | 81.6% (90.4%) |
| Ball right, with the ball model on every frame | 51.1% (63.8%) | 77.0% (79.8%) | 79.4% (82.6%) |
| Balls under 10 pixels found, with the ball model | 40.3% | 49.0% | 54.5% |

Tracklets are more than halved with the tracker unchanged: most of the breaks inside a view came
from boxes the detector missed. The ball model now adds false balls at 0.1 (it lowers the new
detectors' precision), though it still raises the share right at confidence 0.5 (YOLO26x 50.8%
alone, 62.4% with it).

These clips are from the dataset the new detectors were trained on, so FOOTPASS footage is the
test of whether the gain carries over (`scripts/evaluation/evaluate_detector_footpass.py`, six validation
halves):

| | Detectors in use | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| Players found, of FOOTPASS's boxes | 91.2% | 94.9% | 95.4% |
| The same on game 18, the weakest | 85.5% | 92.5% | 94.0% |
| The same for boxes 150 pixels or taller | 68.2% | 91.7% | 92.4% |
| Frames with a ball candidate from the football detector | 58.9% | 63.8% | 66.5% |
| Frames with a ball candidate from either detector | 66.7% | 70.0% | 71.9% |

End to end on the same six halves (`scripts/measure_tracker.py`; people detected and tracked
again with the new detector, its ball candidates in place of the old detector's, the ball model
on every frame, everything after the tracker as it is):

| | Detectors in use | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| Player boxes detected | 89.7% | 93.4% | 94.1% |
| Segments per player-minute | 9.44 | 7.22 | 7.13 |
| Visible time in segments of 10 s or longer | 66.7% | 73.1% | 73.8% |
| Segment purity | 97.1% | 97.2% | 96.6% |
| Visible player time with the right identity | 52.3% | 59.0% | 57.6% |
| Identity right when one is given | 95.0% | 95.5% | 94.8% |
| Passes credited to the right player | 35.4% | 40.3% | 37.7% |
| Passes credited to the right track | 59.9% | 64.4% | 64.7% |
| Carries credited to the right player | 36.0% | 41.2% | 37.7% |
| Carries credited to the right track | 60.6% | 65.3% | 65.1% |
| Shots credited to the right player, of 67 | 13 | 18 | 22 |

Unlike the tracker settings above, the fewer segments come without mixing people or naming them
wrongly, and crediting to the right track, which does not depend on naming, rises by 4.5 to 5
points. Single halves still move a lot. With the retrained YOLOv8x the right-identity share rose
by 5 to 17 points on five halves and fell 11 points on one (the first half of game 24, 36.9% to
25.9%); with YOLO26x it rose by 3 to 17 points on five and fell 2.4 on that same half. Passes
credited to the right track rose on five halves and fell 0.4 points on one with YOLOv8x, and
rose on all six with YOLO26x.

The two new detectors differ by less than that. YOLO26x is slightly ahead on detection, the ball
and shots, the retrained YOLOv8x on naming (passes to the right player in five of six halves),
and the naming thresholds were set with the detector in use. Nearly all of the gain comes from
training on the hand-labelled clips, not from the architecture.

**The ball model beside a retrained detector.** The ball model lowers the new detectors'
precision at low confidence and helps at high confidence, so its candidates were also kept only
above a confidence (`scripts/measure_tracker.py finish --ball-sources`, `--ball-floor`; the
same six halves, retrained YOLOv8x):

| Ball candidates | Passes: right player | Passes: right track | Carries: right player | Carries: right track |
| --- | --- | --- | --- | --- |
| **The detector's own ball class alone** | **40.3%** | **63.8%** | **41.1%** | **65.1%** |
| and every candidate of the ball model | 40.3% | 64.4% | 41.2% | 65.3% |
| and the ball model's at 0.3 or more | 40.4% | 64.6% | 41.2% | 65.3% |
| and the ball model's at 0.5 or more | 40.4% | 64.7% | 41.3% | 65.5% |
| and the ball model's at 0.7 or more | 40.4% | 64.3% | 41.2% | 65.3% |

At its best (0.5) the ball model adds 0.9 points of passes credited to the right track and 0.1
to the right player, and the games disagree: +1.9 and +2.8 points on the halves of game 24,
+0.2 and +1.3 on game 47, -0.6 and -1.0 on game 18, where the ball model finds little. Shots,
headers and crosses move by one or two events either way. YOLO26x gives the same picture
(64.4% alone, 65.1% with the ball model's candidates at 0.5 or more). The ball model costs
about 16 minutes of GPU per half, as much again as the football detector (15.5 to 17.3
minutes). It was therefore dropped.

**What the code does now (17 November).** The retrained YOLOv8x
(`weights\detector_v3\yolov8x_football\weights\best.pt`, `football_models.PLAYER_WEIGHTS`) is
the pipeline's only detector: the detection pass stores its people and its own ball candidates
and runs no ball-only detector. Roboflow's football detector remains as what the detector is
trained from (`football_models.ROBOFLOW_PLAYER_WEIGHTS`). YOLO26x was not taken: it needs
Ultralytics 8.4 and its lead does not show in the credited passes. Halves analysed before this
hold the Roboflow detector's tracklets and both detectors' ball candidates until they are
analysed again; the figures elsewhere in this document are for those, and the 22 working-set
halves have not been run again.

**Camera cuts.** `scripts/evaluation/evaluate_cuts.py` compares the cuts stored for analysed halves with
SoccerNet's camera-change labels: six halves of three matches (Chelsea v Burnley and the archived
Barcelona v Malaga and Barcelona v Celtic), 272 minutes, 1,513 labelled changes.

| Kind of change | Labelled | Found within 1 s |
| --- | --- | --- |
| Abrupt | 729 | 710 (97.4%) |
| Logo wipe | 246 | 239 (97.2%) |
| Fade | 538 | 478 (88.8%) |

Of 1,474 separate detections, 18 (1.2%) have no labelled change within 2 seconds, and one of
those lies inside a calibrated pitch view. The detector fires on two or more consecutive samples
for a third of the changes (a wipe or fade lasts several frames), so it stored 2,161 cuts for
these 1,474 changes. Shot counts and shot lengths taken from the stored cuts therefore overstate
how often the picture changes by about half: 7.9 stored cuts a minute against 5.6 labelled changes.

## Sources

- WASB sports ball detection — https://arxiv.org/abs/2311.05237
- FOOTPASS (Ochin et al.) — https://arxiv.org/abs/2511.16183, https://github.com/JeremieOchin/FOOTPASS
- From Broadcast to Minimap (SoccerNet Game State Reconstruction) — https://arxiv.org/abs/2504.06357
