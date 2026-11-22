# Group A experiments: detection and tracking, from the first measured pipeline to now

Last updated 22 November 2026.

This is the record of everything that was tried on Group A's part of PitchProfile (finding the
players, referees and ball in each frame, following them, and detecting camera cuts), what each
experiment measured, and what was kept. It starts at the first full measurement of the pipeline
(29 September 2026) and ends at the pipeline as the code has it today.

Every figure comes from a report file in `evidence\` on the data drive; section 8 lists which
script and which file. Section 3 lists the data this project built and whose labels it used. What September and October measured about detection and tracking is summarised in
[DETECTION_RESEARCH.md](DETECTION_RESEARCH.md) section 1, and the full tables of the
November work are in its section 7.

## 1. Start against now

**What changed in one sentence:** the two downloaded Roboflow detectors (a football detector and
a ball-only detector) were replaced by one football detector trained on hand-labelled clips
(SoccerNet's labels, section 3): first a YOLOv8x started from Roboflow's weights, since 22
November a YOLO26x. It finds more players, breaks fewer tracks and finds the ball better by
itself. The tracker settings, the cut detector and the sampling rate were measured and left as
they were; the call that builds the tracker changed only to run under Ultralytics 8.4 (E17).

### On FOOTPASS (three held-out games, six halves, true boxes and shirt numbers)

This is the end-to-end test: the whole pipeline runs on footage none of the detectors were trained
on, and its output is compared with the true player in every frame and the true player of every
labelled action.

| | 29 Sept (first measurement) | 1 Oct to 14 Nov | 15 Nov (ball model on every frame) | 17 Nov (retrained YOLOv8x, no ball model) | Now (YOLO26x, 22 Nov) |
| --- | --- | --- | --- | --- | --- |
| Visible player time detected | 89.7% | 89.7% | 89.7% | 93.4% | **94.1%** |
| Visible player time with the right identity | 26.2% | 52.3% | 52.3% | 59.0% | **57.6%** |
| Identity right when one is given | 49.2% | 95.0% | 95.0% | 95.5% | **94.8%** |
| Goalkeepers identified | 45.4% | 87.8% | 87.8% | 90.9% | **87.1%** |
| Passes credited to the right player | 17.1% | 34.2% | 35.4% | 40.3% | **37.9%** |
| Passes credited to the right track | 56.4% | 58.5% | 59.9% | 63.8% | **64.4%** |
| Carries credited to the right player | 17.2% | 35.1% | 36.0% | 41.1% | **37.6%** |
| Carries credited to the right track | 57.2% | 59.4% | 60.6% | 65.1% | **65.1%** |
| Shots credited to the right player, of 67 | 7 | 11 | 13 | 18 | **20** |
| Segments per player-minute (fewer is better) | not measured | 9.44 | 9.44 | 7.22 | **7.13** |
| Visible time in segments of 10 s or longer | not measured | 66.7% | 66.7% | 73.1% | **73.8%** |
| Segment purity (one person per segment) | not measured | 97.1% | 97.1% | 97.2% | **96.6%** |

How to read the columns:

- **29 September to 1 October** is the identity stage's work (Group C's part: a new identity
  model, grouping and naming rules). Detection and tracking did not change in that time, which is
  why "detected" stays at 89.7%.
- **1 October to 14 November** nothing in detection or tracking changed. A fine-tuned ball
  detector was tried on 1 October and rejected (experiment E4).
- **15 November** the ball-only detector was run on every frame instead of only where the
  football detector saw no ball (E6).
- **17 Nov** is the retrained YOLOv8x with its own ball class and no ball-only detector (E13,
  E15). Tracker and everything after it are unchanged, so the identity gains in this column come
  from better boxes and longer tracks alone.
- **Now** is the YOLO26x that replaced it on 22 November (E17), also with its own ball class.
  It is nearly a tie: the YOLO26x finds more players, balls and shots; the YOLOv8x names players
  and goalkeepers a little better.

### On the 49 hand-labelled SoccerNet tracking test clips

These clips were boxed and numbered by hand by SoccerNet's annotators, so they test detection
and tracking directly. They
were first used for tracking on 15 November; before that only the ball had been measured on them.

| | Before (Roboflow detectors) | 17 Nov (retrained YOLOv8x) | Now (YOLO26x) |
| --- | --- | --- | --- |
| True player boxes the detector covers at confidence 0.1 | 82.0% | 96.2% | **96.6%** |
| Share of the detector's boxes that are a true one | 76.3% | 89.0% | **90.8%** |
| HOTA | 48.4 | 62.4 | **62.8** |
| Detection accuracy (DetA) | 58.6 | 73.8 | **74.1** |
| Association accuracy (AssA) | 40.0 | 53.0 | **53.4** |
| MOTA | 68.1 | 89.0 | **89.8** |
| IDF1 | 56.0 | 71.1 | **71.3** |
| Tracklets for 1,146 people (fewer is better) | 5,780 | 2,585 | **2,528** |
| Identity switches | 3,595 | 1,762 | **1,771** |
| Ball found, most confident ball at 0.1 | 48.5% until 15 Nov, 51.1% after | 78.1% | **81.6%** |
| Share of reported balls that are right | 60.5%, then 63.8% | 85.6% | **90.4%** |
| Balls under 10 pixels found | 40.3% | 47.9% | **54.5%** |

The retrained detectors were trained on other clips of the same dataset, so these figures flatter
them somewhat; FOOTPASS above is the independent check.

## 2. Test sets and measures

| Test set | What it is | Used for |
| --- | --- | --- |
| FOOTPASS validation | 3 games (18, 24, 47), 6 halves, 2.0 million true player-frames with shirt numbers; 3,059 passes, 2,470 carries, 162 headers, 111 crosses, 97 throw-ins, 78 blocks, 67 shots, 26 tackles | End-to-end: detection, identity, who is credited with each action |
| SoccerNet tracking test clips | 49 clips of 30 s at 25 frames/s, 1,146 people and the ball boxed by hand in every frame by SoccerNet's annotators | Ball detection, tracking (HOTA), detector box recall |
| SoccerNet camera-change labels | 6 halves of 3 matches, 272 minutes, 1,513 labelled changes (abrupt, fade, logo) | Cut detector |
| The 22 working-set halves | 11 SoccerNet matches analysed by the app; no true identities | Coverage diagnostics only |

| Measure | Meaning |
| --- | --- |
| Detected | Share of true player boxes that have a pipeline box overlapping them (IoU at least 0.5) |
| HOTA | Higher Order Tracking Accuracy: one tracking score that balances finding the boxes (DetA) against keeping each person on one track (AssA) |
| MOTA | Mostly a detection score: counts missed boxes, false boxes and identity switches |
| IDF1 | How much of each person's time sits on their single best-matching track |
| Tracklet | One unbroken track as it leaves the tracker, before segments are joined |
| Segment purity | Share of a joined segment's time that belongs to its main person |
| Ball right | In frames where the ball is visible, the most confident reported ball lies on the true ball |
| Credited to the right player | A labelled action is given to the player with the right team and shirt number |
| Credited to the right track | The action lands on the true player's track, named or not; this does not depend on reading shirt numbers |

## 3. Data this project built, changed or labelled

### Whose labels these are

Group A's detector, tracker and cut detector are trained and tested on labels made by the
datasets' own annotators:

| Labels | Made by | How this project uses them |
| --- | --- | --- |
| SoccerNet Tracking 2023: every person and the ball boxed in every frame of 30-second clips, with each track's kind (player, goalkeeper, referee, ball) | SoccerNet's annotators, by hand | 57 training clips to train the detectors; 49 test clips to test them |
| FOOTPASS: every player's box and shirt number in every frame, and who performed each action | The FOOTPASS authors | Testing only (three validation games); its training games train the identity model and the action spotter, which are other groups' parts |
| SoccerNet camera-change labels (abrupt, fade, logo) | SoccerNet's annotators | Testing the cut detector |

Where this document says "hand-labelled clips" it means SoccerNet's tracking clips.

### The clip the project labelled by hand

One clip was labelled by the project itself, by Group D (events), to score the app's events
against labels of our own. It is on the `hasif/events` branch, not in this one.

| | |
| --- | --- |
| Footage | 10 minutes of the demo match, Chelsea v Manchester United (7 February 2016): 15:00 to 25:00 of the first half, cut from the whole-match video the app plays |
| Labels | 31 actions: 14 passes, 5 crosses, 4 headers, 2 tackles, 2 throw-ins, 2 clearances, 1 block and 1 shot; 18 by Chelsea and 13 by Manchester United; 17 with a shirt number |
| File | `PitchProfile/labels/own_labels.csv`, one row per action: time in the clip, half, action, team, shirt number, player name, notes |
| How it was labelled | By hand, frame by frame at 2.5 to 5 frames a second, from full-resolution crops of the broadcast. Each action is timed to the frame where the ball is played. Shirt numbers come from the shirt when it can be read, or from the close-up that follows. Replays, crowd shots and close-ups between plays are not labelled |
| What it covers | A sample of the actions that could be seen and timed clearly, not every action: in 720p frames the ball cannot be followed through crowded play on the far side |
| How it is used | `scripts/own_labels.py check` (same branch) matches each label to the app's nearest event of the same action within 1 second and reports found, right team and right player |

It holds no boxes, so it does not train or test the detector or the tracker directly. The events
it scores do depend on them: an action can only be credited to a player the detection pass found
and followed. On 17 November that branch's notes said the score was still waiting for a run.

Apart from this clip, a search of the data drive and of both repositories on 17 November found
no box, clip or event labelled by the project.

### Training sets built from those labels

Two training sets were built by this project from the SoccerNet tracking training clips. The
images and boxes are SoccerNet's; the selection, the class mapping, the rescaling and the split
are this project's.

| | Detector training set (E13) | Ball training set (E4) |
| --- | --- | --- |
| Folder on the data drive | `SoccerNet\sn-tracking-2023\yolo_detector` | `SoccerNet\sn-tracking-2023\yolo_ball` |
| Built by | `scripts/training/prepare_detector_training.py` | `scripts/prepare_ball_training.py` (removed from the branch with the experiment) |
| Used to train | The pipeline's detector (YOLO26x, and the YOLOv8x it replaced) | The fine-tuned ball-only detector that was not adopted |
| Frames taken | Every 4th frame of each clip | Every 3rd frame of each clip |
| Training images | 9,776 from 52 clips | 12,496 from 52 clips |
| Held-out images, for choosing the checkpoint | 940 from 5 clips | 1,190 from 5 clips |
| Boxes, training | 137,418 players, 14,096 referees, 9,326 balls, 5,460 goalkeepers | 12,255 balls |
| Boxes, held out | 14,261 players, 1,340 referees, 934 balls, 585 goalkeepers | 1,161 balls |
| Images without any box | None | 241 training and 29 held-out frames without a ball, kept as negatives |
| Resolution | About half scaled from 1080p to 720p, the rest left at 1080p | All scaled from 1080p to 720p |

What was done to SoccerNet's data to make them:

- **Format.** SoccerNet's tracking boxes (one row per track and frame, in pixels) were rewritten
  as YOLO labels (one text file per image, class and box as fractions of the frame). Boxes that
  reach past the edge of the frame were cut at the edge.
- **Classes.** SoccerNet names the kind of each track in the clip's `gameinfo.ini`. Tracks named
  ball, goalkeeper, player and referee became the detector's four classes; tracks of any other
  kind were left unlabelled, so the detector learns not to report them. The ball set keeps the
  ball only.
- **Rescaling.** The clips are 1080p, while most of this project's footage is 720p. For the
  detector set a random half of the frames (seed 0) was scaled to 720p and the rest kept at
  1080p. The ball set was scaled to 720p throughout, and its detector then failed on 1080p
  footage (E4), which is why the later set mixes both.
- **Negatives.** In the ball set, frames without an annotated ball were kept with a probability
  of 0.3, so the detector also sees frames with nothing to find.
- **Split.** Five whole clips were drawn at random (seed 0) and held out in each set. SoccerNet's
  49 test clips were never used for training or for choosing a checkpoint.

### Augmentation during training

Augmented images were not stored; Ultralytics makes them on the fly at every epoch. The two
detector trainings of E13 used the same settings:

| Augmentation | Setting |
| --- | --- |
| Mosaic (four training images combined into one) | On for every image; switched off for the last 2 of the 12 epochs |
| Colour jitter | Hue 0.015, saturation 0.7, brightness 0.4 |
| Horizontal flip | Half of the images |
| Random shift | Up to 10% of the image |
| Random zoom | Up to 50% in or out |
| Rotation, shear, perspective, vertical flip, mix-up, copy-paste | Off |

Training ran at 1280 pixels with a cosine learning-rate schedule and 3 warm-up epochs. The ball
detector of E4 used Ultralytics' default augmentations as well, with the first 10 layers frozen,
8 epochs and a single class.

### Models trained on them

| Weights on the data drive | What it is | Status |
| --- | --- | --- |
| `weights\detector_v3\yolo26x\weights\best.pt` | YOLO26x (COCO weights, `weights\detector_v3\yolo26x.pt`) trained for 12 epochs on the detector training set | The pipeline's detector since 22 November (E17) |
| `weights\detector_v3\yolov8x_football\weights\best.pt` | Roboflow's football detector trained for 12 more epochs on the same set | The pipeline's detector from 17 to 22 November; kept as `football_models.PREVIOUS_PLAYER_WEIGHTS` |
| `weights\ball_v2\sn_tracking\` | Roboflow's ball-only detector trained for 8 more epochs on the ball training set | Measured, not adopted (E4) |

### Test data prepared by this project

None of this adds labels; it puts the datasets' labels and the pipeline's output in a form that
can be compared.

| Data | Where | What it is |
| --- | --- | --- |
| Test clips at 720p | Made while testing, not stored | The 49 test clips are 1080p and are scaled to 720p before detection, as most of this project's footage is |
| Tracking truth for scoring | `evidence\tracking-evaluation\<run>\gt` | SoccerNet's boxes on the sampled frames, without the ball, in the MOT format TrackEval reads |
| Detector boxes per clip | `evidence\tracking-evaluation\detections-*` | Each detector's boxes on the 49 clips, kept so tracker settings can be scored without the GPU (E11) |
| Ball candidates per clip | `evidence\ball_path_clip_candidates.csv.gz`, `ball_path_clip_truth.csv.gz` | Both Roboflow detectors' candidates and the true ball on every sampled frame of the 49 clips (E8) |
| The six analysed FOOTPASS halves | `PitchProfile-eval\data\datasets\fp-val-*` | The pipeline's stored output for each half: sampled frames, people, ball candidates, calibration, thumbnails |
| Extra ball candidates on those halves | `raw_ball_every_frame.csv.gz`, `raw_ball_v2.csv.gz` in each half | The ball-only detector on every frame (E6) and the fine-tuned detector's candidates (E4) |

The end-to-end runs of E11, E13 and E15 were made on copies of those six halves, so the stored
halves still hold the Roboflow detectors' output. The runs of the six halves with the retrained
YOLOv8x and with YOLO26x (E13, E15, E16, E17) are kept, without their thumbnails, in
`PitchProfile-eval-yolov8x\data\datasets\fp-val-*` and `PitchProfile-eval-yolo26x\data\datasets\fp-val-*`
on the data drive; point `PITCHPROFILE_DATA` at the `data` folder of one to score its runs again.

### Manual entries in the review screen

The app's review screen stores what a reviewer types in `PitchProfile\data\annotations.sqlite`.
On 17 November the working-set copy held 58 identity links (a reviewer naming an unnamed player
or confirming two as the same person) and 33 line-up bindings. It held no reviewed events, no
manual events and no track corrections, and the FOOTPASS evaluation copy was empty. None of
these entries trains or tests anything in Group A's part, and none is a labelled box or clip.

## 4. Timeline

| Date (2026) | What happened |
| --- | --- |
| 22 Sept | First version: short uploaded clips only, a general-purpose YOLO11n (COCO) detector and ByteTrack; not measured against labels |
| Before 29 Sept | Pipeline built: Roboflow YOLOv8x football detector at 1280 pixels, Roboflow ball-only detector on frames where the first saw no ball, BoT-SORT tracker with sparse optical-flow camera compensation and re-identification off, HSV-histogram cut detector, 12.5 samples per second (E1, E2) |
| 28 to 29 Sept | Baseline on the 22 working-set halves: about 14 outfield players detected per frame; 66% of detections in joined segments of 5 s or more |
| 29 Sept | First FOOTPASS measurement: 89.7% of visible player time detected |
| 30 Sept to 1 Oct | Ball detection measured on labelled clips; enlarging and tiling tried (E3); fine-tuned ball detector trained, measured and rejected (E4). Identity stage rebuilt by Group C |
| 8 Oct | Short-clip path and its YOLO11n (COCO) detector removed from the project; whole halves and matches only |
| 15 Nov | Seven proposed improvements reviewed against the recorded evidence (E5). Ball gate (E6), tiles (E7), ball-path costs (E8, E9), tracking against hand labels (E10), tracker settings (E11) and the cut detector (E12) measured |
| 16 Nov | Football detector retrained as YOLOv8x and as YOLO26x and compared (E13, E14); ball-only detector tested beside the retrained detector (E15) |
| 17 Nov | Code: the retrained YOLOv8x is the pipeline's only detector; the ball-only detector is out of the pipeline |
| 18 Nov | Tracking scored on whole FOOTPASS halves, before and after segment joining (E16) |
| 22 Nov | The pipeline's detector switched from the retrained YOLOv8x to YOLO26x; Ultralytics 8.4.214; the tracker call adapted to both releases (E17) |

## 5. Every experiment

| | Experiment | Result in one line | Decision |
| --- | --- | --- | --- |
| E1 | Cut detector: HSV histogram against grey-level difference | 115 of 133 labelled abrupt cuts found against 19 | Adopted |
| E2 | Camera-motion compensation: sparse optical flow against ORB | About twice as fast, equal or better continuity; turning it off costs 6.7 HOTA | Adopted |
| E3 | Ball: enlarged frame, tiles plus whole frame | Worse than the whole frame at 1280 | Not adopted |
| E4 | Fine-tuned ball-only detector | Better on its own dataset (58.8% against 47.2%), worse end to end (26.2% against 34.2%) | Not adopted |
| E5 | Review of seven proposed improvements | Two recommended, the rest measured or dropped | See table |
| E6 | Ball-only detector on every frame | +1.1 points of passes to the right player | Adopted 15 Nov; no longer applies (E15) |
| E7 | Tiles the way Roboflow runs the ball model | 48.7% against 48.4%, lower precision | Not adopted |
| E8 | Ball-path search costs, 135 combinations | No combination better without losing precision | Not adopted |
| E9 | Fine-tuned ball detector as a third source | No change for passes on FOOTPASS | Not adopted |
| E10 | Tracking scored against hand labels | HOTA 48.4; the detector limits it, not the sampling rate | Measurement |
| E11 | Tracker settings: 15 single, 7 combined | HOTA up to 51.3, but identities on FOOTPASS did not follow | Not adopted |
| E12 | Cut detector against SoccerNet labels | 97% of abrupt cuts and logo wipes, 89% of fades; 1.2% false | Kept as it is |
| E13 | Football detector retrained: YOLOv8x and YOLO26x | HOTA 62.4 and 62.8 against 48.4; passes to the right player 40.3% and 37.7% against 35.4% | YOLOv8x adopted 17 Nov; YOLO26x since 22 Nov (E17) |
| E14 | Ultralytics 8.4 against the pinned 8.3.199 | Same scores for the same detectors | No upgrade needed then; 8.4.214 from 22 Nov for YOLO26x (E17) |
| E15 | Ball-only detector beside the retrained detector | Under one point at best, at twice the detector time | Ball-only detector dropped |
| E16 | Tracking scored on whole FOOTPASS halves, before and after segment joining | HOTA 52.9 → 55.8 (YOLOv8x) and 55.9 (YOLO26x) for tracklets, identity switches down 64% and 63%; segment joining adds 1.0 to 1.3 HOTA and 2.0 to 2.7 IDF1 | Measurement; segment joining kept |
| E17 | The pipeline's detector switched from the retrained YOLOv8x to YOLO26x | A near tie: YOLO26x finds more (ball 81.6% against 78.1%, HOTA 62.8 against 62.4, shots 20 against 18); YOLOv8x names better (passes to the right player 40.3% against 37.9%) | YOLO26x adopted 22 Nov |

### E1. Cut detector rule (before 29 September)

The tracker is reset at every camera cut, so cuts must be found. On 42 minutes of SoccerNet 720p
footage at 12.5 samples per second, the distance between consecutive HSV hue and saturation
histograms (threshold 0.35) found 115 of 133 labelled abrupt cuts. The earlier rule, a mean
grey-level difference above 55, found 19. The script behind this figure is not in the repository;
E12 repeats the measurement on much more footage.

### E2. Camera-motion compensation (before 29 September)

BoT-SORT can correct for camera movement with ORB features or with sparse optical flow. Optical
flow measured about twice as fast as ORB with equal or better track continuity on SoccerNet 720p
at 12.5 samples per second (noted in `config/botsort_match.yaml`). E11 later put a number on what
the compensation is worth: without it HOTA falls from 48.4 to 41.7.

### E3. Enlarging and tiling the ball (30 September to 1 October)

First 10 tracking test clips, ball-only detector, confidence 0.1:

| How the frame is given to the ball model | Ball right | Precision |
| --- | --- | --- |
| Whole frame at 1280 (the pipeline then) | 48.4% | 66.3% |
| 640-pixel tiles enlarged to 1280, plus the whole frame | 41.9% | 43.0% |
| Whole frame enlarged to 1920 | 36.5% | 44.6% |

Making the ball bigger added false balls faster than true ones.

### E4. Fine-tuned ball-only detector (1 October)

Roboflow's ball-only detector was trained for 8 more epochs on the SoccerNet tracking training
clips.

| | Roboflow ball model | Fine-tuned |
| --- | --- | --- |
| Ball right at 0.1, 49 test clips (same dataset as its training) | 47.2% | 58.8% |
| Precision | 72.1% | 84.3% |
| Passes credited to the right player, FOOTPASS | 34.2% | 26.2% |
| Passes credited to the right track, FOOTPASS | 58.5% | 45.7% |

Not adopted. The reason was worked out on 15 November: on FOOTPASS it reported a ball candidate
on 46% of frames against 67% for the default detectors (18 to 19% against about 60% on game 18),
so it did not carry over to other footage. A quarter of its best candidates scored under 0.135,
where the ball-path search prefers to leave the frame empty. Its training loss was still falling
at the last epoch, and 3 of the 8 epochs were warm-up.

### E5. Review of seven proposed improvements (15 November)

A ranked list of seven improvements had been written from the code and documents alone, without
running anything. Each was checked against the recorded evidence first, then the worthwhile ones
were measured.

| | Proposal | Verdict before measuring | What was then measured |
| --- | --- | --- | --- |
| 1 | Run the ball model on tiles, as it was trained | One quick test only: a tiled run from 30 September was already worse, and recall hardly depends on ball size | E7: no gain |
| 2 | Let the ball model run unless the football detector's ball is confident | Recommended: the gate kept the ball model out of 59% of frames, and 38% of the blocking balls scored under 0.5 | E6: adopted |
| 3 | Re-test the fine-tuned ball detector fairly, then retrain | Skip the re-test: the detector failed to carry over, which re-tuned costs cannot fix | E8 and E9 confirmed it. The retraining idea became E13 |
| 4 | Temporal ball evidence: 25 frames/s or a multi-frame detector | Not now | Not done. Tracking at 25 frames/s was scored in E10 |
| 5 | Validate detection on hand labels; second pass for close-ups | Yes to hand labels. No to a close-up pass: boxes of 150 pixels or more are 2.6% of samples | E10. Close-ups were fixed by E13 instead (68.2% to 91.7% found) |
| 6 | Sweep the tracker settings; try re-identification | Low priority | E11: none adopted. Re-identification inside the tracker was not tested, because the tracker expects detector features this code does not pass |
| 7 | Harden the cut detector with a 3 x 3 grid or TransNetV2 | Leave it: false cuts are nearly absent | E12 |

Two statements made during the review were corrected by the measurements that followed:

- Fragmentation had been attributed to camera cuts. On the test clips a person gets about five
  tracklets in 30 seconds although no cut occurs in them: tracklets break inside a view.
- The claim in the proposals that FOOTPASS's player boxes are machine-made could not be confirmed
  and is not relied on anywhere.

Corrections to the documentation that came out of the review:

- 26.2% and 34.2% are both correct pass-credit figures (E4). A README pointer to another 26.2%,
  the 29 September identity figure, was wrong.
- 47.2% and 72.1% are the ball model alone, not the pipeline. The pipeline's combination of the
  two detectors had only been measured on 10 clips (44.1% and 61.7%).
- Stored cuts overstate how often the picture changes (E12).

### E6. When the ball-only detector runs (15 November)

The detection pass ran the ball-only detector only on frames where the football detector reported
no ball at all, so one weak false ball kept the better detector out.

49 test clips, most confident ball per frame:

| | Right at 0.1 | Precision at 0.1 | Right at 0.5 | Precision at 0.5 |
| --- | --- | --- | --- | --- |
| Football detector's ball class alone | 38.6% | 63.1% | 23.4% | 83.5% |
| Ball-only detector alone | 47.2% | 72.1% | 40.7% | 86.9% |
| Both, ball model only where no ball was reported (until then) | 48.5% | 60.5% | 30.4% | 81.4% |
| Both, ball model skipped where the other's ball reaches 0.5 | 50.7% | 63.2% | 42.8% | 81.2% |
| **Both, ball model on every frame** | **51.1%** | **63.8%** | **43.2%** | **82.0%** |

End to end on FOOTPASS:

| Ball model skipped where the football detector's ball reaches | Passes: right player | Passes: right track | Carries: right player | Carries: right track |
| --- | --- | --- | --- | --- |
| 0.1 (any ball; until then) | 34.3% | 58.5% | 35.1% | 59.4% |
| 0.3 | 34.7% | 59.0% | 35.3% | 59.6% |
| 0.5 | 35.0% | 59.5% | 35.5% | 60.0% |
| **never (every frame)** | **35.4%** | **59.9%** | **36.0%** | **60.6%** |

Adopted on 15 November, at about 10 more minutes of GPU per half. The gain was uneven: +3.7
points on one game, level on another, -1 on the third. It no longer applies since the ball-only
detector left the pipeline (E15).

### E7. Tiles the way Roboflow runs the ball model (15 November)

Same 10 clips as E3:

| How the frame is given to the ball model | Ball right | Precision |
| --- | --- | --- |
| Whole frame at 1280 | 48.4% | 66.3% |
| 640-pixel tiles at 640, as roboflow/sports runs it | 48.7% | 63.4% |
| 2 x 2 tiles stretched to 640 x 640, as Roboflow describes its training images | 3.1% | 4.4% |

Over all 49 clips the ball model's recall hardly depends on ball size (37.9% under 10 pixels, 41
to 49% above), so size was not what limited it. Not adopted.

### E8. Ball-path search costs (15 November)

The ball path is chosen from the candidates by a shortest-path search (`match_post.select_ball`,
in the main repository). On every sampled frame of the 49 clips:

| | Ball right | Precision |
| --- | --- | --- |
| Most confident candidate per frame | 50.6% | 63.3% |
| The search's picks | 49.1% | 77.9% |
| The path with short gaps interpolated | 57.0% | 63.2% |

Over 135 combinations of confidence weight, restart cost, step limit and bridged gap, none lifted
the path above 57.9% without lowering its precision. End to end on FOOTPASS only bridging and
interpolating longer gaps helped, by under a point for passes (35.4% to 36.0% with gaps of 16
samples bridged and 1.3 s interpolated, 36.2% at the longest). At the 16-sample setting the
path's precision on the clips fell from 63.2% to 58.9% and 2 of 13 correctly credited shots were
lost. Not adopted: what limited the ball was the detectors, not the search.

### E9. Fine-tuned ball detector as a third source (15 November)

Added beside the two default detectors instead of replacing them. On the clips the path rose to
67.6%, but those are the dataset it was trained on. On FOOTPASS passes credited to the right
player stayed at 35.4% and carries moved from 36.0% to 36.4%. Not adopted.

### E10. Tracking against hand labels (15 November)

`scripts/evaluation/evaluate_tracking_sn.py` runs the detection pass's cut detector, detector and tracker on
the 49 test clips at 720p and scores the tracklets with TrackEval.

| | HOTA | DetA | AssA | MOTA | IDF1 | Tracklets |
| --- | --- | --- | --- | --- | --- | --- |
| The pipeline (12.5 frames/s) | 48.4 | 58.6 | 40.0 | 68.1 | 56.0 | 5,780 |
| Lost tracks remembered for 2 s instead of 1 s | 48.3 | 58.6 | 40.0 | 68.1 | 56.0 | 5,610 |
| Every frame (25 frames/s) | 48.9 | 58.5 | 41.0 | 67.2 | 56.2 | 8,878 |

What it showed:

- Sampling at 12.5 frames per second costs nothing: every frame gives the same score.
- Tracks rarely mix people (association precision 75.9) but break often (association recall 42.9).
- The detector's own boxes covered only 82.0% of the true boxes at its confidence floor, so the
  detector, not the tracker's thresholds, limited detection. This is what led to E13.

### E11. Tracker settings (15 to 16 November)

The detector's boxes were kept per clip, so each setting was scored without the GPU.

| | HOTA | AssA | IDF1 | Identity switches | Tracklets |
| --- | --- | --- | --- | --- | --- |
| The pipeline | 48.4 | 40.0 | 56.0 | 3,595 | 5,780 |
| Camera-motion compensation off | 41.7 | 31.1 | 46.5 | 6,023 | 6,896 |
| Match threshold 0.7 (0.85 in the pipeline) | 45.0 | 35.4 | 50.8 | 6,175 | 9,475 |
| Match threshold 0.95 | 49.5 | 42.0 | 57.7 | 3,401 | 4,746 |
| New tracks only from boxes scoring 0.6 or more (0.25) | 49.2 | 41.2 | 57.6 | 2,927 | 4,402 |
| Overlapping boxes suppressed across classes | 49.4 | 41.2 | 57.5 | 2,975 | 5,003 |
| The last two together | 50.0 | 42.1 | 58.8 | 2,605 | 4,028 |
| All three together | 51.3 | 44.3 | 60.9 | 2,409 | 3,360 |

Other single settings (match thresholds 0.8 and 0.9, the confidence needed to continue a track, a
lower detector floor, no score fusion, a shorter memory) stayed between 47.9 and 49.1.

The three best were then run end to end on FOOTPASS:

| | The pipeline | Suppressed across classes | and new tracks at 0.6 | and match threshold 0.95 |
| --- | --- | --- | --- | --- |
| Segments per player-minute | 9.44 | 7.61 | 7.49 | 7.28 |
| Visible player time with the right identity | 52.3% | 50.0% | 51.1% | 53.3% |
| Identity right when one is given | 95.0% | 93.9% | 95.1% | 92.9% |
| Passes credited to the right player | 35.4% | 33.8% | 34.9% | 36.3% |
| Passes credited to the right track | 59.9% | 59.8% | 59.6% | 59.4% |

None adopted. Segments became fewer, but identities did not improve: the loosest setting named
more player time and got more of it wrong, the other two named less. Single halves moved by up
to 11 points either way, more than any difference between the columns. In the two middle columns
33 of about 28,000 detector batches per run hit the detector's time limit because the GPU was
shared, so about 0.1% of frames lost boxes.

### E12. Cut detector against SoccerNet's labels (15 November)

`scripts/evaluation/evaluate_cuts.py` compares the cuts stored for analysed halves with SoccerNet's
camera-change labels (Chelsea v Burnley, Barcelona v Malaga, Barcelona v Celtic).

| Kind of change | Labelled | Found within 1 s |
| --- | --- | --- |
| Abrupt | 729 | 710 (97.4%) |
| Logo wipe | 246 | 239 (97.2%) |
| Fade | 538 | 478 (88.8%) |

Of 1,474 separate detections, 18 (1.2%) have no labelled change within 2 seconds. The detector
fires on two or more consecutive samples for a third of the changes, so it stored 2,161 cuts for
these 1,474 changes: stored cut counts overstate how often the picture changes by about half
(7.9 a minute against 5.6 labelled). Kept as it is; the documentation was corrected.

### E13. Football detector retrained: YOLOv8x and YOLO26x (16 November)

E10 showed the detector was the limit, so a four-class detector (ball, goalkeeper, player,
referee) was trained on the SoccerNet tracking training clips.

| | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- |
| Starting weights | Roboflow football detector | YOLO26x trained on COCO |
| Training images | 9,776 from 52 clips, every fourth frame, half at 720p and half at 1080p | the same |
| Held out during training | 940 images from 5 clips | the same |
| Schedule | 12 epochs at 1280 pixels, batch 4 | the same |
| Training time (RTX 3090) | 3.1 hours | 3.4 hours |
| mAP50 on the held-out clips | 0.865 | 0.874 |
| Ultralytics release needed | 8.3.199 (the pinned one) | 8.4 |

Test 1, the 49 test clips (other matches than the training clips):

| | Roboflow detectors | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| True boxes the detector covers (precision) | 82.0% (76.3%) | 96.2% (89.0%) | 96.6% (90.8%) |
| HOTA | 48.4 | 62.4 | 62.8 |
| DetA | 58.6 | 73.8 | 74.0 |
| AssA | 40.0 | 53.0 | 53.4 |
| MOTA | 68.1 | 89.0 | 89.8 |
| IDF1 | 56.0 | 71.1 | 71.5 |
| Tracklets | 5,780 | 2,585 | 2,522 |
| Ball right at 0.1, own ball class alone (precision) | 38.6% (63.1%) | 78.1% (85.6%) | 81.6% (90.4%) |
| Ball right at 0.1, with the ball-only detector (precision) | 51.1% (63.8%) | 77.0% (79.8%) | 79.4% (82.6%) |

Test 2, whether it carries over to FOOTPASS footage (detector output only):

| | Roboflow detectors | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| Players found, of FOOTPASS's boxes | 91.2% | 94.9% | 95.4% |
| The same on game 18, the weakest | 85.5% | 92.5% | 94.0% |
| The same for boxes 150 pixels or taller | 68.2% | 91.7% | 92.4% |
| Frames with a ball candidate from the football detector | 58.9% | 63.8% | 66.5% |

Test 3, end to end on FOOTPASS (ball-only detector on every frame in all three columns):

| | Roboflow detectors | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- | --- |
| Player boxes detected | 89.7% | 93.4% | 94.1% |
| Segments per player-minute | 9.44 | 7.22 | 7.13 |
| Segment purity | 97.1% | 97.2% | 96.6% |
| Visible player time with the right identity | 52.3% | 59.0% | 57.6% |
| Identity right when one is given | 95.0% | 95.5% | 94.8% |
| Passes credited to the right player | 35.4% | 40.3% | 37.7% |
| Passes credited to the right track | 59.9% | 64.4% | 64.7% |
| Carries credited to the right player | 36.0% | 41.2% | 37.7% |
| Carries credited to the right track | 60.6% | 65.3% | 65.1% |
| Shots credited to the right player, of 67 | 13 | 18 | 22 |

What it showed:

- The gain comes from training on hand-labelled football clips, not from the architecture: the
  two retrained detectors are within half a point of each other on tracking.
- Tracklets are more than halved with the tracker untouched, so most breaks inside a view came
  from boxes the detector missed. Unlike the tracker settings of E11, the fewer segments come
  without mixing people or naming them wrongly.
- YOLO26x is slightly ahead on detection, the ball and shots; the retrained YOLOv8x is ahead on
  naming (passes to the right player in five of six halves).

The retrained YOLOv8x was adopted on 17 November: it ran in the pinned environment as it was, and
YOLO26x's lead did not show in the credited passes. The pipeline was switched to YOLO26x on 22
November (E17).

### E14. The newer Ultralytics release (16 November)

YOLO26 needs Ultralytics 8.4, so it ran in a second environment. To make sure the release itself
changes nothing, the Roboflow detectors and the tracker were scored under both:

| | Ultralytics 8.3.199 | Ultralytics 8.4.214 |
| --- | --- | --- |
| HOTA | 48.4 | 48.4 |
| IDF1 | 56.0 | 56.0 |
| Tracklets | 5,780 | 5,782 |
| Ball right at 0.1 (precision) | 51.1% (63.8%) | 51.1% (63.8%) |

Release 8.4 takes the tracker's memory for lost tracks in frames and no frame rate, so the
tracker call would need a small change to run under it. The pipeline stayed on the pinned
release until 22 November, when the tracker call was changed and the pipeline moved to 8.4.214
for YOLO26x (E17).

### E15. The ball-only detector beside the retrained detector (16 November)

The ball-only detector lowered the retrained detector's precision at low confidence and helped at
high confidence, so its candidates were also kept only above a confidence. FOOTPASS, retrained
YOLOv8x:

| Ball candidates | Passes: right player | Passes: right track | Carries: right player | Carries: right track |
| --- | --- | --- | --- | --- |
| **The detector's own ball class alone (the setting kept)** | **40.3%** | **63.8%** | **41.1%** | **65.1%** |
| and every candidate of the ball-only detector | 40.3% | 64.4% | 41.2% | 65.3% |
| and the ball-only detector's at 0.3 or more | 40.4% | 64.6% | 41.2% | 65.3% |
| and the ball-only detector's at 0.5 or more | 40.4% | 64.7% | 41.3% | 65.5% |
| and the ball-only detector's at 0.7 or more | 40.4% | 64.3% | 41.2% | 65.3% |

At its best the ball-only detector added 0.9 points of passes to the right track and 0.1 to the
right player, and the games disagreed: +1.9 and +2.8 points on the halves of game 24, +0.2 and
+1.3 on game 47, -0.6 and -1.0 on game 18. YOLO26x gave the same picture (64.4% alone, 65.1% at
best). It costs about 16 minutes of GPU per half, as much again as the football detector (15.5
to 17.3 minutes). It was dropped from the pipeline.

### E16. Tracking on whole FOOTPASS halves, before and after segment joining (18 November)

The tracking test of E10 and E13 uses 30-second SoccerNet clips, mostly live play from the
dataset the retrained detector was trained on, and scores tracklets before segment joining,
which needs pitch positions and teams. FOOTPASS keeps one identity per player for a whole half,
so tracking can also be scored on the six validation halves: footage the detector never saw,
with every camera cut, and with segment joining included.

`scripts/evaluation/evaluate_tracking_footpass.py` scores the tracks the halves were already
analysed with (no new GPU run): the Roboflow detector's (`PitchProfile-eval` on the data drive)
and the retrained YOLOv8x's and YOLO26x's (the E13 runs, in `PitchProfile-eval-yolov8x` and
`PitchProfile-eval-yolo26x`). Two sets of identities are scored on exactly the
same boxes: tracklets as the tracker made them, and segments after `match_events.stitch` (a
tracklet in no segment keeps its own identity). Only players and goalkeepers are scored, since
FOOTPASS boxes no referees or ball, and only on sampled frames where FOOTPASS boxes at least one
player: it boxes the main camera, not replays or close-ups, which left out 36% of the samples.
143,456 samples were scored, with 2.03 million true boxes of 154 players.

Each camera shot (as the cut detector found it) is scored as a sequence of its own, 631 in all.
The tracker restarts at every cut by design and the identity stage links players across cuts,
so this is the score of Group A's part:

| Tracks | Identities | HOTA | DetA | AssA | MOTA | IDF1 | Identity switches | Identities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Roboflow detector | tracklets | 52.9 | 62.5 | 45.0 | 68.6 | 58.5 | 32,910 | 39,643 |
| Roboflow detector | segments | 54.0 | 62.5 | 46.8 | 68.6 | 60.5 | 31,523 | 32,123 |
| Retrained YOLOv8x | tracklets | 55.8 | 63.3 | 49.3 | 72.2 | 64.3 | 11,815 | 25,606 |
| Retrained YOLOv8x | segments | 56.8 | 63.3 | 51.0 | 72.3 | 66.3 | 10,751 | 23,013 |
| **YOLO26x** | tracklets | 55.9 | 63.4 | 49.5 | 72.7 | 63.9 | 12,272 | 23,798 |
| **YOLO26x** | **segments (the pipeline now)** | **57.2** | **63.3** | **51.7** | **72.8** | **66.6** | **10,618** | **20,736** |

- **The retrained detector carries over to tracking on new footage.** HOTA rose 2.9 points and
  IDF1 5.8, and identity switches fell from 32,910 to 11,815: fewer missed boxes leave fewer
  breaks for the tracker to restart from. True boxes found (CLEAR recall) rose from 89.6% to
  93.3%, the same rise as the detection share of section 1.
- **Segment joining helps, modestly.** On the same boxes it adds 1.0 to 1.3 HOTA, 1.7 to 2.2
  AssA and 2.0 to 2.7 IDF1, and removes 4% (Roboflow), 9% (YOLOv8x) and 13% (YOLO26x) of
  identity switches. It joins 19%, 10% and 13% of the identities: fewer breaks are left to join
  with the retrained detectors.
- **The YOLO26x's tracks score slightly above the YOLOv8x's** (segments: HOTA 57.2 against 56.8,
  IDF1 66.6 against 66.3; true boxes found 94.1% against 93.3%), with fewer identities (20,736
  against 23,013): another near tie (E17).
- **Lower than on the SoccerNet clips** (HOTA 62.4, MOTA 89.0, IDF1 71.1 there), mostly on the
  detection side: tracklets' DetA is 63.3 against 73.8, AssA 49.3 against 53.0. Keeping identity
  holds up on footage the detector never saw. Part of the detection gap is the footage (true boxes
  found 93.3% against 96.2%), and more of it is the labels: FOOTPASS does not box every player,
  and its boxes are sometimes drawn wider or shorter than a tight box. Of the retrained
  detector's boxes on game 18's first half (every 10th scored frame), 18.9% had no true box at
  IoU 0.5 or more. 43% of those overlap a true box loosely; most of the rest are confident boxes
  on the pitch, and drawn on the frame they are real players FOOTPASS left without a box (players
  overlapping each other, players cut off at the edge of the picture). The precision-side scores
  (DetA, MOTA, IDP) are therefore a floor. The comparisons above are not affected: every row is
  scored against the same boxes.

Scored with one identity per player over the whole half, every cut ends every identity: HOTA
8.9 to 10.0 and IDF1 4.0 to 4.8 for all six rows. That is the cost of a cut every 8 seconds,
which the identity stage (Group C) exists to repair, not a fault of the tracker.

### E17. The pipeline's detector switched to YOLO26x (22 November)

The team chose YOLO26x over the retrained YOLOv8x as the pipeline's detector. E13 had left the two
close, but its end-to-end columns had the ball-only detector still running, so this puts them side
by side with the settings the pipeline now uses: the detector's own ball class alone.

| | Retrained YOLOv8x | YOLO26x |
| --- | --- | --- |
| Starting weights, file size | Roboflow football detector, 137 MB | COCO weights of YOLO26x, 118 MB |
| Training time (RTX 3090), mAP50 on the held-out clips | 3.1 hours, 0.865 | 3.4 hours, 0.874 |
| Ultralytics release | 8.3 and 8.4 | 8.4 or later |
| **49 SoccerNet test clips** | | |
| True boxes found (precision) at confidence 0.1 | 96.2% (89.0%) | 96.6% (90.8%) |
| HOTA, MOTA, IDF1 | 62.4, 89.0, 71.1 | 62.8, 89.8, 71.3 |
| Tracklets for 1,146 people, identity switches | 2,585, 1,762 | 2,528, 1,771 |
| Ball right at 0.1 (precision) | 78.1% (85.6%) | 81.6% (90.4%) |
| Balls under 10 pixels found | 47.9% | 54.5% |
| **FOOTPASS, the detector alone** | | |
| Players found, of FOOTPASS's boxes | 94.9% | 95.4% |
| The same on game 18, the weakest | 92.5% | 94.0% |
| The same for boxes 150 pixels or taller | 91.7% | 92.4% |
| Frames with a ball candidate | 63.8% | 66.5% |
| **FOOTPASS, end to end** | | |
| Player boxes detected | 93.4% | 94.1% |
| Visible player time with the right identity | 59.0% | 57.6% |
| Identity right when one is given | 95.5% | 94.8% |
| Goalkeepers identified | 90.9% | 87.1% |
| Passes credited to the right player, right track | 40.3%, 63.8% | 37.9%, 64.4% |
| Carries credited to the right player, right track | 41.1%, 65.1% | 37.6%, 65.1% |
| Shots credited to the right player, of 67 | 18 | 20 |
| Segments per player-minute, segment purity | 7.22, 97.2% | 7.13, 96.6% |
| Tracking per camera shot (E16), segments: HOTA, IDF1 | 56.8, 66.3 | 57.2, 66.6 |

What it showed:

- A near tie. The YOLO26x finds more: players, small balls, shots, and fewer, longer tracks. The
  YOLOv8x names players a little better: passes and carries to the right player (by 2.4 and 3.5
  points) and goalkeepers identified (by 3.8 points).
- The two agree on credit to the right track, which does not depend on reading shirt numbers
  (64.4% against 63.8% for passes, 65.1% for carries in both). The naming gap comes from the
  identity stage, whose thresholds were set with the Roboflow detector's tracks (section 7).

What changed in the code:

- `football_models.PLAYER_WEIGHTS` is `detector_v3/yolo26x/weights/best.pt`; the YOLOv8x stays
  as `PREVIOUS_PLAYER_WEIGHTS`.
- `requirements.txt` pins Ultralytics 8.4.214 (YOLO26x does not load under 8.3.199).
- `match_analysis._tracker` runs under both releases: 8.3 scales `track_buffer` by the frame rate,
  8.4 takes it in frames and no frame rate. Both keep 12 frames, about a second, at 12.5 samples
  per second (a test checks it under each release).
- `train_football_detector.py` takes `--base` (default `yolo26x.pt`; `roboflow` trains the YOLOv8x).
- `fetch_football_models.py` downloads release `detector-v4` (SHA-256 `e002a912...3cf0`).

The tracker settings, the cut detector and the sampling rate are unchanged. The halves analysed
before 22 November hold the YOLOv8x's output.

The SoccerNet figures above are from the run of 22 November with the final code (section 8). The
16 November run of E13 gave the same HOTA, AssA and MOTA, and slightly different DetA (74.0),
IDF1 (71.5), tracklets (2,522) and identity switches (1,749).

## 6. The pipeline now

| Part | What runs | Where |
| --- | --- | --- |
| Sampling | Every second frame of 25 frames/s video: 12.5 samples per second | `match_analysis.detection_pass` |
| Detector | YOLO26x, four classes (ball, goalkeeper, player, referee), 1280 pixels, confidence floor 0.1, NMS IoU 0.5; needs Ultralytics 8.4 or later | `football_models.PLAYER_WEIGHTS` = `weights\detector_v3\yolo26x\weights\best.pt` |
| Ball | The detector's own ball class, up to four candidates per frame; no second detector | `detection_pass`; the path is chosen later by `match_post.select_ball` |
| Tracker | BoT-SORT, sparse optical-flow camera compensation, re-identification off, match threshold 0.85, new tracks from 0.25, lost tracks kept about 1 s | `config/botsort_match.yaml`, `match_analysis._tracker` (written for Ultralytics 8.3 and 8.4) |
| Camera cuts | Distance between HSV histograms of consecutive samples above 0.35; the tracker restarts at a cut | `match_analysis.CutDetector` |
| Segment joining | Tracklets joined across gaps up to 1.2 s when the positions agree | `match_events.stitch` |

Roboflow's two detectors are no longer part of the pipeline. Its football detector is still
downloaded, because the YOLOv8x the pipeline used until 22 November is trained from it
(`football_models.ROBOFLOW_PLAYER_WEIGHTS`, `PREVIOUS_PLAYER_WEIGHTS`); its ball-only detector
is not loaded or downloaded any more. The pipeline needs Ultralytics 8.4 or later
(`requirements.txt`: 8.4.214).

To get the detector on another machine: the trained file (`best.pt`, 118 MB, too large for
GitHub's file limit) is attached to the repository's release `detector-v4`.
`scripts/fetch_football_models.py` downloads it with the GitHub CLI and checks its SHA-256
(`e002a912...3cf0`); it can also be downloaded from the release page and saved as
`weights\detector_v3\yolo26x\weights\best.pt`. To train it again instead:
`scripts/training/prepare_detector_training.py` builds the training images from the SoccerNet tracking
clips and `scripts/training/train_football_detector.py` trains from YOLO26x's COCO weights
(`weights\detector_v3\yolo26x.pt`; about 3.4 hours on an RTX 3090). The YOLOv8x of 17 November
is release `detector-v3`.

## 7. What has not been done, and what to keep in mind

- **Only this branch has the change.** The main repository (AIFootballProfiler) still runs the
  two Roboflow detectors, and the model documentation (Word) and the slides still describe them.
- **The 22 working-set halves were not analysed again.** Their stored tracks and statistics, and
  every working-set figure in the other documents, come from the Roboflow detectors. A half
  gets the YOLO26x when it is analysed again.
- **One half got worse.** With the YOLO26x the right-identity share rose by 3 to 17 points on
  five FOOTPASS halves and fell 2.4 points on the first half of game 24 (36.9% to 34.5%); with
  the YOLOv8x that half fell 11 points (to 25.9%). The naming thresholds of the identity stage
  were set with the Roboflow detector's tracks and have not been set again.
- **Game 24 gained least by dropping the ball-only detector.** Its passes credited to the right
  track are 75.4% and 68.4% now against 75.2% and 69.9% before (73.5% and 66.9% with the
  YOLOv8x); the other four halves gained 5 to 10 points.
- **The test clips are the detector's own dataset** (other matches). FOOTPASS is the
  independent test, and only three games of it. FOOTPASS leaves some players without a box, so
  the precision-side tracking scores there are a floor (E16).
- **The tracker settings were swept with the Roboflow detector's boxes** (E11), not with the
  YOLO26x's.
- **YOLO26x against YOLOv8x is a near tie** (E17): it leads on finding players, the ball and
  shots, and trails on naming (passes and carries to the right player, goalkeepers identified).
  The naming thresholds were set with the Roboflow detector's tracks, so it may be a matter of
  setting them again, which was not tried.
- **The ball is still the weakest part.** On FOOTPASS the detector reports a ball candidate on
  66.5% of frames (63.8% with the YOLOv8x). A second detector of the same kind does not recover the rest (E15). Not tried:
  a detector that sees several consecutive frames, training on full-resolution tiles, and longer
  training with more weight on the ball.
- **Tackles and blocks** are credited rarely and were not improved by anything here.

## 8. Scripts and report files

Reports are in `evidence\` on the data drive. The branch keeps the scripts that train and test
the pipeline as it is now. Scripts and options written only for experiments that were not
adopted were removed from the branch on 17 November; their results stay in the report files
listed here and in this document.

### Scripts in the branch

Measuring scripts are in `scripts/evaluation/`, training scripts in `scripts/training/`, and
`fetch_football_models.py` in `scripts/`.

| Script | What it does | Report |
| --- | --- | --- |
| `prepare_detector_training.py` | Builds the detector training set from the SoccerNet tracking training clips (section 3) | the image and label folders |
| `train_football_detector.py` | Trains the pipeline's detector: YOLO26x from its COCO weights (`--base roboflow --name yolov8x_football` trains the YOLOv8x it replaced) | `weights\detector_v3\yolo26x\` |
| `evaluate_ball_detection.py` | The detector's ball class on the 49 test clips | `ball_detection_<tag>.json` |
| `evaluate_tracking_sn.py`, `evaluate_tracking.py` | Cut detector, detector and tracker on the 49 test clips, scored with TrackEval (HOTA, MOTA, IDF1) | `tracking_sn_<tag>.json` |
| `evaluate_detector_footpass.py` | Players found and ball candidates on FOOTPASS footage | `detector_footpass_<tag>.json` |
| `analyse_footpass.py`, `evaluate_identity_footpass.py` | The whole pipeline on the FOOTPASS validation halves, scored against true identities and actions | `identity_footpass_<tag>.json` |
| `evaluate_tracking_footpass.py` | Tracklets and joined segments of the analysed FOOTPASS halves, scored per camera shot and over the whole half with TrackEval (E16) | `tracking_footpass_<tag>.json` |
| `evaluate_cuts.py` | Stored cuts against SoccerNet's camera-change labels | `cut_detection.json` |
| `fetch_football_models.py` | Downloads Roboflow's football detector and the pipeline's detector (release `detector-v4`) | none |

After the removal the three test scripts were run once more on 17 November (reports tagged
`pipeline`), and each gave the figures recorded in this document:

| Script | Result of the run | Recorded |
| --- | --- | --- |
| `evaluate_ball_detection.py` | Ball right 78.1%, precision 85.6%, under 10 pixels 47.9% | the same |
| `evaluate_tracking_sn.py` | HOTA 62.4, DetA 73.8, AssA 53.0, MOTA 89.0, IDF1 71.1, 2,585 tracklets, 1,762 identity switches; detector boxes 96.2% found at 89.0% precision | the same |
| `evaluate_detector_footpass.py` | Players found 94.9% (game 18: 92.5%; boxes of 150 pixels or taller: 91.6%); a ball candidate on 63.8% of frames | the same, with 91.7% for the tall boxes |

The end-to-end FOOTPASS figures of section 1 were not run again after the removal; they need
the whole project, and the detector, tracker and ball candidates they rest on are the ones
checked above.

After the switch to YOLO26x the same three scripts were run again on 22 November, with the final
code under Ultralytics 8.4.214 and one GPU job at a time (reports tagged `yolo26x_pipeline`):

| Script | Result of the run | The 16 November runs of E13 |
| --- | --- | --- |
| `evaluate_ball_detection.py` | Ball right 81.6%, precision 90.4%, under 10 pixels 54.5% | the same |
| `evaluate_tracking_sn.py` | HOTA 62.8, DetA 74.1, AssA 53.4, MOTA 89.8, IDF1 71.3, 2,528 tracklets, 1,771 identity switches; detector boxes 96.6% found at 90.8% precision | the same, except DetA 74.0, IDF1 71.5, 2,522 tracklets, 1,749 identity switches |
| `evaluate_detector_footpass.py` | Players found 95.4% (game 18: 94.0%; boxes of 150 pixels or taller: 92.4%); a ball candidate on 66.5% of frames | the same |

The tracking run was repeated once (`yolo26x_pipeline_repeat`) and gave the same figures, so the
small differences from the 16 November run are not run-to-run variation on the GPU. Their cause
was not found: the tracker call computes the same lost-track memory (12 frames) as the one used on 16
November, and HOTA, AssA and MOTA agree.
No run logged an "NMS time limit exceeded" warning. The end-to-end FOOTPASS figures of the
YOLO26x are those of the analysis of 16 November (`identity_footpass_detector_yolo26x_own_ball.json`);
they were not run again.

### Report files of each experiment

| Experiment | Report files | Can still be run from the branch |
| --- | --- | --- |
| Section 1, FOOTPASS columns | `identity_footpass_baseline_fill.json` (29 Sept), `identity_footpass_before_ball.json` (1 Oct), `identity_footpass_ballgate_always.json` (15 Nov), `identity_footpass_detector_yolov8x_football_own_ball.json` (17 Nov), `identity_footpass_detector_yolo26x_own_ball.json` (now) | Yes, for the pipeline as it is now |
| E3, E7 tiles and enlarged frames | `ball_detection_ball_10clips.json`, `ball_detection_balltile_10clips.json`, `ball_detection_ball1920_10clips.json`, `ball_detection_balltile640only_10clips.json`, `ball_detection_ballgrid2_10clips.json` | No |
| E4 fine-tuned ball detector | `ball_detection_ball_full.json`, `ball_detection_ball_v2.json`, `identity_footpass_before_ball.json`, `identity_footpass_ball_v2.json` | No |
| E6 ball gate | `ball_detection_current_gate0.1_full.json`, `ball_detection_current_gate0.5_full.json`, `ball_detection_current_always_full.json`, `ball_detection_player_full.json`, `identity_footpass_ballgate_*.json` | No |
| E8, E9 ball-path costs | `ball_path_search.json`, `identity_footpass_ballpath_*.json` | No |
| E10 tracking against hand labels | `tracking_sn_current.json`, `tracking_sn_buffer60.json`, `tracking_sn_every_frame.json` | Yes, for the pipeline as it is now |
| E11 tracker settings | the other `tracking_sn_*.json`, `identity_footpass_tracker_*.json` | No |
| E12 cut detector | `cut_detection.json` | Yes |
| E13 retrained detectors | `tracking_sn_det_yolov8x_football_pinned.json`, `tracking_sn_det_yolo26x.json`, `ball_detection_yolov8x_football_*.json`, `ball_detection_yolo26x_*.json`, `detector_footpass_*.json`, `identity_footpass_detector_yolov8x_football.json`, `identity_footpass_detector_yolo26x.json` | Yes, for both detectors |
| E14 newer Ultralytics | `tracking_sn_current_ultralytics84.json`, `ball_detection_current_always_ultralytics84.json` | No |
| E15 ball-only detector beside the retrained one | `identity_footpass_detector_*_own_ball.json`, `identity_footpass_detector_*_ball_model_from_03.json`, `_05`, `_07` | No |
| E16 tracking on whole FOOTPASS halves | `tracking_footpass_roboflow.json`, `tracking_footpass_retrained.json` (the YOLOv8x's), `tracking_footpass_yolo26x.json` | Yes |
| E17 YOLO26x against YOLOv8x as the pipeline's detector | `identity_footpass_detector_yolo26x_own_ball.json`, `identity_footpass_detector_yolov8x_football_own_ball.json`, `tracking_sn_det_yolo26x.json`, `ball_detection_yolo26x_ball_alone.json`, `detector_footpass_yolo26x.json`, `tracking_footpass_yolo26x.json`; the runs of 22 November with the final code: `ball_detection_yolo26x_pipeline.json`, `tracking_sn_yolo26x_pipeline.json`, `detector_footpass_yolo26x_pipeline.json` | Yes |

Notes for anyone running the tests:

- The weights of both retrained detectors are in `weights\detector_v3\` (`yolo26x`, the
  pipeline's, and `yolov8x_football`). YOLO26x loads only under Ultralytics 8.4 or later; the
  YOLOv8x loads under 8.3 and 8.4. `requirements.txt` pins 8.4.214.
- Ultralytics 8.4 prints a notice that `half=True` in `predict` is deprecated (it takes
  `quantize` there). It still works and is not changed here, because 8.3 has no `quantize`.
- Run one detector job on the GPU at a time. When several share it, Ultralytics logs "NMS time
  limit exceeded" and silently drops boxes, which makes a run useless; search the log for it.
- The branch holds Group A's files only. Its code imports other modules of the project
  (`storage`, `runtime`, `vision`, Group B's `fieldcal` and `kits`, `soccernet` and others),
  so it runs from a copy of the whole project with these files laid over it, keeping the main
  repository's `match_events.py` (the branch's copy holds only the segment joining).
