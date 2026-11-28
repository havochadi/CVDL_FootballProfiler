# Our data and our labels

This page explains what data PitchProfile is built on, which parts we labelled or curated ourselves, and what each part changes in the pipeline. Every number comes from the project's own measurement files; the source document is named next to each figure so it can be checked.

In short: we labelled a clip of our own to test the whole system, we built three training sets by curating public football datasets for our own purposes, and the app itself is an annotation tool whose human labels feed straight back into the statistics.

## The four kinds of data

```mermaid
flowchart LR
    subgraph OWN["Labelled by us"]
        L1["Own events clip<br>31 actions, 10 min<br>labels/own_labels.csv"]
        L2["Review-desk labels<br>identity links, line-up bindings,<br>team assignments"]
    end
    subgraph CUR["Curated by us from public data"]
        C1["Detector training set<br>9,776 frames, 166k boxes"]
        C2["Identity training set<br>6.0M player thumbnails"]
        C3["Action-spotter fine-tune set<br>53 games"]
        C4["Working set<br>11 matches, 22 halves"]
    end
    subgraph TEST["Held-out test sets"]
        T1["SoccerNet tracking test<br>49 clips"]
        T2["FOOTPASS validation<br>3 games, 2.0M player-frames"]
        T3["SoccerTrack v2, camera-change labels,<br>SN-Jersey test"]
    end
    C1 --> M1["YOLO26x detector"]
    C2 --> M2["CLIP ViT-B/16 identity model"]
    C3 --> M3["T-DEED action spotter"]
    M1 & M2 & M3 --> P["PitchProfile pipeline"]
    C4 --> P
    L2 --> P
    P --> S["Per-player statistics"]
    L1 -. scores .-> S
    T1 & T2 & T3 -. score .-> P
```

## 1. The clip we labelled ourselves

In feedback on 12 November, Prof Panicker confirmed that labelling players' actions and who the players are counts as curating our own dataset. Group D (Hasif) labelled a clip by hand to give the app a score that does not depend on any public label set.

| | |
| --- | --- |
| Footage | 10 minutes of Chelsea v Manchester United (7 February 2016), 15:00 to 25:00 of the first half. This is the match the demo plays. |
| Labels | 31 actions: 14 passes, 5 crosses, 4 headers, 2 tackles, 2 throw-ins, 2 clearances, 1 block and 1 shot. 18 by Chelsea, 13 by Manchester United. 17 carry a readable shirt number. |
| Method | Frame by frame at 2.5 to 5 frames a second, from full-resolution crops of the broadcast. Each action is timed to the frame where the ball is played. Shirt numbers come from the shirt, or from the close-up that follows. Replays and crowd shots are skipped. |
| File | [`PitchProfile/labels/own_labels.csv`](../PitchProfile/labels/own_labels.csv): time, half, action, team, shirt number, player name, notes |
| Tooling | [`PitchProfile/scripts/own_labels.py`](../PitchProfile/scripts/own_labels.py) cuts the clip from the match video, writes a blank sheet, and scores the app against a filled one |

A sample of the sheet:

```csv
time,half,action,team,jersey,name,notes
0:12.3,1,pass,Chelsea,8,Oscar,ground pass out wide to Fabregas
0:21.0,1,block,Manchester United,17,Blind,blocks Willian's pass with his head
2:01.9,1,shot,Manchester United,9,Martial,near post; saved by Courtois for a corner (seen in the replay)
```

### What the clip told us

`own_labels.py check` matches each label to the app's nearest event of the same type within one second and reports whether the action was found, whether the team was right, and whether the right player (team and shirt number) was credited. Result on 17 November ([docs/GROUP_D_EVENTS.md](../PitchProfile/docs/GROUP_D_EVENTS.md), C9):

| Action | Labels | Found | Right team, when found | Right player |
| --- | --- | --- | --- | --- |
| All | 31 | 61% (19) | 89% (17 of 19) | 1 of 17 with a number |
| Pass | 14 | 79% (11) | 91% (10 of 11) | 1 of 7 |
| Header | 4 | 75% (3) | 3 of 3 | 0 of 2 |
| Cross | 5 | 40% (2) | 2 of 2 | 0 of 1 |
| Tackle | 2 | 0 | n/a | 0 of 1 |

### How it helps the pipeline

- It checks the public benchmarks against footage we chose. On our clip the app finds most passes and headers at the right moment and nearly always gives them the right team. That agrees with the held-out public scores (passes found 90% on FOOTPASS), so those scores are not an artefact of one dataset's labelling conventions.
- It found the weakest stage. The app finds actions well enough; crediting them to a named player is where it fails. Only 6 of the 19 found actions got a player at all. The diagnostic built for this (C4a, `scripts/credit_reasons.py`) then showed why across six halves: in about a third of uncredited passes the ball was not detected at that moment, and in 40% it was seen but not on any player of the acting team. That points the next round of work at ball detection and crediting rather than at the action model.
- It can be repeated. Cut a clip, label it in a spreadsheet, run one command, and the score appears on the app's Model performance page (`/review`, then Model performance). Adding a second labelled clip needs no new code.

The clip has no bounding boxes, so it does not train or test the detector directly. It does test it indirectly: an action can only be credited to a player the detector found and the tracker followed.

## 2. Human labels made inside the app

The app is also an annotation tool. A reviewer's labels are stored in `annotations.sqlite` on the data drive and are applied every time a match is processed.

| Label | Where it is made | What it changes |
| --- | --- | --- |
| Identity links | Review desk, **Identify player** and **Name players** | Names an unnamed player or merges two profiles into one person. Statistics, heatmaps and profiles follow the corrected identity, and the correction survives re-analysis. |
| Line-up bindings | Review desk, **Match centre** | Ties each kit cluster to the real club, so shirt numbers resolve to match-day names and portraits. |
| Team assignments | Studio, **Assign teams** | Puts chosen tracklets on Team A or B, or marks them as referees or not players, when kit colours fail. Stored per half in `team_overrides.json` and applied before attack direction, events and identities are worked out. |
| Reviewed event outcomes | Review desk, **Stats & maps** | Confirms a goal, saved shot, block or miss for a spotted shot, which the video model alone reports only as an attempt. |

On 17 November the working copy held 58 identity links and 33 line-up bindings made by the team ([EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md), section 3). The review desk shows who confirmed each identity.

These labels act on the output, not the model weights: they fix what the models got wrong for that match. They are the human-in-the-loop half of the system, and they are the obvious seed for a future identity training set taken from our own matches.

## 3. Training sets we curated

We did not draw boxes on SoccerNet or FOOTPASS footage: their annotators did. What we did was select, convert, rebalance and split their labels into training sets built for this pipeline and its footage. The rubric's Excellent column lists "curated existing dataset" for exactly this.

### Detector training set (Group A)

Built by [`scripts/training/prepare_detector_training.py`](../PitchProfile/scripts/training/prepare_detector_training.py) from the SoccerNet Tracking 2023 training clips. Full details are in [EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md), section 3.

| | |
| --- | --- |
| Images | 9,776 training frames from 52 clips, 940 held-out frames from 5 clips (every 4th frame) |
| Boxes | 137,418 players, 14,096 referees, 9,326 balls, 5,460 goalkeepers in training |
| Classes | SoccerNet's per-track role mapped to our four classes (ball, goalkeeper, player, referee); other roles left unlabelled so the detector learns not to report them |
| Resolution | Half the frames scaled from 1080p to 720p (seed 0), half left at 1080p. Our library is 720p, and an earlier ball-only set built at 720p only failed on 1080p footage (experiment E4), so the mix was a deliberate fix. |
| Split | Five whole clips held out for checkpoint choice; SoccerNet's 49 test clips never touched |

What it changed, with the tracker untouched ([EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md), E13 and E20):

| Measured on data the detector never trained on | Downloaded Roboflow detector | Our YOLO26x |
| --- | --- | --- |
| Tracking quality, HOTA (49 SoccerNet test clips) | 48.4 | 62.8 |
| Identity score, IDF1 | 56.0 | 71.3 |
| Tracklets for the same 1,146 people | 5,780 | 2,528 |
| Ball found, detector's own ball class | 38.6% | 81.6% |
| Player boxes found, 3 unseen FOOTPASS games | 89.7% | 94.1% |
| Shots credited to the right player, of 67 | 13 | 22 |

The two retrained detectors (YOLOv8x and YOLO26x) score within half a point of each other on tracking, so the gain comes from the curated training data rather than the architecture.

### Identity training set (Group C)

Built by `scripts/train_identity_models.py` from FOOTPASS training games and SN-Jersey-2023 ([MODELS.md](../PitchProfile/MODELS.md)).

- 6.0 million player thumbnails of 1,485 players from all 48 FOOTPASS training games, each tagged with the true player.
- Shirt-number targets taken only from thumbnails that the legibility classifier finds readable (`--legible-only`), so the number heads are not trained on blurred or turned-away shirts.
- Team-mates in the same kit used as the negatives for the appearance embedding, because the hard case in football is telling two players in identical shirts apart.

Going from 19 to 48 training games raised the share of player time named correctly from 48.9% to 53.0% on FOOTPASS and from 71.8% to 75.7% on SoccerNet clips. Across the whole pipeline, visible player time with the right identity went from 26.2% (29 September) to 59.0% with the retrained YOLOv8x detector and 57.6% with YOLO26x, and a name, once given, is right about 95% of the time.

### Action-spotter fine-tuning set (Group D)

Built by `football_profiler/spotter_data.py` and `scripts/pack_spotter_frames.py`: SoccerNet Ball Action Spotting (5 games) plus FOOTPASS (48 games). FOOTPASS's coarse labels were mapped onto the spotter's finer classes (a FOOTPASS "pass" may be a pass, a lofted pass or a free kick), and tackles and blocks were weighted up because they are rare. Fine-tuning raised mean average precision on held-out games from 0.478 to 0.604 on FOOTPASS and from 0.606 to 0.628 on SoccerNet BAS.

### The working set

From the 23 complete SoccerNet matches downloaded at 720p, 11 matches (22 halves) were chosen to keep SoccerNet's official train, validation and test split and a spread across the Premier League, La Liga, Serie A, Bundesliga, Ligue 1 and the Champions League. Only these are analysed, trained on and shown. Six of them were re-run end to end with the final YOLO26x detector and are the matches in the Studio today.

## 4. Test sets and ground truth

Every headline figure is measured on data the model did not train on.

| Test set | What is labelled | Used to test |
| --- | --- | --- |
| SoccerNet Tracking 2023 test, 49 clips of 30 s | Every person and the ball, boxed by hand in every frame | Detection, tracking (HOTA, MOTA, IDF1), ball |
| FOOTPASS validation, 3 games, 6 halves | 2.0 million player boxes with shirt numbers; 3,059 passes, 2,470 carries, 67 shots and more, each with the true player | The whole pipeline end to end: detection, identity, who is credited with each action |
| SoccerNet camera-change labels, 3 matches | 1,513 camera changes (abrupt, fade, logo) | The camera-cut detector |
| SoccerTrack v2, match 117092 | Player positions, ball track and ball actions | The event rules on perfect positions (passes: precision 0.69, recall 0.70) |
| SN-Jersey-2023 test, 1,211 tracklets | Shirt numbers | The shirt-number reader (80.3% read correctly) |
| Our own clip | 31 actions with team and shirt number | Events, team and player crediting (section 1) |

## 5. What we have not labelled

To be clear about the limits: we have not drawn bounding boxes or traced ball positions ourselves, and the review-desk labels have not yet been used to retrain a model. The detector's training boxes are SoccerNet's, the identity model's player tags are FOOTPASS's. The next step for the dataset would be to export the review desk's confirmed identities as a training set from our own matches, and to label more clips with `own_labels.py`, especially tackles: the public spotter we started from learned them from only 34 examples.

## Licences

SoccerNet video and FOOTPASS are used under the SoccerNet NDA for research. Neither is redistributed in this repository; the video, weights and analysis outputs live on the data drive. See [PitchProfile/THIRD_PARTY_NOTICES.md](../PitchProfile/THIRD_PARTY_NOTICES.md).
