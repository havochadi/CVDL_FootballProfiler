# Full-match analysis: broadcast video to player statistics

PitchProfile watches a broadcast half or a whole match and produces statistics for every player it can
see: heatmap, distance, speeds, time on the ball, passes, carries, take-ons, shots, tackles,
interceptions, recoveries, pressures, off-ball runs and more. The analysis reads **only the video**. It
uses no tracking feeds, event data or calibration files. SoccerNet, FOOTPASS and SoccerTrack annotations
train the models and measure their accuracy; they are never inputs to an analysis.

The review desk can also connect historical line-ups and results from ESPN. These records help a
reviewer name players; they are not inputs to the detection, tracking or event models.

## Running it

Run these from `PitchProfile/`. Activating the environment is unnecessary.

```powershell
# One-off: detector, pitch-keypoint, shirt-number and action-spotter weights (SHA-256 checked)
.\.venv\Scripts\python.exe scripts\fetch_football_models.py

# Analyse every working-set half not yet done (25 to 30 minutes per half on the RTX 3090)
.\.venv\Scripts\python.exe scripts\analyse_matches.py
.\.venv\Scripts\python.exe scripts\analyse_matches.py --match Chelsea --half 1

# Video passes that add evidence to analysed halves (about 1 and 2 minutes per half)
.\.venv\Scripts\python.exe scripts\extract_crops.py        # up to 24 thumbnails per tracklet
.\.venv\Scripts\python.exe scripts\spot_actions.py         # tackles, blocks, headers, crosses, shots, ...

# Re-run only the CPU stages from saved evidence (a few minutes per half),
# e.g. after changing event logic or retraining a model
.\.venv\Scripts\python.exe scripts\analyse_matches.py --postprocess-only

# Join both halves of each analysed match into one whole-match dataset
.\.venv\Scripts\python.exe scripts\build_whole_matches.py
```

Only the matches in the working set (`D:\CVDL Football Data\SoccerNet\working_set.json`, 11 of the 23
local matches) are analysed in batch; `--all-videos` overrides this. The six matches in the Studio today
were re-run end to end with the YOLO26x detector. More 720p matches can be added with
`scripts\download_soccernet_720p.py --sample N --download`, and any video can be uploaded in the app.

## The Studio and the review desk

The app has two front ends on one server.

**The Studio** (`/`) is for watching a match with its models:

- **Match library** lists the analysed matches and halves and takes uploads of any length. An upload is
  prepared for browser replay, analysed by the whole pipeline and opened when it is ready.
- **Match centre** puts the replay, an interactive tactical map, the event feed and the model estimates
  on one video clock. Select a pitch marker to follow a player and step through their actions with
  **Last** and **Next**. **Assign teams** puts chosen players on Team A or B, or marks them as referees or
  not players, when the kit colours fail; the choice is stored per tracklet in the half's
  `team_overrides.json` and the analysis stages re-run from the saved detections.
- **Match stats** compares the two teams and lists every player in a sortable table.
- **Live** runs the detection side of the pipeline in real time (below).
- **Model segments**: one page per model group (Detection & tracking, Pitch mapping, Player identity,
  Events, Statistics), each with a dashboard of held-out benchmark results and this recording's charts,
  the annotated replay, and the group's benchmark studies. **All models** shows the five at the playhead.

**The review desk** (`/review`) is for correcting and checking:

1. In **Review players**, choose a match and work through the player queue with the footage beside each
   player. Use the green appearance timeline or event timestamps to seek.
2. **Identify player** compares the paused player with the match-day line-up cards (photos, names and
   numbers) and saves a correction. **Name players** names the unnamed ones in bulk. Corrections survive
   re-analysis: they follow the player through renames and are copied into the whole match.
3. **Stats & maps** shows the player's percentile profile, movement, physical statistics and event maps.
4. **Model performance** shows every model version's measured scores side by side, including the score
   against our own labelled clip (`scripts/own_labels.py`).

Keyboard shortcuts outside form fields: **Space/K** play or pause, **J/L** seek five seconds.

## Event maps and outcome review

In **Review players → Stats & maps**, choose passes, shots, tackles, interceptions, carries, dribbles,
recoveries, clearances, pressures or touches.

- **Events & pass routes** shows origins and destinations, coloured by outcome. Select a marker or an
  event in the list, then **Watch moment** to seek the video. The inspector saves a reviewed outcome with
  your name and a note.
- **Origin heatmap** counts event origins in spatial bins. Outcome and time-range filters apply to both
  displays. Known attack directions are rotated to the right; **Stadium view** shows the original
  coordinates. Missing positions or directions are reported and left out, not invented.
- Completed and intercepted passes come from the event rules. Tackles and interceptions mark successful
  changes of possession, not every attempted challenge. The action spotter recognises shot attempts, not
  their outcome: goals, saves, blocks and misses stay **Unknown** until a reviewer confirms them.
- The inspector can show ESPN's reported shot outcomes for the linked player. Those use the match clock,
  which may differ from the video's, so confirm the moment before applying an outcome.

Reviewed outcomes live in `annotations.sqlite` with their change history. The original `events.json` and
the model-derived statistics are unchanged, and a review is never applied to a different event after
reprocessing.

## Historical line-ups, player names and portraits

**Match centre** in the review desk shows the sourced final score, venue and match-day squads. Records
for all 23 downloaded fixtures are cached in `D:\CVDL Football Data\PitchProfile\data\match_context`,
with available portraits and badges in the sibling `match_assets` folder.

1. Open **Match centre · line-ups, score & kit groups**. **Connect match data** searches by competition,
   date and teams; an ESPN match link or event ID can be given when the fixture is ambiguous.
2. Check the footage and assign **Kit A** and **Kit B** to the actual teams. Kit groups are colour
   clusters, not home and away. Save the confirmation.
3. Detected shirt numbers then resolve against the match-day roster. A line-up match is a suggestion
   until confirmed; missing squad numbers and unused substitutes are flagged.
4. **Identify player** confirms individual players. The tracking ID, footage and statistics stay attached,
   original number readings are kept, and duplicate identity links are shown before merging.

For Chelsea v Manchester United on 7 February 2016 the source reports 1–1
([ESPN match source](https://www.espn.com/soccer/match/_/gameId/422419)). ESPN's public feed is
undocumented and can change; a failed refresh keeps the cached match. To cache new fixtures:

```powershell
.\.venv\Scripts\python.exe scripts\sync_match_context.py
.\.venv\Scripts\python.exe scripts\sync_match_context.py --match Chelsea --refresh
```

## Match stats and figures that follow the video

Three views show a match's statistics. All are built from what the analysis saved; none re-runs a model.

**Match stats** shows the whole match for both teams (possession, passing, attacking, defending and
movement) side by side, and a sortable table of every player (time on screen, distance, top speed,
sprints, touches, passes and pass accuracy, carries, shots, tackles, interceptions, recoveries). Players
seen for under a minute are listed on request. Tackles, blocks and headers are the action spotter's
expected counts, and movement covers only the time a player is on screen.

**Model estimates** in the Match centre has a second scope, "Live · follows the video": observed
possession, passes, shot attempts and carries counted up to the current video time. Possession needs the
saved possession spells (`possession.json`, `[start, end, team]`, written by post-processing and the
whole-match build). For analyses made before that file existed:

```powershell
.\.venv\Scripts\python.exe scripts\write_possession_timeline.py            # every half and whole match
.\.venv\Scripts\python.exe scripts\write_possession_timeline.py --match Chelsea
```

The script checks that each recording's spells add up to the possession in `match_stats.json`. It must
run with the settings the analysis ran with: the six Studio matches were re-run with
`PITCHPROFILE_KIT_REFERENCE` (kit groups A and B keep their meaning from an earlier analysis), code on the
`rerun-pipeline` branch. Without it, Chelsea v Manchester United (two kit colours with almost equal
shares) comes out with Team A and Team B swapped and its check fails; the other five matches are
unaffected.

**A selected player** (click a marker on the tactical map) shows their figures up to the video's current
time beside the whole-match figure ("21 of 45 passes"). The movement figures come from
`GET /api/studio/matches/{id}/timeline`, which `studio_timeline.py` rebuilds every 10 seconds from
`tracks.csv.gz` with the rules of `match_stats.physical`. Every player's last point equals the
whole-match figure; this was checked for all 335 players of the six Studio matches.

## The model overlay

In **Match centre** and **All models**, **Model overlay** draws what the models found on the footage. The
chips beside it choose the groups:

| Chip | Draws |
| --- | --- |
| A Detection | Every box the detector found, and the ball |
| B Pitch & teams | The pitch lines (when the pitch is fitted) and team colours |
| C Identity | Shirt numbers on the boxes and the selected player's name |
| D Events | The player involved in the latest event, highlighted, with the event's name |
| E Speed | The selected player's peak speed |

The line beside the chips says what was drawn in this shot (for example "32 boxes · 16 labels · pitch
lines") or why nothing was: a crowd shot, no pitch fit, or no shirt numbers read.

## Live mode

**Live** in the Studio runs the stages that need only the past on a video as it plays, to watch the
detector, the camera-cut rule, the tracker and the team colours work in real time. The analysis of a
whole half is still the batch pipeline below.

1. Open **Live** in the side bar.
2. Choose **Replay a match** (any analysed match or half, from a start minute, at real time, half or
   double speed) or **Stream or camera** (an `rtsp://`, `rtmp://`, `http(s)://` or `udp://` address, or a
   camera number such as `0`).
3. Press **Start**. The models take about 15 seconds to load, then the annotated picture appears with
   boxes in team colours, the tracker's IDs, the ball and, when the pitch lines are in view, a pitch map.

| Runs live | Left to the analysis afterwards (it needs the whole half) |
| --- | --- |
| YOLO26x detection every second frame (12.5 samples a second), the camera-cut rule, BoT-SORT tracking, torso-colour team groups A and B, pitch fit and map every fourth sample | Shirt numbers and names, the ball path, attack direction, events, statistics, the link between camera shots |

- A YouTube or Twitch link is a web page, not a stream. With the optional packages in
  `requirements-live.txt` (`yt-dlp`, `yt-dlp-ejs`; YouTube also needs Node.js) the app lets yt-dlp fetch
  the stream and decodes it with ffmpeg at up to 720p. Use it only on footage you may analyse.
- When processing falls behind, whole samples are skipped and counted, so the delay does not grow.
- One session runs at a time and uses the GPU: do not run `analyse_matches.py` at the same time.
- Code: `football_profiler/live.py`, `static/studio-live.js`; tests `tests/test_live.py`; speed test
  `scripts/evaluation/measure_live.py`.

Measured on the RTX 3090 (EXPERIMENTS.md, E18): 12.51 samples a second against 12.5 needed, none skipped,
a mean delay of 52 ms over 3 minutes with the pitch map on.

## Pipeline

Detection is the only GPU-heavy stage. Its raw evidence is saved, so every later stage can be re-run with
`--postprocess-only`.

| Stage | What happens | Method / model |
| --- | --- | --- |
| Sampling | 12.5 samples per second from 25 fps video | |
| Detection | Players, goalkeepers, referees and the ball | YOLO26x trained by this project on SoccerNet tracking clips, 1280 px, FP16 |
| Camera cuts | Shot changes reset tracking | HSV-histogram change (Bhattacharyya distance above 0.35) |
| Tracking | Tracklets within each camera shot, joined across short gaps | BoT-SORT with sparse optical-flow camera-motion compensation (`config/botsort_match.yaml`); `match_events.stitch` |
| Pitch calibration | Image-to-pitch homography on every second sample, then outlier rejection, interpolation inside shots and smoothing | No-Bells-Just-Whistles HRNetV2-W48 (57 keypoints), RANSAC fit, white-line support check |
| Teams | Two kit clusters per half; referees by detector class; manual override | Torso CIELAB colour K-means (`kits.py`), `team_overrides.json` |
| Attack direction | The team whose players average further left defends the left goal | Positional rule |
| Ball path | One ball per sample, chosen over the whole half; short gaps (up to 0.8 s) interpolated | Global shortest-path search over ball detections |
| Possession | Touches are ball-velocity changes at a player or sustained close control; touches form spells | Rules, validated on ground truth (below) |
| Events from positions | Passes, carries, take-ons, interceptions, recoveries, clearances, pressures, key passes | Rules on tracking and ball (`match_events.py`) |
| Action spotting | Shots, tackles, blocks, headers, crosses, lofted passes, throw-ins, with the acting team; credited to that team's player at the ball | T-DEED fine-tuned by this project, 8-second clips at 12.5 frames a second (`action_spotting.py`) |
| Thumbnails | Up to 24 per tracklet | Re-cut from stored boxes (`scripts/extract_crops.py`) |
| Identity | Segments grouped into players per team, shirt numbers read, players linked across cuts and named from the line-up | Identity model (CLIP ViT-B/16 fine-tuned by this project), legibility ResNet-34 + PARSeq reader (`identity_model.py`, `jersey.py`, `match_identity.py`) |
| Off-ball movement | High-intensity runs and their type, position relative to team-mates and the opposition lines | Positions only (`match_movement.py`) |
| Statistics | Per identity and per team; percentile profiles against same-position players | `match_stats.py`, `match_profiles.py` |

## Statistics per player

Counts cover what the broadcast showed of each identified player. Rates come on three bases, selectable
in the match view:

- **Per 90 minutes on screen** (the default): counts divided by the player's own identified screen time.
  It does not depend on how much of the player could be identified.
- **Per 90 minutes of team live play**: counts divided by the team's observed live time.
- **Per 100 touches**: the mix of on-ball actions, independent of time and coverage.

Physical measures use only the player's own visible time. Coordinates are normalised so every player
attacks to the right.

| Group | Statistic | Definition |
| --- | --- | --- |
| Position | Heatmap | 20 × 32 grid of visible positions over the 105 × 68 m pitch |
| | Mean position, spread | Mean and standard deviation of x (length) and y (width) |
| | Thirds, lanes, box share | Share of visible time in each third, lane and the opponent penalty area |
| Physical | Distance, distance per minute | Positions smoothed over 1 s, measured over 0.4 s steps; steps above 11 m/s discarded |
| | Top speed | 98th percentile of step speeds (resists single-step spikes) |
| | Speed zones, sprints | Seconds walking (< 7.2 km/h), jogging, running, high speed (19.8–25.2) and sprinting (≥ 25.2); a sprint is ≥ 1 s above 25.2 km/h |
| On the ball | Touches, time on ball | Possession spells and their duration |
| | Passes, completion | Release followed by a teammate's touch (complete) or an opponent's (intercepted), within 4 s in the same view |
| | Progressive / long / forward share | Pass gains ≥ 10 m towards goal / length ≥ 30 m / share of passes going forward |
| | Crosses | Pass from the wide attacking zone into the penalty area, or a cross spotted by the video model |
| | Key passes | Completed pass whose receiver shoots within 5 s |
| | Carries, progressive carries | Ball moved ≥ 2 m during one spell / ≥ 10 m towards goal |
| | Take-ons, dribbles | Take-on: the carrier drives towards goal (≥ 2 m/s) at an opponent within 2 m in front and 1.2 m across. A dribble is a take-on after which his team keeps the ball |
| | Shots | Shot attempts spotted by the video model and credited to the shooter; mean shot distance |
| | Receptions | Completed passes received; progressive, in the final third, in the box, and in behind the last defender |
| | Touches in zones | Touches in the final third and in the opponent penalty area |
| | Final-third and box entries | Completed passes and carries that start outside and end inside the final third or the box |
| | Switches, balls in behind | Completed passes moving the ball ≥ 30 m across; completed forward passes received beyond the last opposing outfielder |
| | Pass mix | Shares of short (< 15 m) and long (≥ 30 m) passes, and of backward and sideways passes |
| | Lofted passes | Spotted by the video model (high pass) and credited to the passer |
| | Turnovers | Passes intercepted by the opponents (the "dispossessed" part counts only the retired tackle rule's events, so it is 0) |
| Defending | Tackles | Successful tackles spotted by the video model, credited to the tackling team's player at the ball |
| | Blocks, headers | Spotted by the video model, credited the same way |
| | Interceptions | Cut out a moving opposing pass (ball ≥ 6 m/s, flight ≥ 3 m) |
| | Recoveries | First touch of the ball after the opponents had it |
| | Clearances | Long release (≥ 20 m) from the own defensive third to the opponents |
| | Pressures | Closed an opposing ball carrier to within 3 m |
| Off the ball | High-intensity runs | ≥ 19.8 km/h for ≥ 1 s; split into runs with and without possession |
| | Runs in behind, runs into the box | In possession, forward runs from level with or behind the last opposing outfielder to beyond him / into the box |
| | Overlaps, underlaps | Forward runs past a team-mate on the ball, outside / inside him |
| | Pressing runs, recovery runs | Out of possession, runs that close the ball carrier to 3 m / run back ≥ 5 m towards the own goal |
| | Height, width, between the lines | Mean position relative to visible team-mates; distance from the centre line; share of possession time between the opposition's defensive and midfield lines |

Statistics from the video model (shots, tackles, blocks, headers, lofted passes, crosses, throw-ins) are
**expected counts**: the sum of the model's probabilities for the actions credited to the player. Only
spots above each class's evaluated threshold appear as events on the maps.

The **percentile profile** (Review players → Stats & maps) shows each statistic as a percentile against
same-position players with at least 10 identified minutes in a half, across all analysed halves (all
outfield players when a group has fewer than 8).

## Shots

Shots come from the action spotter alone. On SoccerNet's shot labels (within 2 s) it found shots at 0.71
precision and 0.70 recall over 13 training and validation halves, and 0.78 / 0.63 on 4 held-out test
halves. Confident spots (score at least 0.575, the F1-optimal threshold, which also calls about as many
shots as were labelled) are counted. The shooter is the acting team's player nearest the ball at that
moment.

A hand-written shot rule and then a gradient-boosted shot classifier came first. The classifier reached
0.41 F1 against the spotter's 0.70 on the same held-out halves and was retired on 8 October 2026
([MODELS.md](MODELS.md)).

## Identity

Players are named in steps ([DETECTION_RESEARCH.md](DETECTION_RESEARCH.md), section 6):

1. **Segments.** Tracklets are joined within a camera view into segments (gap up to 1.2 s, positions
   consistent with running speed).
2. **Appearance.** Each segment's thumbnails go through the identity model: a CLIP ViT-B/16 fine-tuned by
   this project on 6.0 million FOOTPASS thumbnails of 1,485 players plus SN-Jersey-2023. It reads the tens
   and units digits, gives a 256-d appearance embedding trained with team-mates as negatives, and scores
   how likely the player is a goalkeeper.
3. **Grouping.** Segments are grouped per team by appearance, never joining two that were on screen
   together for more than 15 s, and linked across camera cuts by pitch position when a segment starts
   where a team-mate's was heading.
4. **Numbers.** Only thumbnails the legibility classifier finds readable vote on a group's shirt number.
   A group is named when one number has at least 85% of the votes, or 30% with the PARSeq reader agreeing.
5. **Line-up.** When a reviewer has connected the match's line-up and confirmed the kit groups, numbers
   nobody wore are treated as misreads and unnamed groups can take an unused line-up number.
6. **Whole matches.** The two halves are joined; a player named in one half names a clearly matching
   unnamed player in the other.

Unnamed players are real, consistent players (shown as "Team · position · unnamed k"); their statistics
count like anyone else's and one rename names them. Corrections are kept across re-runs.

## Measured accuracy

| Component | Test | Result |
| --- | --- | --- |
| Detection and tracking | 49 SoccerNet tracking test clips, hand labels | HOTA 62.8, MOTA 89.8, IDF1 71.3; ball right in 81.6% of frames (EXPERIMENTS.md E13, E20) |
| Detection on unseen footage | 3 FOOTPASS validation games, 2.0 million player boxes | 94.1% of visible player time detected |
| Camera cuts | SoccerNet camera-change labels, 3 matches | 97% of abrupt cuts and logo wipes, 89% of fades, 1.2% false cuts (E12) |
| Calibration stability | Chelsea v Burnley H1: jitter of fixed image points projected to the pitch | 90th percentile 1.1 m → 0.18 m and 99th 9–18 m → 0.5 m after outlier rejection and smoothing |
| Attack direction | Team positions at SoccerNet kick-off labels, 8 halves with a calibrated kick-off view | 8 of 8 correct |
| Shirt-number reader | SoccerNet Jersey 2023 test split, 1,211 tracklets | 80.3% of tracklets read correctly, including "no number visible" |
| Identity, whole pipeline | 3 FOOTPASS validation games | Right name for 57.6% of visible player time (26.2% on 29 September); about 95% of given names right |
| Action spotter | Held-out FOOTPASS / SoccerNet BAS games | Mean average precision 0.604 / 0.628 (published model 0.478 / 0.606); passes and carries about 0.9, tackles about 0.1 |
| Shots | SoccerNet shot labels, held-out test halves | Precision 0.78, recall 0.63 |
| Pass and carry logic | SoccerTrack v2 match 117092, annotated positions and ball, 1 s tolerance | Passes: precision 0.69/0.66, recall 0.70/0.69 (halves 1/2); per-player pass counts correlate 0.89 with the annotations. Carries: precision 0.62/0.67, recall 0.57/0.55 |
| Crediting to the right player | 3 FOOTPASS validation games | Passes 37.7%, carries 37.7%, shots 22 of 67 (to the right track, named or not: passes 64.7%) |
| Our own labelled clip | 31 actions, Chelsea v Manchester United (docs/GROUP_D_EVENTS.md, C9) | 61% found, 89% of those with the right team, 1 of 17 credited to the right player |
| Throughput | RTX 3090, 720p | 25–30 minutes per half for detection plus 1–2 minutes of CPU stages; live mode keeps up with 12.5 samples a second |

The pass and carry figures test the event logic on annotated positions, not the full chain from video.
Report files are in `D:\CVDL Football Data\PitchProfile\evidence`.

## Limitations

- **Only what the camera shows.** Players off screen get no events or distance. Replays that show the
  pitch from a calibratable angle are analysed like live play, so an action can occasionally count twice.
- **Identities come from shirt numbers and appearance.** About 58% of visible player time is named
  correctly on unseen games; 720p broadcast players are small and often seen from the front or far away.
  Compare players with the per-screen-time and per-touch rates, or the percentile profile, and review
  identities before relying on per-player totals. The naming thresholds were tuned with the earlier
  YOLOv8x detector's tracks and have not been re-tuned for YOLO26x.
- **The ball has no height.** A lofted ball projects onto the pitch where it is not, so aerial passes and
  headers are the least reliable events.
- **Tackles, blocks and crosses from the video model run low**, and tackles are credited to a player
  rarely. Use them to compare players, not as totals. Take-ons are a tracking definition calibrated to
  plausible rates, with no local ground truth.
- **Shots:** the spotter misses about a third of labelled shots.
- **Teams** come from kit colours and can fail when two kits are close; **Assign teams** fixes them by
  hand. Kit groups are anonymous until named.
- Event definitions are video approximations of data-provider definitions and do not reproduce any
  provider's event feed.

## Data and licences

Weights and the calibration code live on the data drive: `D:\CVDL Football Data\PitchProfile\weights` and
`D:\CVDL Football Data\third_party\No-Bells-Just-Whistles`. Their licences differ from this project's:
Ultralytics YOLO is AGPL-3.0, No-Bells-Just-Whistles GPL-2.0, the jersey-number weights CC BY-NC 3.0
(non-commercial) and the action-spotting baseline GPL-3.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Analysed halves are stored as `D:\CVDL Football Data\PitchProfile\data\datasets\sn-<date>-<home>-<away>-h<half>`.
