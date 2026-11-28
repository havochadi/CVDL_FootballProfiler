# Better player detection and action statistics: research and changes

September 2026. This report covers why the per-player statistics were sparse and hard to tell apart,
what the research literature does about it, what was changed in PitchProfile, and what remains.
All numbers were measured on this project's footage or on annotated ground truth; sources are listed
at the end. Sections 1 to 6 are the record of September and October; parts of section 3 were later
replaced (the shot classifier and the frozen-CLIP re-identification head, retired on 8 October:
[MODELS.md](MODELS.md)). Section 7 covers the November detector work.

## 1. What was wrong, measured

A baseline was taken on the 22 working-set halves (`scripts/diagnose_coverage.py`,
`evidence/coverage_diagnostics.json`, label `baseline`) and against SoccerTrack v2 match 117092,
the one local match where every action of every player is annotated.

| Problem | Evidence |
| --- | --- |
| Detection is **not** the bottleneck | About 14 outfield players are detected per frame |
| Players lose their identity at camera cuts | The broadcast cuts every 3.5 s (median). Within a view tracking is reasonable (66% of detections are in stitched segments of 5 s or more), but across cuts only a readable shirt number links a player |
| Only about a third of player time was attributed to a player | 32% of outfield detections belonged to an identified player |
| Defensive events were almost absent | Median per team per half: 2 tackles and 1 dribble, against 12 tackles in a fully annotated real half; 89% of players had no tackle and 94% no dribble |
| The tackle and block rules were wrong, not only starved of data | On SoccerTrack **ground-truth positions**, rule-based tackles had 0.06–0.14 precision and 0.08–0.12 recall, and blocks 0–0.10, while passes reached 0.66–0.69 precision and 0.69–0.70 recall |

A follow-up test explains the last row. A looser contact detector finds a ball contact by the
annotated player for 33 of 36 tackles and 27 of 38 blocks, but real tackles and blocks (about 1% of
contacts) have the same distances, velocity changes and timings as ordinary contacts. From 2D
positions and a 2D ball, a tackle cannot be told from a touch next to a defender. This matches the
literature (below), so tackles, blocks and headers need a model that looks at the video.

## 2. What the research says

**Action events from tracking data.** Vidal-Codina et al. (MIT Sports Lab and FIFA, 2022) generate
passes, receptions, interceptions, shots and goalkeeper events from player and ball tracking with
rules, reaching 90%+ detection for most categories. They state that tackles, duels and dribbles need
additional streams: ball height, limb tracking, or video.

**Learned ball-action spotting from broadcast video.** SoccerNet runs yearly benchmarks on
broadcast footage. The 2025 Team Ball Action Spotting task has 12 classes: pass, drive, header,
high pass, out, cross, throw-in, shot, block, successful tackle, free kick and goal. Each is tagged
with the team (left or right). The baseline is T-DEED, the 2024 winner (Team-mAP@1 51.7; best
entry 60.0). Its checkpoint is public. Tackles and blocks are the hardest classes for every entry.

**Player-centric action spotting.** SoccerNet 2026 added a task that credits each action to a
player by team and shirt number (FOOTPASS dataset: 54 matches; best macro-F1 58.9). Its baselines
combine a track-aware visual detector (TAAD) with a tactical sequence model (DST). The paper finds
that tactical context lifts precision from 25% to 68%. No pretrained weights are published, and
the videos require the SoccerNet NDA.

**Identity across cuts.** The 2025 Game State Reconstruction winners all combine appearance
re-identification embeddings (OSNet, CLIP-ReIdent, PRTReid) with global tracklet association
(GTA-Link). They read shirt numbers from pose-guided torso crops with PARSeq or with
vision-language models. SoccerNet's own PRTReid weights are public on Zenodo.

**Ball detection.** Dedicated sports-ball detectors (WASB, TrackNet-style heatmaps) and tiled
high-resolution inference (SAHI) raise ball recall. The winning spotters also crop around the ball.

## 3. What was changed

| Change | Result |
| --- | --- |
| **Video action spotter** (`football_profiler/action_spotting.py`, `scripts/spot_actions.py`): the SoccerNet 2025 baseline runs on every half (about 4.5 minutes per half) | Tackles, blocks, headers, crosses, lofted passes, throw-ins and free kicks are now measured. Against SoccerNet labels on the two held-out test matches: throw-ins 0.83 precision / 0.69 recall, ball out of play 0.61 / 0.86, **shots 0.78 / 0.63**. Our shot model managed 0.35 / 0.56, so **spotted shots now replace it** (train+validation halves: 0.71 / 0.70 against 0.36 / 0.47) |
| **Crediting spotted actions to players**: the player of the spotted team nearest the ball at that moment (within 3 m) | Statistics add the spotter's probabilities (**expected counts**). Its scores behave like probabilities on this footage: summed throw-in scores 166 against 171 labelled throw-ins |
| **More thumbnails** (`scripts/extract_crops.py`): up to 24 per tracklet, re-cut from the stored boxes without re-running detection | About 60,000 per half instead of about 15,000 |
| **Appearance re-identification** (then `reid.py`; replaced on 8 October by the identity model's embedding, section 6): frozen CLIP features plus a projection head trained on this project's own shirt-number readings (semi-supervised, no external identity labels) | Hiding the number of a known segment on held-out matches: **72%** correct overall (frozen CLIP 65%, the old role-based rule 43%). Attached segments are about **90%** correct: 17+ thumbnails with a margin of at least 0.02, 9–16 with at least 0.025, never with fewer |
| Identity coverage (all 22 halves) | Detected player-time attributed to a player rose from **32% to 49%**. Appearances with at least 10 identified minutes in a half rose from **100 to 218** |
| **Take-ons** redefined (`match_events._dribbles`): the carrier drives forward at 2 m/s or more at an opponent within 2 m in front; it is successful when his team keeps the ball, as in data-provider definitions | 7–9 attempts per team per half with 43–45% kept, close to real-world rates. The previous rule (opponent ahead, then behind) flipped on about a metre of position noise and found 5% "successes" |
| **Off-ball movement** (`football_profiler/match_movement.py`): high-intensity runs in and out of possession, runs in behind the last defender, runs into the box, overlaps and underlaps, pressing and recovery runs, height relative to team-mates, width, time between the opposition lines | These use positions only, the most reliable evidence, and describe roles such as runners in behind, pressing forwards and overlapping full-backs |
| **More on-ball statistics** (`match_stats.py`): receptions (progressive, in the box, in behind), touches in the final third and box, passes and carries into the final third and box, switches, balls played in behind, turnovers, pass length and direction mix | 90 statistics per player instead of 39 (56 on the ball, 18 off-ball movement, 5 physical, 11 positional) |
| **Percentile profiles** (`match_profiles.py`, *Stats & maps*): every statistic as a percentile against players in the same position group | Players are compared with peers instead of raw counts |
| Rates per 90 minutes of **identified** screen time and per 100 touches | Players identified for longer are not favoured |

### Before and after, all 22 working-set halves

`evidence/coverage_diagnostics.json`, snapshots `baseline` and `improved`. Medians per team per half.
Spotter statistics are expected counts; the reference is the fully annotated SoccerTrack v2 match.

| | Before | After | Real match (reference) |
| --- | --- | --- | --- |
| Detected player-time attributed to a player | 32% | **49%** | — |
| Player appearances with ≥ 10 identified minutes | 100 | **218** | — |
| Take-on attempts / successful | — / 1 | **7 / 3** | — |
| Tackles | 2 (rules, precision 0.06–0.14) | 1.5 (video model) | 12 |
| Blocks | — | 3.2 | 12 |
| Headers | — | 3.2 | — |
| Crosses | — | 3.8 | 12 |
| Lofted passes | — | 6.9 | 29 |
| Shots | 7 (precision 0.35) | **5 (precision 0.78)** | 6 |
| Players with no tackle | 89% | 54% | — |
| Players with no dribble | 94% | 78% | — |

**Tackles, blocks and crosses are still far below real rates.** The spotter reports about one tackle
for every eight in a fully annotated match. Its spots are credited to the team it predicts and that
team's player nearest the ball. Whether those players are right cannot be checked on this footage:
no local labels name the player for these actions. Use these statistics to compare players, not as
totals. Fine-tuning the spotter (section 4) is the way to raise them.

## 4. What remains, in order of expected value (updated 1 October)

1. **Better ball detection.** A quarter of the passes and carries the spotter finds cannot be given
   to a player, mostly because no ball was found at that moment (section 6). On SoccerNet tracking
   clips at 720p the pipeline found the ball in 44% of frames where it is visible (62% of its balls
   right), and never when it is under 10 pixels. *Update, November:* a ball detector fine-tuned on
   those clips was measured and not adopted; the pipeline's one detector was retrained instead and
   finds the ball in 78.1% of frames (section 7, [EXPERIMENTS.md](EXPERIMENTS.md) E4 and E13 to E15).
2. **Naming the rest in the review screen.** About a third of visible player time is in
   consistent unnamed players; the Name players panel names them in one step each.
3. **Estimating off-screen positions** (Continuous tracking from broadcast data, 2023) to fill in
   physical statistics while a player is off camera.
4. **Tackles.** Neither available signal finds them (section 6); they need many more labelled
   tackles than exist (about 230 across FOOTPASS and BAS) or a model of the two players' contact.

Done since the first version of this list: appearance-based grouping across camera cuts, legible-
thumbnail number reading and a retrain on all 48 FOOTPASS training games (section 6), goalkeeper
selection, whole matches, and the spotter fine-tune (section 5).

## 5. Measured on labelled video (29 September)

With the SoccerNet NDA data the spotter can be measured on games it never saw, not only against
match-level annotations. `scripts/evaluate_spotter_labelled.py`; reports in `evidence/action_spotter_*.json`.

**Published spotter, two held-out SoccerNet Ball Action Spotting test games** (3,980 labelled
actions; best threshold per class; a spot counts within 1 s):

| Action | Precision | Recall | Right team | Summed scores vs labels |
| --- | --- | --- | --- | --- |
| Pass | 0.87 | 0.87 | 90% | 1,634 / 1,721 |
| Drive (carry) | 0.85 | 0.83 | 90% | 1,416 / 1,449 |
| High pass | 0.83 | 0.81 | 97% | 180 / 181 |
| Throw-in | 0.96 | 0.74 | 81% | 81 / 95 |
| Cross | 0.82 | 0.60 | 97% | 51 / 60 |
| Header | 0.68 | 0.69 | 77% | 146 / 182 |
| Shot | 0.63 | 0.66 | 100% | 47 / 44 |
| Block | 0.28 | 0.40 | 48% | 29 / 67 |
| Successful tackle | 0.09 | 0.14 | 50% | 12 / 28 |

Passes, carries, lofted passes, throw-ins, crosses and shots are reliable, and their summed scores
match the true counts, which is what the statistics add up. **Tackles and blocks from the published
model are close to noise**, and its team for them is a coin flip. It was trained on 34 tackles and
128 blocks.

**Findings that change how the data must be read**

- **FOOTPASS class ids.** The dataset page lists classes 4–6 as Shot, Header, Throw-in. On the
  validation games, class 4 coincides with the spotter's throw-ins (66%), 5 with its shots (70%)
  and 6 with its headers: the ids are Throw-in, Shot, Header (`scripts/pack_spotter_frames.py`).
- **Team side.** On this project's 22 analysed halves the spotter's side matched the team in
  possession for 96% of confident passes and carries, so the pipeline's "left = team defending
  the left goal" is right. In FOOTPASS that team has `left_to_right = 0` (its goalkeeper stands
  at x ≈ 0.1).
- **Who is credited with a tackle or block.** In both labelled datasets the tackler's or
  blocker's team is the other team from the last touch before it (99–100%). Taking the side
  opposite the last confident on-ball spot gave blocks the right team **81%** (BAS test) and
  **91%** (FOOTPASS) of the time, against 48% and 31% from the spotter's own output, so the
  pipeline now does that (`action_spotting.WON_BALL_SIDE`). Before this, a tackle credited to the
  wrong team went to the nearest player of the team that had the ball, often the player tackled.
- **1080p.** Only 3 of the 11 working-set games (Chelsea v Burnley, Dortmund v Wolfsburg,
  Villarreal v Real Madrid) have 1920×1080 broadcasts; the other "HQ" files are 1280×720. Rather
  than re-running detection, player thumbnails are re-cut from the 1080p frames for those halves
  (`scripts/extract_crops.py --hq`; median thumbnail height 69 → 104 px). SoccerNet's `video.ini`
  gives where each half starts in the broadcast in whole seconds, and for Villarreal v Real Madrid
  it was 0.6–0.8 s late; in one HQ file OpenCV's seek (which follows timestamps) also landed 7
  frames away from the counted frames, which shifted every thumbnail of Chelsea v Burnley's second
  half by 0.28 s (moving players fell outside their boxes). The start is therefore measured on
  the pictures with frames counted from the start of the file, the file is read without seeking,
  and the finished thumbnails are compared with their 720p versions (median correlation must be
  at least 0.8, else the 720p ones are kept).
- **Linking unnumbered segments** (`scripts/evaluate_linking.py`, `evidence/identity_linking.json`;
  8 held-out halves, known numbers hidden in 5 folds). Today's rule attaches hidden segments with
  91% accuracy and covers 26% of genuinely unnumbered player time. A GTA-style connector that
  first clusters unnumbered segments by appearance was **6–13% accurate**: team-mates in the same
  kit look alike to the appearance features, so clusters chain different players. Repeating the
  rule with updated player prototypes covers 44% but at 83% accuracy; with a stricter margin that
  keeps 90% it adds only 1 point. The rule is unchanged. More identified time has to come from
  reading more shirt numbers (sharper thumbnails, better torso crops), not from linking.

**Fine-tuning** (`scripts/finetune_action_spotter.py`, `evidence/action_spotter_finetune.json`):
3,000 steps (about 3 hours on one RTX 3090) from the published checkpoint on 5 BAS games and the
48 FOOTPASS training games (about 200 tackles and 1,150 blocks; games joined as they were packed),
FOOTPASS classes as partial labels, tackles and blocks weighted and over-sampled. The early
full-resolution backbone stages (16k of 3.2M backbone parameters) are frozen to fit 24 GB.
Held-out class loss on FOOTPASS validation clips fell from 3.39 to 1.80.

Average precision on games it never saw (published → fine-tuned):

| Action | BAS test (2 games) | FOOTPASS validation (3 games) |
| --- | --- | --- |
| Pass | 0.92 → 0.93 | 0.73 → **0.91** |
| Drive | 0.86 → 0.90 | 0.70 → **0.89** |
| Header | 0.64 → **0.76** | 0.33 → **0.64** |
| Cross | 0.66 → 0.69 | 0.53 → **0.70** |
| Throw-in | 0.86 → 0.86 | 0.73 → 0.78 |
| Shot | 0.62 → 0.66 | 0.58 → 0.51 |
| Block | 0.18 → **0.34** | 0.20 → **0.35** |
| Successful tackle | 0.02 → 0.10 | 0.01 → 0.06 |
| Mean (all classes) | 0.61 → 0.63 | 0.48 → **0.60** |

Blocks' summed scores now match the labelled count on BAS (72 against 67; 132 against 78 on
FOOTPASS). **Tackles remain weak**: best precision 0.11–0.23 at recall 0.25–0.31. The team of a
block from the previous-touch rule was right 78% (BAS) and 97% (FOOTPASS) of the time against
65% and 78% from the fine-tuned model's own output, so the rule stays; for tackles the two are
within the noise of 15 matched tackles. Free kicks are over-predicted against BAS labels (40
against 2), but BAS labels very few free kicks; SoccerNet's own free-kick labels on this project's
halves are the fair check (`scripts/evaluate_action_spotter.py`).

**On this project's 22 halves, against SoccerNet's own labels** (`evidence/action_spotter_labels_v2_*.json`;
4 held-out test halves): shots 0.72/0.67 → 0.68/0.74 precision/recall and summed scores 411 → 261
against 275 labelled shots (the published model counted 1.5 times too many); throw-ins 0.80/0.71 →
0.86/0.66; goals 0.23/0.42 → 0.39/0.58. Free kicks were poor with both models (recall 4–20%) and the
fine-tune sums to 2.8 times their number, so free kicks are no longer counted.

**Effect on the statistics** (`evidence/coverage_diagnostics.json`, snapshot `finetuned`; medians
per team per half; reference = the fully annotated SoccerTrack v2 match):

| | Before (published spotter) | Now (fine-tuned) | Reference |
| --- | --- | --- | --- |
| Blocks | 3.2 | **11.8** | 12.2 |
| Shots | 5.0 | **6.0** | 6.2 |
| Lofted passes | 6.9 | **14.4** | 29 |
| Headers | 3.2 | **14.0** | 1.75 (BAS test games: about 22) |
| Throw-ins | 8.2 | 10.1 | — |
| Tackles | 1.5 | 2.2 | 12 (successful tackles in BAS test games: about 3.5) |
| Crosses | 3.8 | 3.7 | 11.8 |
| Players with no block / no tackle | 70% / 55% | **19% / 45%** | — |
| Detected player-time attributed to a player | 49.1% | 49.8% | — |

The identity gain comes from the 1080p thumbnails of Dortmund v Wolfsburg (43.1 → 43.8% and
48.0 → 49.4% per half) and Villarreal v Real Madrid (56.1 → 59.2% and 55.4 → 56.4%). On Chelsea v
Burnley, an interlaced 2015 broadcast, 1080p thumbnails read fewer shirt numbers (identified share
54.9 → 50.2% and 56.7 → 53.1%), so that game keeps its 720p thumbnails.

## 6. Who is who, measured against true identities (30 September)

FOOTPASS gives every player's true box and shirt number in every frame, so identity can be
scored directly. The three held-out validation games (6 halves, 2.0 million true player-frames)
are run through the whole pipeline (`scripts/analyse_footpass.py`) and scored by
`scripts/evaluate_identity_footpass.py` (boxes matched at IoU ≥ 0.5; reports in
`evidence/identity_footpass_*.json`). SoccerNet tracking clips (49 clips of 30 s,
`scripts/simulate_identity_sn_tracking.py`) check the same steps on SoccerNet footage.

**Where the time went** (29 September, before these changes): 89.7% of visible player time was
detected, 53.1% was given an identity, and that identity was right only 49.2% of the time, so
26.2% of visible player time had the right player. Goalkeepers were found 45% of the time.

**What was wrong, found step by step**

1. **The identity model.** A CLIP ViT-B/16 was fine-tuned on FOOTPASS training crops (19 games,
   2.25 million crops, true identities) plus SN-Jersey-2023 (`scripts/train_identity_models.py`,
   `football_profiler/identity_model.py`). It reads the tens and units digits, gives a 256-d
   appearance embedding (supervised-contrastive, teammates as negatives) and a goalkeeper
   probability. Within a half its embedding separates teammates almost perfectly (segment pairs:
   AUC 0.995; the closest teammates' similarity is about 0.86 at the 99th percentile, the same
   player's about 0.96), and it finds goalkeepers 94% of the time.
2. **Grouping, not appearance, split players.** Segments are grouped per team by appearance
   (`match_identity.resolve_clusters`), never joining two that were on screen together. A player's
   main group held only 63% of his time. 94% of the split-off time was blocked by that rule: a
   segment the tracker carried onto another player for a while overlaps that player's own
   segments. Tolerating up to 15 s of shared screen time raised the main group's share to 89%
   with purity unchanged (94%); with no limit purity fell to 84%.
3. **Linking by pitch position.** Pitch coordinates carry across camera cuts, so a segment that
   starts where a teammate's segment was heading is linked to it (within 5 s; 3 m plus 2 m per
   second of gap; appearance must not contradict). Such links are 91–95% right. They add little
   on their own but reduce wrong names (2.2% → 1.4% of player time).
4. **Reading the number from legible thumbnails only.** The identity model's number heads were
   trained on every thumbnail of a player, shirt visible or not, so turned or blurred thumbnails
   still produce a guessed number, and summed over a group the guesses drown the few legible
   views. Only a quarter of thumbnails are legible (the legibility classifier of
   `football_profiler/jersey.py`). Letting only those vote (certainty-weighted) picked the right
   number for 76% of grouped time against 54% (97–98% on two of the three games). The legacy
   reader (legibility classifier + PARSeq) was right 44% of the time when the two disagreed and
   drops or swaps digits on some kits (18 → 8, 81 → 8, 11 → 10).
5. **Retraining the number heads on legible thumbnails only.** The identity model was retrained
   with number labels kept only on the 28% of training thumbnails the legibility classifier finds
   readable (appearance and goalkeeper heads still learn from all;
   `train_identity_models.py --legible-only --jersey`, 6,000 steps, about 40 minutes). The legible
   vote is now right for 88% of grouped time (74% before); on the hardest validation game 73%
   (42–53% before). The previous weights are kept as `model_v2_all_crops.pt`.
6. **Naming rule.** A group is named when its legible votes give one number at least 85% of the
   votes, or at least 30% with the legacy reader agreeing (`match_identity.NAMING = 'votes'`),
   after small groups have joined and groups have been merged to team size, so the name is read
   from all of a merged player's thumbnails (`NAME_AFTER_MERGE`).

**Result on the held-out FOOTPASS games** (whole pipeline, 30 September):

| | 29 Sept | 30 Sept |
| --- | --- | --- |
| Visible player time with the right identity | 26.2% | **49.8%** |
| Identity right when one is given | 49.2% | **94.9%** |
| Goalkeepers identified | 45% | **89%** |
| Visible time in consistent unnamed players (90% pure) | 0% | 34.4% |
| Visible time in no player at all (detected) | 36.6% | 2.8% |
| Passes credited to the right named player | 17.1% | **31.6%** |
| Carries credited to the right named player | 17.2% | **32.1%** |
| Headers credited to the right track | 0.6% | 14.8% |

In other words, of all visible player time 52% now belongs to a named player or goalkeeper (95%
of it to the right one), 34% to a consistent unnamed player, 3% is detected but in no player and
10% is not detected.

Unnamed players are real, consistent players (`<team>-X<k>`, shown as "Team · position ·
unnamed k"); their statistics accumulate like anyone else's and one rename in the review screen
names them. On SoccerNet tracking clips the same steps name 71.8% of player time right and 6.8%
wrong (the previous consensus rule with the old weights: 49.0% / 3.7%).

**On this project's 22 SoccerNet halves** (no true identities; `evidence/coverage_diagnostics.json`,
snapshot `identity_v3` against `finetuned`): detected outfield time in a player (named or
consistent unnamed) rose from 49.8% to 87.5%; named players hold a median 59% of tracked player
time (18–75% per half), with 21 named players per half. Striped kits are read worst (Inter v
Juventus 26–27%, Paris SG v Toulouse 19–26%, Real Madrid v Athletic 34–42%), as on FOOTPASS.
With the spotter's passes and carries now filled in, a team makes a median 249 passes and 175
carries per half (168 and 85 before), and far fewer players end a half without a header (46% →
18%), interception (24% → 16%) or block (19% → 13%).

**Goalkeepers on other kits.** On this project's SoccerNet halves the identity model's goalkeeper
output called most players of Villarreal's and Barcelona's yellow kits goalkeepers (median player
0.9, against about 0 for other teams), which merged half of those players into "the goalkeeper".
Its calls are now ignored for a team whose typical player scores above 0.3 or whose calls cover
over 15% of its detections, and a called goalkeeper must stay within 16.5 m of a goal line
(`match_pipeline.override_keepers`). On FOOTPASS this costs 3 points of goalkeepers found.

**Goalkeeper = one person, in one place (1 October).** Every goalkeeper-role segment of a team
used to join "the goalkeeper", so referees, other players and background detections did too; on
the worst halves a second "goalkeeper" box of the same team was on screen for over 5 minutes of a
half and the highlighted box jumped. Now a segment joins only if it looks like the team's keeper
(similarity at least 0.5 to his most confident, longest segments) and is not on screen with him
elsewhere on the pitch for more than a second; a second box on the keeper himself (same place:
the detector sometimes reports him as goalkeeper and as player) stays his, and segments without
thumbnails join no player (`match_identity.select_keeper`). Time with two goalkeeper boxes of one
team more than 5 m apart fell to 0–26 s per team-half; on FOOTPASS the keeper is found for 85.6%
of his time (88.5% before) at 99.4% purity.

**Number reader retrained on all 48 FOOTPASS training games (1 October).** With the other 29
training games unpacked (6.0 million thumbnails of 1,485 players; 10,000 steps, legible thumbnails only), the right
name went from 48.9% to 53.0% of player time on FOOTPASS validation (wrong 2.9% → 3.0%) and from
71.8% to 75.7% on SoccerNet tracking clips (wrong 6.8% → 6.5%). Adopted; the 19-game weights are
kept as `model_legible19.pt`.

**Whole matches (1 October).** Both halves of a match form one dataset (`match_merge`, built by
`scripts/build_whole_matches.py`): the two half videos joined without re-encoding, second-half
times shifted, kit groups matched by colour, the second half mirrored so each team attacks one
way, and statistics recomputed over the match. Named players and goalkeepers are one player when
team and number agree; an unnamed second-half player is `<team>-Y<k>` until a reviewer names him
or confirms him as someone ("same person as"), which is written to the half he comes from so it
survives re-analysis. Ratings follow players through renames and re-analysis, and ratings given
on a half are carried into its whole match (the latest wins).

**Names carried across halves (1 October).** In a whole match an unnamed player takes the name of
a player named in the other half when their appearance is clearly the same (similarity at least
0.9, 0.05 clear of the runner-up, never on screen with that player's own segments of his half;
`match_merge.carry_names`). Measured on the FOOTPASS validation games (each game's two halves):
+7.6% of visible player time named right, +1.2% wrong.

**The match line-up, when the reviewer supplies it (1 October).** With the user's approval, the
shirt numbers that played (from the app's match centre) check the naming, but only for a match
whose line-ups the reviewer connected and whose kit groups they confirmed. A number nobody in the
line-up wore is a misreading; an unnamed group whose legible votes, restricted to line-up numbers
not yet taken, give one number at least 90% of them (and at least 20% of all its votes) is named
with it (`match_identity._apply_roster`). On the FOOTPASS validation halves, with each team's true
outfield squad as the line-up: right names 53.0% → 64.2% of visible player time, wrong 3.0% →
2.7%. Without the 20% guard wrong names rose to 5.1%.

**Tackles, measured again (1 October).** On the 26 labelled tackles of the FOOTPASS validation
halves: the tracking rule (possession changing team within 0.6 s with the two players within
2.2 m) found none of them (40 candidates); the spotter at its best threshold 27% at 8% precision;
the two combined, none. A spotter fine-tune weighted towards tackles and blocks did not help
either (tackle average precision 0.06 → 0.08 on FOOTPASS, 0.10 → 0.09 on BAS; crosses and headers
worse) and was not adopted. Tackle counts remain rough expected counts.

**What limits it now**

- **Reading digits on hard kits.** Before retraining, one validation game (red-and-black stripes;
  thin, pale numbers on white) kept 70% of its player time unnamed although those groups had over
  100 legible thumbnails each: the digits were misread, not unseen. Retraining on legible
  thumbnails raised its reading to 73%, and the 48-game retrain lifted names further (above).
  Striped kits are still read worst on this project's matches.
- **Crediting actions to the player on the ball.** Even with perfect identities, 59% of labelled
  passes land on the right player's track. Rule-based passes are credited correctly 86% of the
  time; passes the spotter adds, 35%. A quarter of spotted passes and carries have no player:
  no ball found near that moment (38%), a ball found outside every box of that team (36%), or no
  player of that team on screen (22%). Wider search windows, looser boxes and falling back on the
  player in possession gained 1–3 points each at a similar loss of precision, so they were not
  adopted; better ball detection is the lever.
- **Detection.** 10% of visible player time is never detected; boxes over 150 px (close-ups) are
  detected only 64% of the time.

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
(`weights\detector_v3\yolov8x_football\weights\best.pt`, `football_models.PREVIOUS_PLAYER_WEIGHTS`) was
the pipeline's only detector: the detection pass stores its people and its own ball candidates
and runs no ball-only detector. Roboflow's football detector remains as what the detector is
trained from (`football_models.ROBOFLOW_PLAYER_WEIGHTS`). **Update, 22 November:** the pipeline now runs the
YOLO26x (`weights\detector_v3\yolo26x\weights\best.pt`, `football_models.PLAYER_WEIGHTS`, Ultralytics 8.4.214): it
leads 18 of the 24 measurements above, by under a point in most, while the YOLOv8x credits more passes to the right
player (EXPERIMENTS.md E13). Nothing was run again for the switch. Halves analysed before this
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

- SoccerNet 2025 Challenges Results — https://arxiv.org/abs/2508.19182
- SoccerNet 2026 Challenges Results — https://arxiv.org/abs/2607.07320
- SoccerNet Team Ball Action Spotting devkit and baseline — https://github.com/SoccerNet/sn-teamspotting
- T-DEED (Xarles et al., CVsports 2024) — https://github.com/arturxe2/T-DEED
- FOOTPASS (Ochin et al.) — https://arxiv.org/abs/2511.16183, https://github.com/JeremieOchin/FOOTPASS
- Entity-aware sequence transduction for player-centric ball action spotting — https://arxiv.org/abs/2608.01696
- Vidal-Codina et al., Automatic event detection in football using tracking data — https://arxiv.org/abs/2202.00804
- From Broadcast to Minimap (SoccerNet GSR) — https://arxiv.org/abs/2504.06357
- SoccerNet Game State Reconstruction baseline and PRTReid — https://github.com/SoccerNet/sn-gamestate
- GTA: Global Tracklet Association — https://arxiv.org/abs/2411.08216
- CLIP-ReIdent — https://arxiv.org/abs/2303.11855
- WASB sports ball detection — https://arxiv.org/abs/2311.05237
- Continuous football player tracking from discrete broadcast data — https://arxiv.org/abs/2311.14642
