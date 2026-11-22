# CVDL Football Profiler (PitchProfile)

Turns football broadcast video into player statistics. The app tracks every visible player in a
half or a whole match, works out who each player is, finds the actions (passes, shots, tackles,
headers and more) and gives each player a heatmap, distance, speeds, event counts and a
percentile profile against players in the same position. Everything runs locally on an NVIDIA GPU.

```
PitchProfile/       the app: server, video pipeline, models' code, scripts, tests, documents
PitchProfileDeck/   sources for the presentation's introduction (the team deck is a PowerPoint, branch team-deck)
```

## Run it

Windows, Python 3.12 or 3.13, an NVIDIA GPU. From `PitchProfile/`:

```powershell
.\setup.ps1 -Dev
.\.venv\Scripts\python.exe scripts\fetch_football_models.py
.\start.ps1
```

Open http://127.0.0.1:8000. [PitchProfile/README.md](PitchProfile/README.md) has the full setup,
where the data and weights live, and how to analyse matches. Tests: `.\.venv\Scripts\python.exe -m pytest`.

## How the parts fit together

A half of video goes through these stages in order (`football_profiler/match_pipeline.py` runs
them; detection is the only slow GPU stage and every later stage can be re-run on its saved output):

| Stage | What it does | Code | Owner |
| --- | --- | --- | --- |
| 1. Detect and track | Players, goalkeepers, referees and the ball in every sampled frame; tracklets within each camera shot; camera cuts | `match_analysis.py`, `football_models.py`, `config/botsort_match.yaml` | Hadi (Group A) |
| 2. Map to the pitch | Pitch keypoints, camera calibration, positions in metres, teams from kit colours, ball path | `fieldcal.py`, `kits.py`, `match_post.py` | Fazil (Group B) |
| 3. Join and name | Joins tracklets into player segments within a camera shot, then links segments across cuts by shirt number and appearance and to the match-day line-up | `match_events.stitch`, `match_identity.py`, `identity_model.py`, `jersey.py`, `match_context.py` | Hadi (joining), Aamir (Group C, identity) |
| 4. Find actions | Passes, carries, shots, tackles and the rest, credited to a player: hand-written rules over positions plus the action-spotting model | `match_events.py`, `action_spotting.py`, `spotter_data.py` | Hasif (Group D) |
| 5. Statistics | Per-player and per-team statistics, off-ball movement, position-group percentile profiles | `match_stats.py`, `match_movement.py`, `match_profiles.py` | Danish |

The match studio at `/` accepts video uploads of any duration and opens pre-run fixtures.
Replay footage, select players on the tactical map and inspect their actions against the video clock.
Each ownership group has a model view. Performance figures are scoped to the selected recording.
The player review and correction desk is at `/review`.

The app around them (server, API, importers, storage, taxonomy, the scouting-room UI) is shared:
`football_profiler/app.py`, `match_api.py`, `storage.py`, `static/`. Two pages show the models at
work in the app: a live model view under the match video (`event_live.py`, `identity_live.js`,
`event_live.js`) and a model performance page (`model_performance.py`, `model_performance.js`).

## Where each person's notes are

| Part | Notes |
| --- | --- |
| Detection and tracking | [PitchProfile/docs/GROUP_A_DETECTION_TRACKING.md](PitchProfile/docs/GROUP_A_DETECTION_TRACKING.md), [PitchProfile/EXPERIMENTS.md](PitchProfile/EXPERIMENTS.md) |
| Events and action spotting | [PitchProfile/docs/GROUP_D_EVENTS.md](PitchProfile/docs/GROUP_D_EVENTS.md) |
| Whole pipeline | [PitchProfile/FULL_MATCH_ANALYSIS.md](PitchProfile/FULL_MATCH_ANALYSIS.md), [PitchProfile/DETECTION_RESEARCH.md](PitchProfile/DETECTION_RESEARCH.md) |
| Every model and its licence | [PitchProfile/MODELS.md](PitchProfile/MODELS.md), [PitchProfile/THIRD_PARTY_NOTICES.md](PitchProfile/THIRD_PARTY_NOTICES.md) |
| What was run and measured on the project machine | [PitchProfile/LOCAL_VERIFICATION.md](PitchProfile/LOCAL_VERIFICATION.md) |

Weights, match videos and analysis results are not in the repository; they live on the data drive
(`PitchProfile/README.md`).
