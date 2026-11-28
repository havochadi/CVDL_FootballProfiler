# Run PitchProfile

The app is in the `PitchProfile` folder. It needs Windows, Python 3.12 or 3.13 and an NVIDIA GPU.

## What is ready

- **Full-match analysis from broadcast video alone.** The pipeline detects and tracks every visible
  player with our retrained YOLO26x detector, calibrates the pitch, splits the kits into teams, finds
  the ball, reads shirt numbers, names players from the match-day line-up and finds their actions with
  the fine-tuned action spotter.
- **Per-player statistics:** heatmap, distance, speeds and sprints, time on the ball, passes, progressive
  and key passes, crosses, carries, take-ons, shots, tackles, interceptions, recoveries, clearances,
  pressures and off-ball runs, as totals, per 90 minutes and as percentiles against the same position.
- **Six analysed matches in the Studio**, re-run end to end with YOLO26x on 22 and 23 November 2026:
  Benfica v Bayer Leverkusen, Chelsea v Manchester United (the demo match), Tottenham v Liverpool,
  Barcelona v Celtic, Dortmund v Wolfsburg and Villarreal v Real Madrid. Each is available as two halves
  and as the whole match. The SoccerNet library on `D:\CVDL Football Data` holds 23 matches at 720p, and
  any of them, or your own footage, can be analysed from **Match library**.
- **Live mode:** the detector, camera-cut rule, tracker, team colours and pitch map on a replay, stream,
  camera or YouTube link at 12.5 samples a second.
- **The review desk** (`/review`) for identity corrections, event review, event maps, percentile
  profiles and the model performance page.
- **Two deployments of the detector:** TorchServe on the local GPU and an in-browser demo on Hugging Face
  (see [PitchProfile/deploy/README.md](PitchProfile/deploy/README.md)).

## What remains

- Name more players: on unseen games about 58% of visible player time gets the right name.
- Find the ball more often; it is the weakest link, and tackles are rarely found.
- Review automatic identities before relying on per-player figures.

[PitchProfile/FULL_MATCH_ANALYSIS.md](PitchProfile/FULL_MATCH_ANALYSIS.md) explains how it works and how
accurate it is, [PitchProfile/README.md](PitchProfile/README.md) has setup and commands,
[PitchProfile/MODELS.md](PitchProfile/MODELS.md) lists every model, and
[PitchProfile/LOCAL_VERIFICATION.md](PitchProfile/LOCAL_VERIFICATION.md) records what was run on this machine.

## Launch

From the `PitchProfile` folder:

```powershell
.\setup.ps1 -Dev
.\.venv\Scripts\python.exe scripts\fetch_football_models.py
.\start.ps1
```

Open **http://127.0.0.1:8000**. Choose a saved match or upload footage of any duration. In
**Match centre**, play the video and select a player on the tactical map to follow their actions. The
five model pages (Detection & tracking, Pitch mapping, Player identity, Events, Statistics) show each
model's benchmark results and its output on the same recording. **Player review desk** opens identity
corrections and event review. Stop the server with Ctrl+C.

Keep a backup of `D:\CVDL Football Data\PitchProfile\data`, especially `annotations.sqlite`, which holds
your corrections.
