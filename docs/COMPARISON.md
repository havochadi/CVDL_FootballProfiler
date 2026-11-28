# How PitchProfile compares

This page sets PitchProfile beside the past AAI3001 projects shown in the course briefing and beside the best-known open-source football pipeline, Roboflow's [sports](https://github.com/roboflow/sports) repository (the source of our original detector).

A note on fairness: we know the past projects only from their briefing slides (Week 1, slides 7 to 11). Where a slide does not show something, the table says "not shown" rather than "no". The point of the comparison is the scope of the problem each project takes on, not to mark another team's work.

## Side by side

| | **PitchProfile (ours)** | Football Detection & Segmentation (past AAI3001) | Roboflow `sports`, football demo (open source) | Traffic Vehicle Flow Analysis (past AAI3001) | 3D Printing Failure Detection (past AAI3001) |
| --- | --- | --- | --- | --- | --- |
| Question answered | Who did what, and how well, for every visible player in a full match | Where the players are and which team they are on | Where the players and ball are, which team, on a radar | How many vehicles, which way, how congested | Is this print failing |
| Input | Full 90-minute broadcasts with camera cuts and replays; uploads of any length; live streams and cameras | Broadcast video | Short broadcast clips | LTA traffic-camera images | Printer camera images and video |
| Own data or labels | Own labelled events clip (31 actions); review-desk identity, line-up and team labels; three curated training sets ([OUR_DATA.md](OUR_DATA.md)) | Not shown | Uses Roboflow's published football dataset | Own images from the LTA API, annotated in Roboflow | Own annotated images |
| Detector | YOLO26x, retrained by us on 9,776 curated SoccerNet frames, four classes including the ball | Detector shown, model not named | YOLOv8, trained on Roboflow's dataset | YOLO | YOLOv8 |
| Tracking | BoT-SORT with optical-flow camera-motion cancelling and a camera-cut detector, scored HOTA 62.8 against hand labels | Not shown | ByteTrack | Not applicable | Not applicable |
| Pitch mapping | HRNetV2 pitch keypoints (57 points) and RANSAC homography, smoothed to 0.18 m jitter (90th percentile) | Pitch radar | Pitch keypoint model and homography radar | Not applicable | Depth map shown |
| Teams | Kit-colour clustering per half, with manual override in the app | I-JEPA embeddings, UMAP and K-means | SigLIP embeddings, UMAP and K-means | Not applicable | Not applicable |
| Naming each player | Shirt-number reader (ResNet-34 + PARSeq), our fine-tuned CLIP ViT-B/16 identity model and match-day line-ups; 95% of names right when given | Not shown | No | Not applicable | Not applicable |
| Actions | Fine-tuned T-DEED video action spotter plus possession rules: passes, carries, shots, tackles, blocks, headers, crosses, throw-ins, interceptions and more, each credited to a player | Not shown | No | Vehicle direction | Failure class |
| Statistics | Over 40 per player (distance, sprints, passes, progressive passes, receptions, runs in behind, pressures and others), team comparison, percentile profiles by position | Per-player labels on the video | No | Vehicle counts and congestion level | Failure confidence and notification |
| Measured on held-out ground truth | Yes: 49 SoccerNet clips, 3 FOOTPASS games end to end, SoccerTrack, our own clip; 20 experiments logged, rejected ones included | Not shown | Not reported for the full pipeline | Confidence per box shown | Not shown |
| Real time | 12.5 of 12.5 samples a second on one RTX 3090 (detector, tracker, cuts, teams, pitch map) | Not shown | Offline video processing | Not shown | Live stream page |
| Interface | Studio web app (match centre, match stats, live, five model pages) and a review desk for corrections | Combined video and radar view | Notebook and scripts | Web page with congestion legend | Web app (Flask) |
| Deployment | Local: TorchServe on the GPU (FP16 TorchScript, 21 ms a frame). Cloud: free Hugging Face Space running the INT8 model in the browser | Not shown | Code to run locally | Not shown | Web app at a hosted address |

## What sets PitchProfile apart

### From "where" to "who did what"

The past football project and the Roboflow demo stop at positions and team colours. That is the first third of our pipeline. PitchProfile then names the players, finds their actions and turns them into statistics a coach or scout would recognise: passes, progressive carries, pressures, runs in behind. The step from team-level dots to named players with event counts is the hard part, and it needs three more models (shirt-number reader, identity model, action spotter) plus the logic that joins them.

### Whole matches, camera cuts included

A broadcast cuts camera about every 8 seconds and fills a match with replays and close-ups. We detect those cuts (97% of abrupt cuts found against SoccerNet's labels), restart tracking at each one, and then link players back together across cuts by shirt number and appearance. Demos built on short clips never meet this problem.

### Measured against ground truth

Every headline figure comes from footage the model did not train on, against hand labels: HOTA 62.8 on 49 SoccerNet test clips, 94.1% of player boxes found on three unseen FOOTPASS games, 95% of names right when given, action-spotter mAP 0.604. [EXPERIMENTS.md](../PitchProfile/EXPERIMENTS.md) records 20 experiments, including the ones we rejected and why (a fine-tuned ball detector that was better on its own data and worse end to end, tracker settings that raised HOTA on clips but did not improve identities on whole games).

### Six learned models, three trained by us

The detector, the identity model and the action spotter were all trained or fine-tuned by us. The past projects each centre on one detector.

### Honest about weak points

The own-labels clip shows that crediting an action to the right named player is still weak (1 of 17). The app's Model performance page and the five model pages put these numbers in front of the user.

## Where others are ahead

- The past football project and Roboflow use learned image embeddings (I-JEPA, SigLIP) to separate teams. We use kit-colour clustering per half, which is simpler and fails when two kits are close in colour; the app's **Assign teams** tool is our workaround.
- The cloud version of PitchProfile runs only the detector and the team split. The full pipeline (tracking, names, events, statistics) needs a GPU and the whole half, so it runs locally.
