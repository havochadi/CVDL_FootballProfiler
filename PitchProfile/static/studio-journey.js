/* The project's measured progress, copied from PitchProfile/EXPERIMENTS.md (section 1 and section 5).
   Every figure is a result recorded there; none is estimated here. The last stage (17 Nov) is the retrained
   YOLOv8x; the YOLO26x that replaced it on 22 Nov detects slightly more and names slightly less (E13, test 3). */
export const journey = {
  stages: ['29 Sept', '1 Oct', '15 Nov', '17 Nov'],
  series: [
    { name: 'Visible player time detected', values: [89.7, 89.7, 89.7, 93.4], colour: '#c2f36b' },
    { name: 'Visible time with the right identity', values: [26.2, 52.3, 52.3, 59.0], colour: '#65b5ff' },
    { name: 'Passes credited to the right track', values: [56.4, 58.5, 59.9, 63.8], colour: '#5fd6c4' },
    { name: 'Passes credited to the right player', values: [17.1, 34.2, 35.4, 40.3], colour: '#ff977c' },
    { name: 'Carries credited to the right player', values: [17.2, 35.1, 36.0, 41.1], colour: '#b69cff' },
  ],
  hota: [
    { name: 'No camera-motion correction', value: 41.7, note: 'ablation', colour: '#ff977c' },
    { name: 'Roboflow baseline', value: 48.4, note: 'starting point', colour: '#7d8a93' },
    { name: 'Best tracker settings', value: 51.3, note: 'not adopted', colour: '#f2b134' },
    { name: 'Retrained YOLOv8x', value: 62.4, note: 'replaced', colour: '#65b5ff' },
    { name: 'Retrained YOLO26x', value: 62.8, note: 'adopted', colour: '#c2f36b' },
  ],
  experiments: [
    { id: 'E1', name: 'Cut detector rule', result: 'Colour histogram found 115 of 133 labelled cuts; a grey-level rule found 19.', verdict: 'adopted' },
    { id: 'E2', name: 'Camera-motion correction', result: 'Optical flow is about twice as fast as ORB; switching it off costs 6.7 HOTA.', verdict: 'adopted' },
    { id: 'E3', name: 'Enlarge or tile the frame for the ball', result: 'Worse than the whole frame at 1280 px.', verdict: 'dropped' },
    { id: 'E4', name: 'Fine-tuned ball-only detector', result: 'Better on its own data (58.8% against 47.2%) but worse end to end: right-player passes 26.2% against 34.2%.', verdict: 'dropped' },
    { id: 'E5', name: 'Review of seven proposed improvements', result: 'Two recommended; the rest were measured or dropped on the recorded evidence.', verdict: 'measured' },
    { id: 'E6', name: 'Ball detector on every frame', result: '+1.1 points of passes to the right player (later superseded by E15).', verdict: 'adopted' },
    { id: 'E7', name: 'Tiles the way Roboflow runs the ball model', result: '48.7% against 48.4% with lower precision.', verdict: 'dropped' },
    { id: 'E8', name: 'Ball-path search costs, 135 settings', result: 'No setting beat the default without losing precision.', verdict: 'dropped' },
    { id: 'E9', name: 'Fine-tuned ball detector as a third source', result: 'No change in passes on FOOTPASS.', verdict: 'dropped' },
    { id: 'E10', name: 'Tracking scored against hand labels', result: 'HOTA 48.4: the detector, not the tracker, was the limit.', verdict: 'measured' },
    { id: 'E11', name: 'Tracker settings, 22 trials', result: 'HOTA up to 51.3 but identities on FOOTPASS did not improve.', verdict: 'dropped' },
    { id: 'E12', name: 'Cut detector against SoccerNet labels', result: '97% of abrupt cuts and logo wipes, 89% of fades, 1.2% false cuts.', verdict: 'measured' },
    { id: 'E13', name: 'Retrain the football detector', result: 'HOTA 48.4 to 62.8 (YOLO26x, now in use) and 62.4 (YOLOv8x); right-player passes 35.4% to 37.7% and 40.3%.', verdict: 'adopted' },
    { id: 'E14', name: 'Newer Ultralytics release', result: 'Same scores for the same detectors, so moving to 8.4 for YOLO26x changes nothing by itself.', verdict: 'measured' },
    { id: 'E15', name: 'Ball-only detector beside the retrained one', result: 'Under one point better, for twice the GPU time.', verdict: 'dropped' },
    { id: 'E16', name: 'Tracking on whole FOOTPASS halves', result: 'HOTA 56.8 per camera shot; segment joining adds 1 HOTA and 2 IDF1.', verdict: 'measured' },
    { id: 'E18', name: 'Running the pipeline live', result: '12.5 of 12.5 samples a second on one RTX 3090, none skipped, 52 ms mean delay.', verdict: 'adopted' },
    { id: 'E19', name: 'Why mean detector confidence fell', result: 'Scores shifted, not quality: retrained boxes fit the labels better (IoU 0.79 to 0.83) and find 14 points more people.', verdict: 'measured' },
    { id: 'E20', name: 'BoT-SORT against other trackers', result: 'BoT-SORT 62.8 HOTA against ByteTrack 50.4; camera-motion cancelling is most of the gap.', verdict: 'measured' },
  ],
};

/* Headline benchmark results of each model group, each measured on data the model did not train on.
   Sources: EXPERIMENTS.md (A), FULL_MATCH_ANALYSIS.md and the model notes (B, C, E), docs/GROUP_D_EVENTS.md (D). */
export const benchmarks = {
  A: [
    ['Tracking quality (HOTA)', '62.8', '48.4 with the Roboflow detectors · 49 SoccerNet clips'],
    ['Identity score (IDF1)', '71.3', '56.0 before retraining'],
    ['Player time detected', '94.1%', '89.7% before · 3 FOOTPASS games'],
    ['Ball found', '81.6%', '51.1% before · 90.4% of reported balls right'],
    ['Cut detector', '97%', 'of abrupt cuts found, 1.2% false'],
  ],
  B: [
    ['Pitch-point jitter', '0.18 m', 'down from 1.1 m (90th percentile)'],
    ['Pitch in view', '60%', 'median of broadcast time, 47 to 70% by half'],
    ['Detected players on the right team', '97%', 'FOOTPASS, earlier detector'],
    ['Attack direction', '8 of 8', 'halves with a checkable kick-off'],
    ['Ball located', '64%', 'of live play, median'],
  ],
  C: [
    ['Shirt numbers read right', '80.3%', '1,211 SoccerNet Jersey tracklets'],
    ['Matched by appearance', '98%', 'of true tracklets, FOOTPASS'],
    ['Names right when given', '94.8%', '3 unseen FOOTPASS games'],
    ['Right identity', '57.6%', 'of visible time · 26.2% on 29 Sept'],
    ['Goalkeepers found', '90%', 'at 99% precision · held-out games'],
  ],
  D: [
    ['Action spotter mAP', '0.628', 'SoccerNet · public model 0.606'],
    ['Action spotter mAP', '0.604', 'FOOTPASS · public model 0.478'],
    ['Pass average precision', '0.93', 'tackles only 0.10'],
    ['Shots', '0.71 / 0.70', 'precision / recall, SoccerNet labels'],
    ['Our own labelled clip', '61%', 'found · 89% of those with the right team'],
  ],
  E: [
    ['Per-player pass counts', 'r = 0.89', 'against the real counts'],
    ['Statistics per player', '90', '56 on the ball, 18 off it, 11 positional, 5 physical'],
    ['Pass precision / recall', '0.69 / 0.70', 'rules on annotated positions'],
    ['Distance rule', '11 m/s', 'steps above this are dropped as errors'],
    ['Sprint rule', '25.2 km/h', 'three steps in a row'],
  ],
};
