# CVDL Football Profiler

PitchProfile detection and tracking materials for AAI3001 Computer Vision and Deep Learning, Group A (Hadi). Imported from `GroupA_Hadi_Detection_Tracking.zip` with the original files and relative paths preserved.

The extract covers football-specific YOLOv8x player and ball detection, BoT-SORT tracking, camera-cut detection, and joining short tracks into segments. Supporting calibration, storage, event, and pipeline code is included where supplied.

## Repository contents

| Location | Contents |
| --- | --- |
| [README_GroupA.md](README_GroupA.md) | Original handover guide mapping Group A concepts to code, evaluations, and slides |
| [PitchProfile/football_profiler/](PitchProfile/football_profiler/) | Python detection and tracking package and supporting modules |
| [PitchProfile/config/](PitchProfile/config/) | BoT-SORT configurations |
| [PitchProfile/scripts/](PitchProfile/scripts/) | Model download, data preparation, training, evaluation, and diagnostics scripts |
| [PitchProfile/tests/](PitchProfile/tests/) | Tests supplied with the extract |
| [Documentation/](Documentation/) | Model documentation in Word and the match analysis presentation in PDF |
| [PitchProfileDeck/slides/](PitchProfileDeck/slides/) | Selected HTML slide sources |
| [Model ownership and mastery guide](PitchProfile_Model_Ownership_and_Mastery_Guide.pdf) | Ownership groups, explanations, and presentation preparation |

## Scope and runtime requirements

This is a partial extract of the larger PitchProfile application. The app UI, API, datasets, trained weights, and several modules used by the full pipeline and tests are absent. Installing dependencies alone does not make the complete pipeline or supplied test suite runnable. Missing modules include `features`, `match_identity`, `match_post`, `match_stats`, `soccernet`, and `action_spotting`.

Dependencies are recorded in [PitchProfile/requirements.txt](PitchProfile/requirements.txt), with TrackEval separately pinned in [PitchProfile/requirements-tracking-eval.txt](PitchProfile/requirements-tracking-eval.txt). Processing defaults to an NVIDIA CUDA GPU; CPU processing requires the explicit environment setting `PITCHPROFILE_DEVICE=cpu`.

Model weights are downloaded separately by `PitchProfile/scripts/fetch_football_models.py`. That script also references the omitted `action_spotting` module, so the full download workflow requires the corresponding source from the larger application. Data and model locations can be configured through `PITCHPROFILE_DATA`, `PITCHPROFILE_WEIGHTS`, and `PITCHPROFILE_NBJW`.

The original documentation describes the larger application and historical verification results; some referenced modules, scripts, and assets are outside this extract. Selected HTML slides are source fragments from the larger deck.

## Further reading

- [Model inventory](PitchProfile/MODELS.md)
- [Detection research and evaluation notes](PitchProfile/DETECTION_RESEARCH.md)
- [Full match pipeline documentation](PitchProfile/FULL_MATCH_ANALYSIS.md)
- [Historical verification record](PitchProfile/LOCAL_VERIFICATION.md)
- [Third party notices](PitchProfile/THIRD_PARTY_NOTICES.md)
