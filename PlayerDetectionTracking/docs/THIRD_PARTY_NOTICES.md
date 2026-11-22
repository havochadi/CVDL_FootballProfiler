# Third-party notices

## SoccerNet

Revision: `26e8e46f8258e306fdbf019540e1eda4221a863d`. Official split metadata and dataset format integration.

MIT License

Copyright (c) 2023 SoccerNet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## football-player-tracking

Revision: `d25079981c9a063be8e5bf32933a3bee864a7e1e`. Adapted BoT-SORT configuration and torso sampling approach; remaining analytics are implemented locally.

MIT License

Copyright (c) 2026 Shaurya

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


The MIT licences cover repository code and metadata. Match videos retain their SoccerNet dataset access terms. Existing Ultralytics usage and its licence remain applicable.

## The detector's weights (downloaded, not bundled)

`scripts/fetch_football_models.py` downloads these to the data drive and verifies SHA-256.
None of their code or weights is copied into this repository.

| Component | Source and revision | Licence | Use here |
| --- | --- | --- | --- |
| YOLO26x (COCO weights, `yolo26x.pt`) | [Ultralytics](https://github.com/ultralytics/ultralytics), Ultralytics 8.4.214 (`requirements.txt`) | AGPL-3.0 | The starting weights of the football detector this project trained; that detector runs on every sampled frame |
| Football player/goalkeeper/referee/ball detector (YOLOv8x) | [roboflow/sports](https://github.com/roboflow/sports) `examples/soccer/setup.sh` weights | Repository MIT; YOLOv8 models are Ultralytics AGPL-3.0 | The starting weights of the YOLOv8x this project trained and used until 22 November 2026 |
| TrackEval | [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) commit `12c8791b303e0a0b50f753af204249e622d0281a` (`requirements-tracking-eval.txt`) | MIT | HOTA, CLEAR and Identity scores of the tracking tests |

SoccerNet's datasets keep their own access terms. Their labels are used to train the detector and
to measure accuracy; they are never an input when footage is analysed.
