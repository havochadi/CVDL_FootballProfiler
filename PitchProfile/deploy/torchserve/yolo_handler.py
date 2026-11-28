"""TorchServe handler for the football detector (YOLO26x, FP16 TorchScript, GPU).

Request:  POST /predictions/football_detector with an image (JPEG or PNG bytes) as the body.
          Send the header X-Draw: 1 (or a JSON body {"image": <base64>, "draw": true}) to also get
          the annotated image.
Response: {"detections": [{box, score, class, team}], "summary": {...}, "timing_ms": {...},
           "image": <base64 JPEG, only when draw is asked for>}

The model, its GPU-side pre-processing and NMS are in torch_detector.py and detector_core.py,
packed into the archive as extra files (serve.ps1). About 27 ms a 1080p frame on an RTX 3090.
"""
from __future__ import annotations

import base64
import json
import time

import cv2
import numpy as np
import torch

import detector_core as D
from torch_detector import MODEL_FILE, Detector

from ts.torch_handler.base_handler import BaseHandler


class FootballDetectorHandler(BaseHandler):
    def initialize(self, context):
        props = context.system_properties
        model_dir = props.get('model_dir')
        gpu = props.get('gpu_id')
        device = f'cuda:{gpu}' if torch.cuda.is_available() and gpu is not None else 'cpu'
        self.detector = Detector(f'{model_dir}/{MODEL_FILE}', device)
        self.initialized = True

    def _decode(self, row, flag):
        data = row.get('data') or row.get('body')
        flag = flag.decode() if isinstance(flag, (bytes, bytearray)) else str(flag or '')
        draw = flag.lower() in ('1', 'true', 'yes')
        if isinstance(data, (bytes, bytearray)):
            try:                                   # a JSON body
                payload = json.loads(data)
                data, draw = base64.b64decode(payload['image']), bool(payload.get('draw', draw))
            except (ValueError, KeyError, UnicodeDecodeError):
                pass
        elif isinstance(data, dict):
            data, draw = base64.b64decode(data['image']), bool(data.get('draw', draw))
        elif isinstance(data, str):
            data = base64.b64decode(data)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('The request body is not a JPEG or PNG image')
        return img[:, :, ::-1].copy(), draw

    def handle(self, data, context):
        results = []
        for i, row in enumerate(data):
            t0 = time.perf_counter()
            rgb, draw = self._decode(row, context.get_request_header(i, 'X-Draw') if context else None)
            t1 = time.perf_counter()
            dets = self.detector(rgb)
            t2 = time.perf_counter()
            kit = D.teams(rgb, dets)
            shown = dets[:, 4] >= D.SHOW_CONF
            body = {'detections': D.as_json(dets[shown], [k for k, s in zip(kit, shown) if s]),
                    'summary': D.summary(dets, kit),
                    'timing_ms': {'decode': round(1000 * (t1 - t0), 1), 'detector': round(1000 * (t2 - t1), 1),
                                  'teams': round(1000 * (time.perf_counter() - t2), 1)},
                    'model': 'YOLO26x football detector, FP16 TorchScript, 1280 x 736'}
            if draw:
                ok, jpg = cv2.imencode('.jpg', D.draw(rgb, dets, kit)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
                body['image'] = base64.b64encode(jpg.tobytes()).decode()
            results.append(body)
        return results
