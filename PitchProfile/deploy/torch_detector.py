"""The exported detector (FP16 TorchScript) with GPU-side pre- and post-processing.

Used by the TorchServe handler (torchserve/yolo_handler.py) and by deploy/benchmark.py, so the
benchmark measures exactly what the server runs. Pre-processing (resize and pad) runs on the CPU,
the scaling to [0, 1] and FP16 cast on the GPU, and only the candidates above the confidence floor
are copied back for NMS (detector_core.postprocess).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

import detector_core as D

SIZE = (736, 1280)        # (height, width): 16:9 like the broadcast, as exported
MODEL_FILE = 'yolo26x_1280x736_fp16.torchscript'


class Detector:
    """The TorchScript model with GPU-side pre- and post-processing. Usable without TorchServe."""

    def __init__(self, path, device='cuda', size=SIZE):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.half = self.device.type == 'cuda'
        self.model = torch.jit.load(str(path), map_location=self.device).eval()
        if not self.half:
            self.model = self.model.float()
        self.size = size
        warm = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(3):       # TorchScript optimises the graph over the first calls
            self(warm)

    @torch.no_grad()
    def __call__(self, rgb, conf=D.CONF):
        th, tw = self.size
        h, w = rgb.shape[:2]
        r = min(th / h, tw / w)
        nh, nw = round(h * r), round(w * r)
        top, left = (th - nh) // 2, (tw - nw) // 2
        small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = torch.full((th, tw, 3), 114, dtype=torch.uint8, device=self.device)
        x[top:top + nh, left:left + nw] = torch.from_numpy(small).to(self.device, non_blocking=True)
        x = x.permute(2, 0, 1)[None]
        x = x.half() / 255 if self.half else x.float() / 255
        out = self.model(x)
        out = out[0] if isinstance(out, (list, tuple)) else out
        keep = out[0, 4:].amax(0) >= conf
        raw = out[:, :, keep].float().cpu().numpy()
        return D.postprocess(raw, (r, left, top), rgb.shape, conf=conf)
