"""Pre- and post-processing for the exported football detector, shared by every deployment.

The exported YOLO26x takes a letterboxed RGB image scaled to [0, 1] and returns one array of
shape (1, 4 + 4, N): box centre x, centre y, width, height (input pixels), then the score of each
class (ball, goalkeeper, player, referee). This module turns that into final boxes in the original
image, with the same thresholds the pipeline uses (match_analysis.detection_pass: confidence 0.1,
NMS IoU 0.5), and groups the players into two teams by shirt colour.

It needs only NumPy and OpenCV, so the TorchServe handler and the cloud app share it without
Ultralytics or PyTorch.
"""
from __future__ import annotations

import cv2
import numpy as np

CLASSES = ('ball', 'goalkeeper', 'player', 'referee')
BALL, GOALKEEPER, PLAYER, REFEREE = range(4)
CONF = 0.1          # the pipeline's detection floor
SHOW_CONF = 0.3     # boxes drawn and counted in the demos
IOU = 0.5
MAX_DET = 300
TEAM_COLOURS = {'A': (114, 186, 255), 'B': (255, 154, 126)}   # RGB, as the Studio draws them
ROLE_COLOURS = {GOALKEEPER: (242, 177, 52), REFEREE: (160, 160, 160), BALL: (255, 230, 0)}


def letterbox(rgb, size):
    """Resize keeping the aspect ratio and pad to size (an int for a square, or (height, width))
    with grey 114, as Ultralytics does. The models are exported at a 16:9 shape (1280 x 736,
    960 x 544), so broadcast frames need almost no padding.
    Returns the CHW float32 batch and (scale, left pad, top pad) to map boxes back."""
    th, tw = (size, size) if isinstance(size, int) else size
    h, w = rgb.shape[:2]
    r = min(th / h, tw / w)
    nh, nw = round(h * r), round(w * r)
    canvas = np.full((th, tw, 3), 114, np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    batch = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(batch), (r, left, top)


def postprocess(output, geometry, shape, conf=CONF, iou=IOU):
    """Raw model output -> array of (x1, y1, x2, y2, score, class) in original-image pixels."""
    pred = np.asarray(output, dtype=np.float32)[0].T           # (N, 8)
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    pred, cls, best = pred[keep], cls[keep], best[keep]
    if not len(pred):
        return np.zeros((0, 6), np.float32)
    xy, wh = pred[:, :2], pred[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    # Class-aware NMS, like Ultralytics (offset boxes by class so classes never suppress each other).
    offset = boxes + cls[:, None] * 4096.0
    xywh = np.c_[offset[:, :2], offset[:, 2:] - offset[:, :2]]
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), best.tolist(), conf, iou)
    idx = np.asarray(idx, int).reshape(-1)[:MAX_DET]
    boxes, best, cls = boxes[idx], best[idx], cls[idx]
    r, left, top = geometry
    boxes = (boxes - [left, top, left, top]) / r
    h, w = shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return np.c_[boxes, best, cls].astype(np.float32)


def torso_colour(rgb, box):
    """Median CIELAB colour of the upper body, with grass pixels masked out."""
    x1, y1, x2, y2 = box[:4].astype(int)
    h, w = y2 - y1, x2 - x1
    crop = rgb[y1 + int(.15 * h): y1 + int(.5 * h), x1 + int(.2 * w): x2 - int(.2 * w)]
    if crop.size < 30:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    grass = (hsv[:, 0] > 30) & (hsv[:, 0] < 90) & (hsv[:, 1] > 60)
    lab = lab[~grass] if (~grass).sum() >= 10 else lab
    return np.median(lab, 0)


def teams(rgb, dets, show_conf=SHOW_CONF):
    """Split confident players into two kit groups with K-means on torso colour.
    Returns a list aligned with dets: 'A', 'B' or None (not a player, or too small to tell)."""
    out = [None] * len(dets)
    rows = [i for i, d in enumerate(dets) if int(d[5]) == PLAYER and d[4] >= show_conf]
    colours = [(i, torso_colour(rgb, dets[i])) for i in rows]
    colours = [(i, c) for i, c in colours if c is not None]
    if len(colours) < 4:
        return out
    data = np.stack([c for _, c in colours]).astype(np.float32)
    _, labels, centres = cv2.kmeans(data, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .2),
                                    5, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)
    # Name the larger group A so the colours are stable from one image to the next.
    big = int(np.bincount(labels, minlength=2).argmax())
    for (i, _), l in zip(colours, labels):
        out[i] = 'A' if l == big else 'B'
    return out


def summary(dets, kit, show_conf=SHOW_CONF):
    shown = dets[:, 4] >= show_conf if len(dets) else np.zeros(0, bool)
    c = dets[shown, 5].astype(int) if len(dets) else np.zeros(0, int)
    k = [t for t, s in zip(kit, shown) if s]
    return {'players': int((c == PLAYER).sum()), 'team_a': k.count('A'), 'team_b': k.count('B'),
            'goalkeepers': int((c == GOALKEEPER).sum()), 'referees': int((c == REFEREE).sum()),
            'ball': bool((c == BALL).any())}


def as_json(dets, kit):
    return [{'box': [round(float(v), 1) for v in d[:4]], 'score': round(float(d[4]), 3),
             'class': CLASSES[int(d[5])], 'team': t} for d, t in zip(dets, kit)]


def draw(rgb, dets, kit, show_conf=SHOW_CONF):
    """Boxes in team colours (goalkeepers amber, referees grey, ball yellow)."""
    img = rgb.copy()
    thick = max(2, round(img.shape[1] / 640))
    for d, t in zip(dets, kit):
        if d[4] < show_conf:
            continue
        c = int(d[5])
        colour = TEAM_COLOURS.get(t) if c == PLAYER else ROLE_COLOURS.get(c)
        colour = colour or (230, 230, 230)
        x1, y1, x2, y2 = d[:4].astype(int)
        if c == BALL:
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(6, (x2 - x1)), colour, thick)
            continue
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick)
        label = {GOALKEEPER: 'GK', REFEREE: 'REF'}.get(c, t or '')
        if label:
            cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45 * thick / 2 + .2,
                        colour, max(1, thick - 1), cv2.LINE_AA)
    return img
