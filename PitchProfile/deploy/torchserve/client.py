"""Send images to the local TorchServe football detector and report what came back.

  python deploy/torchserve/client.py frame.jpg [more.jpg ...] [--out annotated/] [--repeat 20]

Prints the counts per image, the server-side detector time and the round-trip time, and saves the
annotated image when --out is given. Uses only the standard library and OpenCV.
"""
from __future__ import annotations

import argparse
import base64
import json
import statistics
import time
import urllib.request
from pathlib import Path

URL = 'http://127.0.0.1:8090/predictions/football_detector'   # serve.ps1 publishes TorchServe's 8080 on 8090


def predict(path, draw=False, url=URL):
    body = Path(path).read_bytes()
    headers = {'Content-Type': 'application/octet-stream'}
    if draw:
        headers['X-Draw'] = '1'
    req = urllib.request.Request(url, data=body, headers=headers)
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        reply = json.loads(r.read())
    return reply, 1000 * (time.perf_counter() - t)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('images', nargs='+')
    p.add_argument('--out', type=Path)
    p.add_argument('--repeat', type=int, default=1, help='requests per image, to measure latency')
    p.add_argument('--url', default=URL)
    a = p.parse_args()
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    trips, served = [], []
    for path in a.images:
        reply, ms = predict(path, draw=bool(a.out), url=a.url)
        for _ in range(a.repeat - 1):
            r, m = predict(path, url=a.url)
            trips.append(m); served.append(r['timing_ms']['detector'])
        print(Path(path).name, json.dumps(reply['summary']), f"detector {reply['timing_ms']['detector']} ms, round trip {ms:.0f} ms")
        if a.out and 'image' in reply:
            (a.out / (Path(path).stem + '_detected.jpg')).write_bytes(base64.b64decode(reply['image']))
    if trips:
        print(f'over {len(trips)} requests: detector median {statistics.median(served):.1f} ms, '
              f'round trip median {statistics.median(trips):.1f} ms')


if __name__ == '__main__':
    main()
