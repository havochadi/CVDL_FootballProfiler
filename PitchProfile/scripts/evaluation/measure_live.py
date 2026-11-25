"""Replay a match through the live API for N seconds and report speed, delay and skipped samples.

Start the app first (run.py). usage: measure_live.py <base url> <seconds> <pitch 0|1>
example: measure_live.py http://127.0.0.1:8000 180 1
"""
import json, sys, time, urllib.request
base, seconds, pitch = sys.argv[1], float(sys.argv[2]), sys.argv[3] == '1'
def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=30))
call('/api/live/stop', {})
call('/api/live/start', {'kind': 'library', 'id': 'sn-20160207-chelsea-manchester-united-h1', 'start_s': 600, 'speed': 1, 'pitch': pitch})
s = call('/api/live/status')
while s['state'] == 'starting':
    time.sleep(1); s = call('/api/live/status')
t0, base_samples, base_drop = time.time(), s['samples'], s['dropped']
lags, rates = [], []
while time.time() - t0 < seconds:
    time.sleep(2); s = call('/api/live/status')
    if s['lag_ms'] is not None: lags.append(s['lag_ms'])
    rates.append(s['samples_per_second'])
elapsed = time.time() - t0
final = call('/api/live/stop', {})
n = final['samples'] - base_samples
print(json.dumps({'pitch': pitch, 'seconds': round(elapsed), 'samples': n, 'samples_per_second': round(n / elapsed, 2),
                  'dropped': final['dropped'] - base_drop, 'lag_ms_mean_of_means': round(sum(lags) / len(lags), 1), 'lag_ms_worst_mean': max(lags),
                  'lag_ms_worst_sample': final['lag_ms_max'], 'cuts': final['camera_cuts'], 'tracks': final['tracks_total']}))
