/* One ball per sample, chosen over a whole camera shot: a port of match_post.select_ball (dynamic
   programming over the detector's ball candidates; missing frames, restarts and implausible jumps
   cost extra), then short gaps interpolated as in match_post.ball_path. */

const MISSING = 1.0, RESTART = 4.0, EMIT = 0.5;

/* cands: [{s (sample index), x, y (image px), conf}] of one shot -> chosen candidates in time order. */
export function selectBall(cands, sampleHz, frameH) {
  if (!cands.length) return [];
  const c = [...cands].sort((a, b) => a.s - b.s || b.conf - a.conf);
  const n = c.length, gapMax = Math.max(2, Math.round((8 * sampleHz) / 12.5));
  const step = 90 * (12.5 / sampleHz) * (frameH / 720);           // 90 px per 1/12.5 s at 720p, as the pipeline
  const first = c[0].s, last = c[n - 1].s;
  const cost = new Float64Array(n), back = new Int32Array(n).fill(-1);
  let bestRestart = Infinity, bestRestartI = -1, pendingFrom = 0;
  for (let j = 0; j < n; j++) {
    while (pendingFrom < j && c[pendingFrom].s < c[j].s) {
      const v = cost[pendingFrom] - MISSING * c[pendingFrom].s;
      if (v < bestRestart) { bestRestart = v; bestRestartI = pendingFrom; }
      pendingFrom += 1;
    }
    cost[j] = MISSING * (c[j].s - first); back[j] = -1;
    if (bestRestartI >= 0) {
      const r = bestRestart + MISSING * (c[j].s - 1) + RESTART;
      if (r < cost[j]) { cost[j] = r; back[j] = bestRestartI; }
    }
    for (let i = j - 1; i >= 0 && c[i].s >= c[j].s - gapMax; i--) {
      if (c[i].s === c[j].s) continue;
      const gap = c[j].s - c[i].s, dist = Math.hypot(c[i].x - c[j].x, c[i].y - c[j].y);
      if (dist > step * gap + 20) continue;
      const t = cost[i] + MISSING * (gap - 1) + (0.01 * dist) / gap;
      if (t < cost[j]) { cost[j] = t; back[j] = i; }
    }
    cost[j] += -EMIT * Math.log(Math.min(1, Math.max(1e-3, c[j].conf)));
  }
  let end = 0, endCost = Infinity;
  for (let j = 0; j < n; j++) { const v = cost[j] + MISSING * (last - c[j].s); if (v < endCost) { endCost = v; end = j; } }
  if (endCost >= MISSING * (last - first + 1)) return [];
  const path = [];
  for (let k = end; k !== -1; k = back[k]) path.push(c[k]);
  return path.reverse();
}

/* Fill gaps of up to maxGapS between consecutive chosen balls (same shot) by straight lines. */
export function interpolate(path, sampleHz, maxGapS = 0.8) {
  const out = [];
  path.forEach((p, k) => {
    out.push({ ...p, interpolated: false });
    const q = path[k + 1];
    if (!q) return;
    const gap = q.s - p.s;
    if (gap > 1 && gap / sampleHz <= maxGapS) {
      for (let s = p.s + 1; s < q.s; s++) {
        const f = (s - p.s) / gap;
        out.push({ s, x: p.x + f * (q.x - p.x), y: p.y + f * (q.y - p.y), conf: 0, interpolated: true });
      }
    }
  });
  return out;
}
