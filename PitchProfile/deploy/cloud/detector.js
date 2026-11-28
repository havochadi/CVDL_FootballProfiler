/* The football detector's pre- and post-processing in the browser: a JavaScript port of
   deploy/detector_core.py (same letterbox, thresholds, class-aware NMS and shirt-colour teams). */

export const CLASSES = ['ball', 'goalkeeper', 'player', 'referee'];
export const BALL = 0, GOALKEEPER = 1, PLAYER = 2, REFEREE = 3;
export const CONF = 0.1;            // the pipeline's detection floor
export const IOU = 0.5;
export const MAX_DET = 300;
export const SIZE = [544, 960];     // (height, width) the INT8 model was exported at
export const TEAM_COLOURS = { A: 'rgb(114,186,255)', B: 'rgb(255,154,126)' };
export const ROLE_COLOURS = { [GOALKEEPER]: 'rgb(242,177,52)', [REFEREE]: 'rgb(160,160,160)', [BALL]: 'rgb(255,230,0)' };

/* Draw the source letterboxed into SIZE (grey 114 padding) and return the CHW float tensor data. */
export function letterbox(source, w, h) {
  const [th, tw] = SIZE;
  const r = Math.min(th / h, tw / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const left = Math.floor((tw - nw) / 2), top = Math.floor((th - nh) / 2);
  const c = new OffscreenCanvas(tw, th);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = 'rgb(114,114,114)';
  g.fillRect(0, 0, tw, th);
  g.imageSmoothingQuality = 'medium';
  g.drawImage(source, left, top, nw, nh);
  const px = g.getImageData(0, 0, tw, th).data;
  const n = tw * th, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    data[i] = px[4 * i] / 255;
    data[n + i] = px[4 * i + 1] / 255;
    data[2 * n + i] = px[4 * i + 2] / 255;
  }
  return { data, geometry: { r, left, top } };
}

const iou = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
};

/* Raw output (1, 8, N) -> [{box: [x1,y1,x2,y2], score, cls}] in original-image pixels. */
export function postprocess(output, dims, geometry, w, h, conf = CONF) {
  const N = dims[2], cand = [];
  for (let j = 0; j < N; j++) {
    let cls = 0, best = output[4 * N + j];
    for (let c = 1; c < 4; c++) {
      const s = output[(4 + c) * N + j];
      if (s > best) { best = s; cls = c; }
    }
    if (best < conf) continue;
    const cx = output[j], cy = output[N + j], bw = output[2 * N + j], bh = output[3 * N + j];
    cand.push({ box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], score: best, cls });
  }
  cand.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const d of cand) {
    if (kept.length >= MAX_DET) break;
    if (kept.some((k) => k.cls === d.cls && iou(k.box, d.box) > IOU)) continue;
    kept.push(d);
  }
  const { r, left, top } = geometry;
  for (const d of kept) {
    d.box = [(d.box[0] - left) / r, (d.box[1] - top) / r, (d.box[2] - left) / r, (d.box[3] - top) / r];
    d.box = [Math.max(0, d.box[0]), Math.max(0, d.box[1]), Math.min(w, d.box[2]), Math.min(h, d.box[3])];
  }
  return kept;
}

function rgbToLab(r, g, b) {
  const lin = (v) => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; };
  const R = lin(r), G = lin(g), B = lin(b);
  const f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  const x = f((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047);
  const y = f(0.2126 * R + 0.7152 * G + 0.0722 * B);
  const z = f((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

const median = (a) => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };

/* Median CIELAB colour of the upper body with grass masked out (detector_core.torso_colour). */
function torsoColour(pixels, W, d) {
  const [x1, y1, x2, y2] = d.box.map(Math.round);
  const bh = y2 - y1, bw = x2 - x1;
  const ya = y1 + Math.round(0.15 * bh), yb = y1 + Math.round(0.5 * bh);
  const xa = x1 + Math.round(0.2 * bw), xb = x2 - Math.round(0.2 * bw);
  const L = [], A = [], B = [], all = [];
  for (let y = ya; y < yb; y++) {
    for (let x = xa; x < xb; x++) {
      const i = 4 * (y * W + x), r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      let hue = 0;
      if (mx !== mn) hue = mx === g ? 60 * ((b - r) / (mx - mn)) + 120 : mx === r ? (60 * ((g - b) / (mx - mn)) + 360) % 360 : 60 * ((r - g) / (mx - mn)) + 240;
      const sat = mx ? (mx - mn) / mx : 0;
      const lab = rgbToLab(r, g, b);
      all.push(lab);
      if (hue > 60 && hue < 180 && sat > 0.24) continue;         // grass
      L.push(lab[0]); A.push(lab[1]); B.push(lab[2]);
    }
  }
  if (all.length < 30) return null;
  if (L.length < 10) return [median(all.map((v) => v[0])), median(all.map((v) => v[1])), median(all.map((v) => v[2]))];
  return [median(L), median(A), median(B)];
}

/* Two kit groups by K-means on torso colour; the larger group is A. Returns one label per detection. */
export function teams(pixels, W, dets, showConf) {
  const labels = dets.map(() => null);
  const rows = [];
  dets.forEach((d, i) => {
    if (d.cls !== PLAYER || d.score < showConf) return;
    const c = torsoColour(pixels, W, d);
    if (c) rows.push([i, c]);
  });
  if (rows.length < 4) return labels;
  const dist = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  let c0 = rows[0][1], c1 = rows.reduce((far, r) => (dist(r[1], c0) > dist(far, c0) ? r[1] : far), rows[0][1]);
  let assign = [];
  for (let it = 0; it < 30; it++) {
    assign = rows.map(([, c]) => (dist(c, c0) <= dist(c, c1) ? 0 : 1));
    const mean = (k) => {
      const m = rows.filter((_, i) => assign[i] === k).map(([, c]) => c);
      return m.length ? [0, 1, 2].map((j) => m.reduce((s, c) => s + c[j], 0) / m.length) : (k ? c1 : c0);
    };
    c0 = mean(0); c1 = mean(1);
  }
  const big = assign.filter((a) => a === 0).length >= assign.length / 2 ? 0 : 1;
  rows.forEach(([i], k) => { labels[i] = assign[k] === big ? 'A' : 'B'; });
  return labels;
}

export function summary(dets, kit, showConf) {
  const shown = dets.map((d, i) => [d, kit[i]]).filter(([d]) => d.score >= showConf);
  const count = (c) => shown.filter(([d]) => d.cls === c).length;
  return {
    players: count(PLAYER), teamA: shown.filter(([, k]) => k === 'A').length, teamB: shown.filter(([, k]) => k === 'B').length,
    goalkeepers: count(GOALKEEPER), referees: count(REFEREE), ball: count(BALL) > 0,
  };
}

export function draw(ctx, dets, kit, showConf) {
  const thick = Math.max(2, Math.round(ctx.canvas.width / 640));
  ctx.lineWidth = thick;
  ctx.font = `bold ${10 + 4 * thick}px system-ui, sans-serif`;
  dets.forEach((d, i) => {
    if (d.score < showConf) return;
    const colour = d.cls === PLAYER ? TEAM_COLOURS[kit[i]] || 'rgb(230,230,230)' : ROLE_COLOURS[d.cls];
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    if (d.cls === BALL) {
      ctx.beginPath();
      ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, Math.max(6, x2 - x1), 0, 2 * Math.PI);
      ctx.stroke();
      return;
    }
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = { [GOALKEEPER]: 'GK', [REFEREE]: 'REF' }[d.cls] || kit[i] || '';
    if (label) ctx.fillText(label, x1, Math.max(12, y1 - 4));
  });
}
