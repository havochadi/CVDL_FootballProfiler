/* Pitch calibration from NBJW keypoint heatmaps: a port of football_profiler/fieldcal.py.
   Coordinates use a 105 x 68 m pitch, origin at the far-left corner as seen from the main camera. */
import * as HG from './homography.js';

export const PITCH = [105, 68];
export const KEYPOINTS = [
  [0, 0], [52.5, 0], [105, 0], [0, 13.84], [16.5, 13.84], [88.5, 13.84], [105, 13.84],
  [0, 24.84], [5.5, 24.84], [99.5, 24.84], [105, 24.84], [0, 30.34], [0, 30.34],
  [105, 30.34], [105, 30.34], [0, 37.66], [0, 37.66], [105, 37.66], [105, 37.66],
  [0, 43.16], [5.5, 43.16], [99.5, 43.16], [105, 43.16], [0, 54.16], [16.5, 54.16],
  [88.5, 54.16], [105, 54.16], [0, 68], [52.5, 68], [105, 68], [16.5, 26.68],
  [52.5, 24.85], [88.5, 26.68], [16.5, 41.31], [52.5, 43.15], [88.5, 41.31], [19.99, 32.29],
  [43.68, 31.53], [61.31, 31.53], [85, 32.29], [19.99, 35.7], [43.68, 36.46], [61.31, 36.46],
  [85, 35.7], [11, 34], [16.5, 34], [20.15, 34], [46.03, 27.53], [58.97, 27.53],
  [43.35, 34], [52.5, 34], [61.5, 34], [46.03, 40.47], [58.97, 40.47], [84.85, 34],
  [88.5, 34], [94, 34]];
const ELEVATED = new Set([12, 15, 16, 19]);      // crossbar points, 2.44 m above the ground (one-based)
const NET = [960, 540];
const THRESHOLD = 0.1486;                          // NBJW's published operating point
const BORDER = 15;
const MIN_INLIERS = 5;
const RELIABLE_INLIERS = 8;                         // the pipeline checks painted lines below this; here a tighter fit is asked instead
const MAX_RMSE_PX = 4.0;
const RANSAC_PX = 6.0;

/* The frame canvas -> the network's 960 x 540 RGB float input. */
export function input(canvas) {
  const c = new OffscreenCanvas(NET[0], NET[1]);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(canvas, 0, 0, NET[0], NET[1]);
  const px = g.getImageData(0, 0, NET[0], NET[1]).data;
  const n = NET[0] * NET[1], data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    data[i] = px[4 * i] / 255; data[n + i] = px[4 * i + 1] / 255; data[2 * n + i] = px[4 * i + 2] / 255;
  }
  return new ort.Tensor('float32', data, [1, 3, NET[1], NET[0]]);
}

/* Top peak per keypoint channel, refined to sub-pixel; [x, y] in network pixels or null. */
export function decode(heat, dims) {
  const [, , h, w] = dims, plane = h * w, out = [];
  const at = (base, y, x) => Math.log(Math.max(heat[base + Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))], 1e-6));
  const offset = (m, c, p) => { const k = m - 2 * c + p; return k < -1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (m - p)) / k)) : 0; };
  for (let c = 0; c < 57; c++) {
    const base = c * plane;
    let best = -Infinity, bx = 0, by = 0;
    for (let y = BORDER; y < h - BORDER; y++) {
      const row = base + y * w;
      for (let x = BORDER; x < w - BORDER; x++) {
        const v = heat[row + x];
        if (v > best) { best = v; bx = x; by = y; }
      }
    }
    if (best < THRESHOLD) { out.push(null); continue; }
    const centre = at(base, by, bx);
    const dx = offset(at(base, by, bx - 1), centre, at(base, by, bx + 1));
    const dy = offset(at(base, by - 1, bx), centre, at(base, by + 1, bx));
    out.push([(bx + dx) * 2, (by + dy) * 2]);    // the heatmaps are at half the input resolution
  }
  return out;
}

/* Keypoints (network pixels) -> {H: image->pitch, inliers, rmse, valid} for a frame of size w x h. */
export function fit(points, w, h) {
  const sx = w / NET[0], sy = h / NET[1];
  const world = [], image = [];
  points.forEach((p, i) => {
    if (p && !ELEVATED.has(i + 1)) { world.push(KEYPOINTS[i]); image.push([p[0] * sx, p[1] * sy]); }
  });
  if (world.length < MIN_INLIERS) return null;
  const r = HG.ransac(world, image, RANSAC_PX, 600);
  if (!r) return null;
  const inl = r.inliers.filter(Boolean).length;
  if (inl < MIN_INLIERS) return null;
  let se = 0;
  const wIn = world.filter((_, i) => r.inliers[i]);
  wIn.forEach(([x, y], k) => {
    const [u, v] = HG.apply(r.H, x, y);
    const [a, b] = image.filter((_, i) => r.inliers[i])[k];
    se += (u - a) ** 2 + (v - b) ** 2;
  });
  const rmse = Math.sqrt(se / inl);
  // Spread: the fit must rest on points spread out on the pitch, not a cluster.
  const mx = wIn.reduce((s, p) => s + p[0], 0) / inl, my = wIn.reduce((s, p) => s + p[1], 0) / inl;
  let sxx = 0, syy = 0, sxy = 0;
  for (const [x, y] of wIn) { sxx += (x - mx) ** 2; syy += (y - my) ** 2; sxy += (x - mx) * (y - my); }
  const tr = (sxx + syy) / inl, det = (sxx * syy - sxy * sxy) / (inl * inl);
  const spread = Math.sqrt(Math.max(0, tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det))));
  const toPitch = HG.invert(r.H);
  if (!toPitch) return null;
  let valid = rmse <= MAX_RMSE_PX && spread >= 2 && (inl >= RELIABLE_INLIERS || rmse <= 2.5);
  // The camera must look down on the pitch: the lower image maps to finite pitch positions.
  for (const [px, py] of [[w / 2, h * 0.95], [w / 2, h * 0.5]]) {
    const q = HG.apply(toPitch, px, py);
    if (!q.every(Number.isFinite) || Math.max(Math.abs(q[0]), Math.abs(q[1])) > 1000) valid = false;
  }
  return { H: toPitch, inliers: inl, points: world.length, rmse, valid };
}

/* Pitch markings as polylines in metres, for drawing the fitted pitch on the image. */
export function markings() {
  const L = [], arc = (cx, cy, r, a0, a1) => {
    const p = [];
    for (let k = 0; k <= 40; k++) { const a = a0 + ((a1 - a0) * k) / 40; p.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); }
    return p;
  };
  L.push([[0, 0], [105, 0], [105, 68], [0, 68], [0, 0]], [[52.5, 0], [52.5, 68]]);
  L.push([[0, 13.84], [16.5, 13.84], [16.5, 54.16], [0, 54.16]], [[105, 13.84], [88.5, 13.84], [88.5, 54.16], [105, 54.16]]);
  L.push([[0, 24.84], [5.5, 24.84], [5.5, 43.16], [0, 43.16]], [[105, 24.84], [99.5, 24.84], [99.5, 43.16], [105, 43.16]]);
  L.push(arc(52.5, 34, 9.15, 0, 2 * Math.PI), arc(11, 34, 9.15, -0.927, 0.927), arc(94, 34, 9.15, Math.PI - 0.927, Math.PI + 0.927));
  return L;
}
