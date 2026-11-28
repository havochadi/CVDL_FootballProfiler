/* Camera cuts and camera motion between consecutive samples.
   Cuts: match_analysis.CutDetector (160 x 90 frame, hue-saturation histogram 30 x 16, Bhattacharyya
   distance above 0.35). Motion: the image shift that best aligns consecutive 160 x 90 grey frames,
   standing in for BoT-SORT's optical-flow camera compensation (a pan moves every box the same way). */

const W = 160, H = 90, CUT_THRESHOLD = 0.35, SEARCH = 14;

export function small(canvas) {
  const c = new OffscreenCanvas(W, H);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(canvas, 0, 0, W, H);
  const px = g.getImageData(0, 0, W, H).data;
  const hist = new Float32Array(30 * 16), grey = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = px[4 * i], gg = px[4 * i + 1], b = px[4 * i + 2];
    const mx = Math.max(r, gg, b), mn = Math.min(r, gg, b), d = mx - mn;
    let hue = 0;                                     // OpenCV 8-bit HSV: hue 0-179, saturation 0-255
    if (d > 0) hue = mx === r ? (60 * (gg - b)) / d : mx === gg ? 120 + (60 * (b - r)) / d : 240 + (60 * (r - gg)) / d;
    if (hue < 0) hue += 360;
    const hb = Math.min(29, Math.floor(hue / 2 / 6)), sb = Math.min(15, Math.floor((mx ? (255 * d) / mx : 0) / 16));
    hist[hb * 16 + sb] += 1;
    grey[i] = 0.299 * r + 0.587 * gg + 0.114 * b;
  }
  for (let i = 0; i < hist.length; i++) hist[i] /= W * H;
  return { hist, grey };
}

export function isCut(a, b) {
  let bc = 0;
  for (let i = 0; i < a.hist.length; i++) bc += Math.sqrt(a.hist[i] * b.hist[i]);
  return Math.sqrt(Math.max(0, 1 - bc)) > CUT_THRESHOLD;
}

/* How far the picture content moved from a to b, in full-frame pixels ([dx, dy]). */
export function shift(a, b, frameW, frameH) {
  let best = Infinity, bx = 0, by = 0;
  const m = SEARCH + 2;
  for (let dy = -SEARCH; dy <= SEARCH; dy++) {
    for (let dx = -SEARCH; dx <= SEARCH; dx++) {
      let s = 0;
      for (let y = m; y < H - m; y += 2) {
        const ra = y * W, rb = (y + dy) * W;
        for (let x = m; x < W - m; x += 2) s += Math.abs(a.grey[ra + x] - b.grey[rb + x + dx]);
      }
      if (s < best) { best = s; bx = dx; by = dy; }
    }
  }
  return [bx * (frameW / W), by * (frameH / H)];
}
