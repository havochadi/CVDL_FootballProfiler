/* Tracking within a camera shot, with the settings of config/botsort_match.yaml: high-score boxes
   (0.25 and up) matched first on IoU fused with the score (match_thresh 0.85), low-score boxes
   (0.1 to 0.25) used to keep existing tracks alive, new tracks only from high-score boxes, about a
   second of memory for lost tracks, and every prediction moved by the camera's own motion.
   The tracker restarts at each camera cut, as the pipeline's does. */

const HIGH = 0.25, LOW = 0.1, NEW = 0.25, MATCH = 0.85, SECOND = 0.5;

const iou = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const i = w * h;
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
};

export class Tracker {
  constructor(sampleHz) {
    this.buffer = Math.max(2, Math.round(sampleHz));   // samples a lost track is kept
    this.tracks = [];
    this.nextId = 1;
  }

  reset() { this.tracks = []; }

  /* dets: [{box, score, cls}] (people only); camera: [dx, dy] content motion since the last sample.
     Sets d.track on every detection that belongs to a track. */
  update(dets, camera) {
    for (const t of this.tracks) {
      const [vx, vy] = t.v, dx = vx + camera[0], dy = vy + camera[1];
      t.pred = [t.box[0] + dx, t.box[1] + dy, t.box[2] + dx, t.box[3] + dy];
    }
    const high = dets.filter((d) => d.score >= HIGH), low = dets.filter((d) => d.score >= LOW && d.score < HIGH);
    const matched = new Set();
    const assign = (tracks, boxes, minScore, fuse) => {
      const pairs = [];
      tracks.forEach((t, i) => boxes.forEach((d, j) => {
        const o = iou(t.pred, d.box) * (fuse ? d.score : 1);
        if (o >= minScore) pairs.push([o, i, j]);
      }));
      pairs.sort((a, b) => b[0] - a[0]);
      const ut = new Set(), ud = new Set();
      for (const [, i, j] of pairs) {
        if (ut.has(i) || ud.has(j)) continue;
        ut.add(i); ud.add(j);
        this.hit(tracks[i], boxes[j], camera);
        matched.add(tracks[i]);
      }
      return [tracks.filter((_, i) => !ut.has(i)), boxes.filter((_, j) => !ud.has(j))];
    };
    const [rest, newBoxes] = assign(this.tracks, high, 1 - MATCH, true);
    assign(rest.filter((t) => t.lost === 0), low, SECOND, false);
    for (const t of this.tracks) if (!matched.has(t)) { t.lost += 1; t.box = t.pred; }
    this.tracks = this.tracks.filter((t) => t.lost <= this.buffer);
    for (const d of newBoxes) {
      if (d.score < NEW) continue;
      const t = { id: this.nextId++, box: d.box, v: [0, 0], lost: 0, hits: 0 };
      this.hit(t, d, camera);
      this.tracks.push(t);
    }
  }

  hit(t, d, camera) {
    if (t.hits) {
      const cx = (d.box[0] + d.box[2]) / 2 - (t.box[0] + t.box[2]) / 2 - camera[0];
      const cy = (d.box[1] + d.box[3]) / 2 - (t.box[1] + t.box[3]) / 2 - camera[1];
      const n = t.lost + 1;
      t.v = [0.6 * t.v[0] + 0.4 * (cx / n), 0.6 * t.v[1] + 0.4 * (cy / n)];
    }
    t.box = d.box; t.lost = 0; t.hits += 1;
    d.track = t.id;
  }
}
