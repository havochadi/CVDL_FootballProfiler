/* Who is who: our identity model (CLIP ViT-B/16 with shirt-digit, appearance and goalkeeper heads)
   and the shirt-legibility classifier, as in identity_model.py and match_identity.py:
   only legible thumbnails vote on a segment's number, players are grouped per team by number and,
   for unnumbered segments, by a clear appearance match, never joining segments seen at the same time. */

const MEAN_CLIP = [0.48145466, 0.4578275, 0.40821073], STD_CLIP = [0.26862954, 0.26130258, 0.27577711];
const MEAN_IN = [0.485, 0.456, 0.406], STD_IN = [0.229, 0.224, 0.225];
const LEGIBLE = 0.5;
const NAME_SHARE = 0.6;          // share of legible votes one number needs (the pipeline: 85%, or 30% with a second reader)
const APPEARANCE_MIN = 0.88, APPEARANCE_MARGIN = 0.02;

function tensor(crop, size, mean, std, letterbox) {
  const c = new OffscreenCanvas(size, size);
  const g = c.getContext('2d', { willReadFrequently: true });
  if (letterbox) {
    g.fillStyle = 'rgb(114,114,114)';
    g.fillRect(0, 0, size, size);
    const s = size / Math.max(crop.width, crop.height);
    const w = Math.max(1, Math.round(crop.width * s)), h = Math.max(1, Math.round(crop.height * s));
    g.drawImage(crop, Math.floor((size - w) / 2), Math.floor((size - h) / 2), w, h);
  } else {
    g.drawImage(crop, 0, 0, size, size);
  }
  const px = g.getImageData(0, 0, size, size).data, n = size * size, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) out[k * n + i] = (px[4 * i + k] / 255 - mean[k]) / std[k];
  return out;
}

const logSoftmax = (a) => { const m = Math.max(...a); const z = Math.log(a.reduce((s, v) => s + Math.exp(v - m), 0)) + m; return a.map((v) => v - z); };

/* crops: [canvas] -> per crop {tens, units (log-probabilities), emb (256), keeper, legible}. */
export async function read(crops, identity, legibility, onProgress) {
  const out = [], B = 8;
  for (let i = 0; i < crops.length; i += B) {
    const batch = crops.slice(i, i + B), n = batch.length;
    const x = new Float32Array(n * 3 * 224 * 224), y = new Float32Array(n * 3 * 256 * 256);
    batch.forEach((c, k) => {
      x.set(tensor(c, 224, MEAN_CLIP, STD_CLIP, true), k * 3 * 224 * 224);
      y.set(tensor(c, 256, MEAN_IN, STD_IN, false), k * 3 * 256 * 256);
    });
    const r = await identity.run({ input: new ort.Tensor('float32', x, [n, 3, 224, 224]) });
    const l = await legibility.run({ input: new ort.Tensor('float32', y, [n, 3, 256, 256]) });
    const logit = l[legibility.outputNames[0]].data;
    for (let k = 0; k < n; k++) {
      out.push({
        tens: logSoftmax([...r.tens.data.slice(k * 10, k * 10 + 10)]),
        units: logSoftmax([...r.units.data.slice(k * 10, k * 10 + 10)]),
        emb: Float32Array.from(r.embedding.data.slice(k * 256, k * 256 + 256)),
        keeper: 1 / (1 + Math.exp(-r.keeper.data[k])),
        legible: 1 / (1 + Math.exp(-logit[k])),
      });
    }
    onProgress?.(Math.min(1, (i + n) / crops.length));
  }
  return out;
}

/* A segment's reading from its thumbnails' outputs: {number, share, votes, emb, keeper}. */
export function summarise(reads) {
  const votes = {};
  let total = 0, legibleN = 0;
  const emb = new Float32Array(256);
  let keeper = 0;
  for (const r of reads) {
    for (let i = 0; i < 256; i++) emb[i] += r.emb[i];
    keeper += r.keeper;
    if (r.legible < LEGIBLE) continue;
    const t = r.tens.indexOf(Math.max(...r.tens)), u = r.units.indexOf(Math.max(...r.units));
    const number = t > 0 ? t * 10 + u : u;
    const conf = Math.exp(r.tens[t]) * Math.exp(r.units[u]);
    if (number < 1) continue;
    votes[number] = (votes[number] || 0) + conf;
    total += conf; legibleN += 1;
  }
  const norm = Math.hypot(...emb) || 1;
  for (let i = 0; i < 256; i++) emb[i] /= norm;
  let number = null, share = 0;
  for (const [k, v] of Object.entries(votes)) if (v / total > share) { share = v / total; number = Number(k); }
  const named = number !== null && share >= NAME_SHARE && (legibleN >= 2 || share * total >= 0.5);
  return { number: named ? number : null, share, legible: legibleN, emb, keeper: reads.length ? keeper / reads.length : 0 };
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const overlaps = (a, b) => a.some(([s0, s1]) => b.some(([t0, t1]) => s0 <= t1 && t0 <= s1));

/* segs: [{id, team, role, spans: [[t0, t1]], reading}] -> {segment id: player key}, players. */
export function group(segs) {
  const players = new Map();
  const of = {};
  const add = (key, seg) => {
    if (!players.has(key)) players.set(key, { key, team: seg.team, number: seg.reading.number, role: seg.role, segs: [], spans: [], emb: new Float32Array(256) });
    const p = players.get(key);
    p.segs.push(seg.id); p.spans.push(...seg.spans);
    for (let i = 0; i < 256; i++) p.emb[i] += seg.reading.emb[i];
    of[seg.id] = key;
  };
  for (const s of segs.filter((s) => s.reading.number !== null && s.team)) {
    const key = `${s.team}#${s.reading.number}`;
    if (players.has(key) && overlaps(players.get(key).spans, s.spans)) continue;    // two of one number on screen: a misread
    add(key, s);
  }
  for (const p of players.values()) { const n = Math.hypot(...p.emb) || 1; p.emb = p.emb.map((v) => v / n); }
  let unnamed = 0;
  for (const s of segs.filter((s) => !(s.id in of))) {
    const cands = [...players.values()].filter((p) => p.team === s.team && p.number !== null && !overlaps(p.spans, s.spans))
      .map((p) => [dot(p.emb, s.reading.emb), p]).sort((a, b) => b[0] - a[0]);
    if (cands.length && cands[0][0] >= APPEARANCE_MIN && (cands.length < 2 || cands[0][0] - cands[1][0] >= APPEARANCE_MARGIN)) {
      const p = cands[0][1];
      p.segs.push(s.id); p.spans.push(...s.spans); of[s.id] = p.key;
    } else {
      add(`${s.team || s.role}-u${++unnamed}`, s);
      players.get(of[s.id]).number = null;
    }
  }
  return { of, players: [...players.values()] };
}
