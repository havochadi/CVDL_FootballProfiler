/* The PitchProfile pipeline on a short clip, in the browser. Stage letters follow the app's model groups:
   A detection, cuts, tracking; B pitch, teams, ball; C identity; D events; E statistics. */
import * as D from '../detector.js';
import * as M from './models.js';
import * as MO from './motion.js';
import * as C from './calib.js';
import * as HG from './homography.js';
import * as BALL from './ball.js';
import * as ID from './identity.js';
import * as EV from './events.js';
import * as ST from './stats.js';
import { Tracker } from './tracker.js';

const STITCH_GAP_S = 1.2, STITCH_BASE = 1.8, STITCH_SPEED = 7.5, MAX_INTERP_S = 1.2, CROPS_PER_TRACK = 6;
const seek = (v, t) => new Promise((ok) => { v.addEventListener('seeked', ok, { once: true }); v.currentTime = t; });
const lab2 = (r, g, b) => {
  const lin = (v) => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; };
  const R = lin(r), G = lin(g), B = lin(b), f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  const x = f((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047), y = f(0.2126 * R + 0.7152 * G + 0.0722 * B), z = f((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
};
const median = (a) => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };

/* Upper-body colour of a box with grass masked out: {lab, rgb}. */
function torso(px, W, box) {
  const [x1, y1, x2, y2] = box.map(Math.round), bh = y2 - y1, bw = x2 - x1;
  const L = [], A = [], B = [], R = [], G = [], Bl = [];
  for (let y = y1 + Math.round(0.15 * bh); y < y1 + Math.round(0.5 * bh); y++) {
    for (let x = x1 + Math.round(0.2 * bw); x < x2 - Math.round(0.2 * bw); x++) {
      const i = 4 * (y * W + x), r = px[i], g = px[i + 1], b = px[i + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      let hue = 0;
      if (mx !== mn) hue = mx === g ? 60 * ((b - r) / (mx - mn)) + 120 : mx === r ? (60 * ((g - b) / (mx - mn)) + 360) % 360 : 60 * ((r - g) / (mx - mn)) + 240;
      if (hue > 60 && hue < 180 && mx && (mx - mn) / mx > 0.24) continue;
      const l = lab2(r, g, b);
      L.push(l[0]); A.push(l[1]); B.push(l[2]); R.push(r); G.push(g); Bl.push(b);
    }
  }
  if (L.length < 10) return null;
  return { lab: [median(L), median(A), median(B)], rgb: [median(R), median(G), median(Bl)] };
}

function kmeans2(rows) {
  const dist = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
  let c0 = rows[0], c1 = rows.reduce((f, r) => (dist(r, c0) > dist(f, c0) ? r : f), rows[0]), as = [];
  for (let it = 0; it < 30; it++) {
    as = rows.map((r) => (dist(r, c0) <= dist(r, c1) ? 0 : 1));
    const mean = (k, d) => { const m = rows.filter((_, i) => as[i] === k); return m.length ? [0, 1, 2].map((j) => m.reduce((s, r) => s + r[j], 0) / m.length) : d; };
    c0 = mean(0, c0); c1 = mean(1, c1);
  }
  return as;
}

export async function analyse(video, opts, ui) {
  const hz = opts.sampleHz, timings = {};
  let t0 = performance.now();
  const mark = (k) => { const t = performance.now(); timings[k] = (t - t0) / 1000; t0 = t; };

  // Models
  ui.stage('load', 0);
  const names = ['detector', 'pitch', 'identity', 'legibility'];
  const progress = {};
  const sessions = await Promise.all(names.map((n) => M.session(n, (f) => {
    progress[n] = f;
    ui.stage('load', names.reduce((s, k) => s + (progress[k] ?? (M.loaded(k) ? 1 : 0)) * M.MODELS[k].mb, 0) / names.reduce((s, k) => s + M.MODELS[k].mb, 0));
  })));
  const [detector, pitchNet, identityNet, legibilityNet] = sessions;
  ui.stage('load', 1); mark('load');

  // A + B per sample: detection, cut, camera motion, tracking, calibration, colours, thumbnails, ball candidates
  const duration = Math.min(video.duration, opts.maxSeconds);
  const n = Math.max(1, Math.floor(duration * hz));
  const W = Math.min(1280, video.videoWidth), H = Math.round((video.videoHeight * W) / video.videoWidth);
  const canvas = new OffscreenCanvas(W, H), g = canvas.getContext('2d', { willReadFrequently: true });
  const tracker = new Tracker(hz), samples = [], tracks = new Map();
  let prev = null, shot = -1, cum = [0, 0], lastCalib = -1e9, calibMs = [], detMs = [];
  video.pause();
  for (let i = 0; i < n; i++) {
    const t = i / hz;
    await seek(video, t + 0.001);
    g.drawImage(video, 0, 0, W, H);
    const sm = MO.small(canvas);
    const cut = !prev || MO.isCut(prev, sm);
    let camera = [0, 0];
    if (cut) { shot += 1; cum = [0, 0]; tracker.reset(); lastCalib = -1e9; } else { camera = MO.shift(prev, sm, W, H); cum = [cum[0] + camera[0], cum[1] + camera[1]]; }
    prev = sm;
    const { data, geometry } = D.letterbox(canvas, W, H);
    const [th, tw] = D.SIZE;
    let s0 = performance.now();
    const y = (await detector.run({ images: new ort.Tensor('float32', data, [1, 3, th, tw]) }))[detector.outputNames[0]];
    const dets = D.postprocess(y.data, y.dims, geometry, W, H);
    detMs.push(performance.now() - s0);
    const people = dets.filter((d) => d.cls !== D.BALL);
    tracker.update(people, camera);
    const px = g.getImageData(0, 0, W, H).data;
    for (const d of people) {
      if (!d.track) continue;
      if (!tracks.has(d.track)) tracks.set(d.track, { id: d.track, shot, samples: [], cls: [0, 0, 0, 0], labs: [], rgbs: [], crops: [] });
      const tr = tracks.get(d.track);
      tr.samples.push(i); tr.cls[d.cls] += d.score;
      if (d.score >= 0.3) { const k = torso(px, W, d.box); if (k) { tr.labs.push(k.lab); tr.rgbs.push(k.rgb); } }
      const bh = d.box[3] - d.box[1];
      if (d.score >= 0.4 && bh >= 40) {
        const far = tr.crops.every((c) => Math.abs(c.t - t) >= 0.8);
        if (far || tr.crops.length < CROPS_PER_TRACK || bh > Math.min(...tr.crops.map((c) => c.h))) {
          const [x1, y1, x2, y2] = d.box.map(Math.round), s = Math.min(1, 224 / bh);
          const crop = new OffscreenCanvas(Math.max(1, Math.round((x2 - x1) * s)), Math.max(1, Math.round((y2 - y1) * s)));
          crop.getContext('2d').drawImage(canvas, x1, y1, x2 - x1, y2 - y1, 0, 0, crop.width, crop.height);
          tr.crops.push({ t, h: bh, canvas: crop });
          if (tr.crops.length > CROPS_PER_TRACK) tr.crops.sort((a, b) => b.h - a.h).pop();
        }
      }
    }
    let calib = null;
    if (cut || i - lastCalib >= opts.calibEvery) {
      s0 = performance.now();
      const out = await pitchNet.run({ input: C.input(canvas) });
      const hm = out[pitchNet.outputNames[0]];
      calib = C.fit(C.decode(hm.data, hm.dims), W, H) || { valid: false };
      calibMs.push(performance.now() - s0);
      lastCalib = i;
    }
    const balls = dets.filter((d) => d.cls === D.BALL).sort((a, b) => b.score - a.score).slice(0, 4)
      .map((d) => ({ s: i, x: (d.box[0] + d.box[2]) / 2, y: (d.box[1] + d.box[3]) / 2, conf: d.score }));
    samples.push({ i, t, shot, cum: [...cum], people, balls, calib });
    ui.stage('track', (i + 1) / n, `${i + 1} of ${n} frames · ${tracks.size} tracks · shot ${shot + 1}`);
  }
  mark('track');

  // B: homography for every sample from the nearest valid calibration in its shot, moved by the camera's motion since.
  ui.stage('pitch', 0);
  const calibrated = samples.filter((s) => s.calib && s.calib.valid);
  for (const s of samples) {
    let best = null;
    for (const c of calibrated) {
      if (c.shot !== s.shot || Math.abs(c.t - s.t) > MAX_INTERP_S) continue;
      if (!best || Math.abs(c.t - s.t) < Math.abs(best.t - s.t)) best = c;
    }
    s.H = best ? HG.mul(best.calib.H, HG.translate(best.cum[0] - s.cum[0], best.cum[1] - s.cum[1])) : null;
  }
  // Teams: two kit clusters over the tracks' median shirt colours; goalkeepers and referees by the detector's class.
  const trackList = [...tracks.values()].filter((tr) => tr.samples.length >= 2);
  for (const tr of trackList) {
    tr.role = tr.cls.indexOf(Math.max(...tr.cls)) === D.GOALKEEPER ? 'goalkeeper' : tr.cls.indexOf(Math.max(...tr.cls)) === D.REFEREE ? 'referee' : 'player';
    tr.lab = tr.labs.length ? [0, 1, 2].map((k) => median(tr.labs.map((l) => l[k]))) : null;
    tr.rgb = tr.rgbs.length ? [0, 1, 2].map((k) => median(tr.rgbs.map((l) => l[k]))) : null;
    tr.team = null;
  }
  const kitRows = trackList.filter((tr) => tr.role === 'player' && tr.lab);
  const kits = { A: null, B: null };
  if (kitRows.length >= 4) {
    const as = kmeans2(kitRows.map((tr) => tr.lab));
    const big = as.filter((a) => a === 0).length >= as.length / 2 ? 0 : 1;
    kitRows.forEach((tr, k) => { tr.team = as[k] === big ? 'A' : 'B'; });
    for (const t of ['A', 'B']) {
      const m = kitRows.filter((tr) => tr.team === t && tr.rgb);
      kits[t] = m.length ? [0, 1, 2].map((k) => median(m.map((tr) => tr.rgb[k]))) : null;
    }
  }
  // Pitch positions of every tracked person (feet) on every sample.
  const byTrack = new Map(trackList.map((tr) => [tr.id, tr]));
  for (const s of samples) {
    for (const d of s.people) {
      d.xy = null;
      if (!d.track || !byTrack.has(d.track) || !s.H) continue;
      const [x, y] = HG.apply(s.H, (d.box[0] + d.box[2]) / 2, d.box[3]);
      if (Number.isFinite(x) && x > -5 && x < C.PITCH[0] + 5 && y > -5 && y < C.PITCH[1] + 5) d.xy = [x, y];
    }
  }
  // Segments: tracklets of one person joined across short gaps within a shot (match_events.stitch).
  const ends = trackList.map((tr) => {
    const pts = samples.filter((s) => tr.samples.includes(s.i)).map((s) => s.people.find((d) => d.track === tr.id)).filter((d) => d && d.xy);
    return { tr, t0: tr.samples[0] / hz, t1: tr.samples[tr.samples.length - 1] / hz, p0: pts[0]?.xy, p1: pts[pts.length - 1]?.xy };
  });
  const parent = new Map(trackList.map((tr) => [tr.id, tr.id]));
  const root = (k) => { while (parent.get(k) !== k) k = parent.get(k); return k; };
  const cand = [];
  for (const a of ends) for (const b of ends) {
    if (a === b || a.tr.shot !== b.tr.shot || a.tr.team !== b.tr.team || a.tr.role !== b.tr.role || !a.p1 || !b.p0) continue;
    const gap = b.t0 - a.t1;
    if (gap <= 0 || gap > STITCH_GAP_S) continue;
    const dist = Math.hypot(b.p0[0] - a.p1[0], b.p0[1] - a.p1[1]);
    if (dist <= STITCH_BASE + STITCH_SPEED * gap) cand.push([dist + 2 * gap, a.tr.id, b.tr.id]);
  }
  const usedEnd = new Set(), usedStart = new Set();
  for (const [, a, b] of cand.sort((p, q) => p[0] - q[0])) {
    if (usedEnd.has(a) || usedStart.has(b) || root(a) === root(b)) continue;
    usedEnd.add(a); usedStart.add(b); parent.set(root(b), root(a));
  }
  for (const tr of trackList) tr.seg = 'seg-' + root(tr.id);
  // Ball: one per sample over each shot, gaps up to 0.8 s interpolated, projected to the pitch.
  const ballBySample = {};
  let piece = 0;
  for (let sh = 0; sh <= shot; sh++) {
    const cands = samples.filter((s) => s.shot === sh).flatMap((s) => s.balls);
    const path = BALL.interpolate(BALL.selectBall(cands, hz, H), hz);
    let last = null;
    for (const p of path) {
      if (!last || p.s - last.s > 1) piece += 1;
      last = p;
      const s = samples[p.s];
      let xy = null;
      if (s.H) {
        const q = HG.apply(s.H, p.x, p.y);
        if (q.every(Number.isFinite) && q[0] > -1.5 && q[0] < 106.5 && q[1] > -1.5 && q[1] < 69.5) xy = q;
      }
      ballBySample[p.s] = { s: p.s, t: s.t, shot: sh, piece, cx: p.x, cy: p.y, x: xy ? xy[0] : NaN, y: xy ? xy[1] : NaN, interpolated: p.interpolated };
    }
  }
  // Attack direction: the team whose players stand further left on average defends the left goal.
  const meanX = { A: [], B: [] };
  for (const s of samples) for (const d of s.people) { const tr = byTrack.get(d.track); if (tr && d.xy && (tr.team === 'A' || tr.team === 'B')) meanX[tr.team].push(d.xy[0]); }
  const attacks = { A: 0, B: 0 };
  if (meanX.A.length > 20 && meanX.B.length > 20) {
    const a = meanX.A.reduce((s, v) => s + v, 0) / meanX.A.length, b = meanX.B.reduce((s, v) => s + v, 0) / meanX.B.length;
    attacks.A = a < b ? 1 : -1; attacks.B = -attacks.A;
  }
  ui.stage('pitch', 1, `${calibrated.length} of ${samples.filter((s) => s.calib).length} pitch fits valid · ball in ${Object.keys(ballBySample).length} frames · ${kitRows.length} tracks in kit groups`);
  mark('pitch');

  // C: identity. Thumbnails per segment, read by the legibility and identity models, then grouped into players.
  const segs = new Map();
  for (const tr of trackList) {
    if (!segs.has(tr.seg)) segs.set(tr.seg, { id: tr.seg, team: tr.team, role: tr.role, spans: [], crops: [], tracks: [] });
    const sg = segs.get(tr.seg);
    sg.spans.push([tr.samples[0] / hz, tr.samples[tr.samples.length - 1] / hz]);
    sg.crops.push(...tr.crops); sg.tracks.push(tr.id);
  }
  const segList = [...segs.values()];
  const allCrops = [], owner = [];
  for (const sg of segList) {
    for (const c of sg.crops.sort((a, b) => b.h - a.h).slice(0, 8)) { allCrops.push(c.canvas); owner.push(sg); }
  }
  ui.stage('identity', 0, `${allCrops.length} thumbnails`);
  const reads = await ID.read(allCrops, identityNet, legibilityNet, (f) => ui.stage('identity', f, `${allCrops.length} thumbnails`));
  for (const sg of segList) {
    sg.reading = ID.summarise(reads.filter((_, k) => owner[k] === sg));
    if (sg.role === 'player' && sg.reading.keeper >= 0.6) sg.role = 'goalkeeper';
  }
  const people = segList.filter((sg) => sg.role !== 'referee');
  const { of, players } = ID.group(people);
  const named = players.filter((p) => p.number !== null).length;
  ui.stage('identity', 1, `${players.length} players · ${named} with a shirt number`);
  mark('identity');

  // D: events
  ui.stage('events', 0);
  const segOf = new Map(trackList.map((tr) => [tr.id, tr.seg]));
  const segInfo = new Map(segList.map((sg) => [sg.id, sg]));
  const peopleBySample = {}, positions = {};
  for (const s of samples) {
    peopleBySample[s.i] = [];
    for (const d of s.people) {
      const seg = segOf.get(d.track);
      if (!seg || !d.xy) continue;
      const sg = segInfo.get(seg);
      peopleBySample[s.i].push({ seg, team: sg.team, role: sg.role, x: d.xy[0], y: d.xy[1], box: d.box });
      (positions[seg] ||= []).push({ s: s.i, x: d.xy[0], y: d.xy[1] });
    }
  }
  const { events, spells } = EV.events(peopleBySample, Object.values(ballBySample), attacks, hz);
  for (const e of events) { e.player = of[e.seg] || null; }
  ui.stage('events', 1, `${events.filter((e) => e.type !== 'touch').length} events`);
  mark('events');

  // E: statistics
  ui.stage('stats', 0);
  const seen = {};
  for (const tr of trackList) seen[tr.seg] = (seen[tr.seg] || 0) + tr.samples.length / hz;
  const rows = ST.playerStats(players.filter((p) => p.team === 'A' || p.team === 'B' || p.role === 'goalkeeper'), positions, events, hz, seen);
  const teams = ST.teamStats(spells, events, rows);
  ui.stage('stats', 1, `${rows.length} player rows`);
  mark('stats');

  return {
    hz, W, H, duration, samples, tracks: trackList, segOf, segInfo, of, players, events, spells, rows, teams, kits, attacks,
    ball: ballBySample, timings, shots: shot + 1, fits: calibrated.length, calibrations: samples.filter((s) => s.calib).length,
    detMs: median(detMs), calibMs: calibMs.length ? median(calibMs) : null,
  };
}
