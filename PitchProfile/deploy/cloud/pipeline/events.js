/* Events from positions: a port of football_profiler/match_events.py (possession, spells,
   remove_deflections, events). Touches are ball-velocity changes at a player or sustained close
   control; consecutive touches by one player form a spell; spells give passes (complete or
   intercepted), carries, interceptions, recoveries and clearances, and pressures. Thresholds are in
   metres and seconds as in the pipeline; sample counts are scaled from its 12.5 samples a second. */

const TOUCH_DV = 4.0, TOUCH_RADIUS = 2.0, CONTROL_RADIUS = 1.2, CONTROL_MAX_SPEED = 9.0, CONTROL_MARGIN = 0.5;
const CONTEST_RADIUS = 2.0, CONTACT_PAD = 0.35, SPELL_MAX_GAP_S = 2.5, DEFLECTION_MAX_GAP_S = 2.0;
const MAX_PASS_FLIGHT_S = 4.0, MAX_BALL_SPEED = 35, TACKLE_RADIUS = 2.2, TACKLE_MAX_GAP_S = 0.6;
const INTERCEPT_MIN_SPEED = 6.0, INTERCEPT_MIN_FLIGHT = 3.0, PROGRESSIVE = 10, LONG_PASS = 30, CARRY_MIN = 2.0;
const PRESSURE_RADIUS = 3.0;

/* people: per sample [{seg, team, role, x, y, box}]; ball: [{s, t, shot, piece, x, y, cx, cy, interpolated}];
   attacks: {A: +1|-1, B: ...}. Returns {events, spells, possession}. */
export function events(people, ball, attacks, sampleHz) {
  const k = Math.max(1, Math.round((2 * sampleHz) / 12.5));
  const controlMin = Math.max(2, Math.ceil((3 * sampleHz) / 12.5));
  const deflectMax = Math.max(1, Math.round((2 * sampleHz) / 12.5));
  const b = [...ball].sort((p, q) => p.s - q.s);
  // Ball velocity in and out of each sample, along one continuous piece of the path.
  b.forEach((r, i) => {
    const a = b[i - k], c = b[i + k];
    r.dv = r.speed = NaN;
    if (!a || !c || a.piece !== r.piece || c.piece !== r.piece || c.s - a.s !== 2 * k) return;
    const vin = [((r.x - a.x) * sampleHz) / k, ((r.y - a.y) * sampleHz) / k];
    const vout = [((c.x - r.x) * sampleHz) / k, ((c.y - r.y) * sampleHz) / k];
    r.dv = Math.hypot(vout[0] - vin[0], vout[1] - vin[1]);
    r.speed = Math.hypot(((c.x - a.x) * sampleHz) / (2 * k), ((c.y - a.y) * sampleHz) / (2 * k));
  });
  const players = (s) => (people[s] || []).filter((p) => (p.team === 'A' || p.team === 'B') && Number.isFinite(p.x));
  for (const r of b) {
    const g = players(r.s);
    r.around = {}; r.nearest = null; r.dist = Infinity; r.contested = false;
    if (!g.length || !Number.isFinite(r.x)) continue;
    const d = g.map((p) => {
      let v = Math.hypot(p.x - r.x, p.y - r.y);
      if (Number.isFinite(r.cx) && p.box) {       // the ball must also touch the player in the image
        const [x1, y1, x2, y2] = p.box, w = x2 - x1, h = y2 - y1;
        const contact = r.cx >= x1 - CONTACT_PAD * w && r.cx <= x2 + CONTACT_PAD * w && r.cy >= y1 - 0.1 * h && r.cy <= y1 + 1.15 * h;
        if (!contact) v = Infinity;
      }
      return v;
    });
    const i = d.indexOf(Math.min(...d));
    if (Number.isFinite(d[i])) { r.nearest = g[i].seg; r.dist = d[i]; }
    r.contested = Number.isFinite(d[i]) && g.some((p, j) => d[j] <= CONTEST_RADIUS && p.team !== g[i].team);
    g.forEach((p, j) => { if (d[j] <= TOUCH_RADIUS) r.around[p.seg] = d[j]; });
  }
  // Touches: velocity-change peaks with a player at the ball (kick), or sustained close control.
  const current = {};
  let runSeg = null, runStart = 0;
  b.forEach((r, i) => {
    r.holder = null; r.touch = null;
    const win = b.slice(Math.max(0, i - 2), i + 3).map((q) => q.dv).filter(Number.isFinite);
    const peak = Number.isFinite(r.dv) && r.dv >= TOUCH_DV && r.dv >= Math.max(...win) && !r.interpolated;
    const cur = current[r.shot];
    if (peak) {
      const best = {};
      for (let j = Math.max(0, i - 2); j <= i; j++) {
        if (b[j].shot !== r.shot || r.s - b[j].s > 2) continue;
        for (const [seg, d] of Object.entries(b[j].around)) best[seg] = Math.min(d, best[seg] ?? Infinity);
      }
      const keys = Object.keys(best);
      if (keys.length) {
        let pick = keys.reduce((m, s) => (best[s] < best[m] ? s : m));
        if (cur in best && best[cur] <= best[pick] + 0.5) pick = cur;
        r.holder = pick; r.touch = 'kick'; current[r.shot] = pick; runSeg = null;
        return;
      }
    }
    const close = r.dist <= CONTROL_RADIUS && (Number.isFinite(r.speed) ? r.speed : 0) <= CONTROL_MAX_SPEED && !r.interpolated;
    if (!close) { runSeg = null; return; }
    const cand = r.nearest;
    if (cand === cur) { r.holder = cand; r.touch = 'control'; return; }
    if (cur != null && (r.around[cur] ?? Infinity) <= CONTROL_RADIUS + CONTROL_MARGIN) { runSeg = null; return; }
    const consecutive = i > 0 && r.s - b[i - 1].s === 1 && b[i - 1].shot === r.shot;
    if (runSeg !== cand || !consecutive) { runSeg = cand; runStart = i; }
    if (i - runStart + 1 >= controlMin) {
      for (let j = runStart; j <= i; j++) { b[j].holder = cand; b[j].touch = 'control'; }
      current[r.shot] = cand;
    }
  });
  // Spells: consecutive touches by one player.
  const team = {}, role = {};
  for (const g of Object.values(people)) for (const p of g) { team[p.seg] = p.team; role[p.seg] = p.role; }
  let spells = [];
  let open = null;
  const close = () => { if (open) spells.push(open); open = null; };
  for (const r of b.filter((q) => q.holder)) {
    if (open && (r.holder !== open.seg || r.shot !== open.shot || (r.s - open.endS) / sampleHz > SPELL_MAX_GAP_S)) close();
    if (!open) open = { seg: r.holder, team: team[r.holder], role: role[r.holder], shot: r.shot, startS: r.s, start: r.t, x0: r.x, y0: r.y, n: 0, contested: 0 };
    Object.assign(open, { endS: r.s, end: r.t, x1: r.x, y1: r.y });
    open.n += 1; open.contested += r.contested ? 1 : 0;
  }
  close();
  // Brief opposing contacts between two spells of one team are deflections, not changes of possession.
  const kept = [], deflections = [];
  spells.forEach((s, i) => {
    const a = spells[i - 1], c = spells[i + 1];
    if (a && c && s.team !== a.team && c.team === a.team && s.n <= deflectMax && a.shot === s.shot && s.shot === c.shot && c.start - a.end <= DEFLECTION_MAX_GAP_S) deflections.push(s);
    else kept.push(s);
  });
  spells = kept;
  const out = deflections.map((d) => ({ type: 'deflection', seg: d.seg, team: d.team, t: d.start, x: d.x0, y: d.y0 }));
  const where = (seg, s) => (people[s] || []).find((p) => p.seg === seg);
  spells.forEach((s, i) => {
    const sign = attacks[s.team] || 0;
    out.push({ type: 'touch', seg: s.seg, team: s.team, t: s.start, x: s.x0, y: s.y0, duration: (s.endS - s.startS + 1) / sampleHz });
    const carried = Math.hypot(s.x1 - s.x0, s.y1 - s.y0);
    if (carried >= CARRY_MIN) {
      out.push({ type: 'carry', seg: s.seg, team: s.team, t: s.start, x: s.x0, y: s.y0, endX: s.x1, endY: s.y1, length: carried,
        progressive: !!sign && (s.x1 - s.x0) * sign >= PROGRESSIVE });
    }
    // Pressure: an opponent closes the player on the ball to within 3 m during the spell.
    const pressers = new Set();
    for (let q = s.startS; q <= s.endS; q++) {
      const me = where(s.seg, q);
      if (!me) continue;
      for (const p of (people[q] || [])) {
        if (p.team && p.team !== s.team && (p.team === 'A' || p.team === 'B') && Math.hypot(p.x - me.x, p.y - me.y) <= PRESSURE_RADIUS) pressers.add(p.seg);
      }
    }
    for (const p of pressers) out.push({ type: 'pressure', seg: p, team: team[p], t: s.start, x: s.x0, y: s.y0, opponent: s.seg });
    const n = spells[i + 1];
    if (!n || n.shot !== s.shot || n.start - s.end > MAX_PASS_FLIGHT_S || n.seg === s.seg) return;
    const gap = n.start - s.end, length = Math.hypot(n.x0 - s.x1, n.y0 - s.y1);
    if (length / Math.max(gap, 1 / sampleHz) > MAX_BALL_SPEED) return;
    const forward = (n.x0 - s.x1) * sign;
    const base = { seg: s.seg, team: s.team, t: s.end, x: s.x1, y: s.y1, endX: n.x0, endY: n.y0, length, forward,
      progressive: !!sign && forward >= PROGRESSIVE, long: length >= LONG_PASS };
    if (n.team === s.team) { out.push({ type: 'pass', outcome: 'complete', receiver: n.seg, ...base }); return; }
    const a = where(s.seg, n.startS), c = where(n.seg, n.startS);
    const contact = a && c ? Math.hypot(a.x - c.x, a.y - c.y) : Infinity;
    if (!(gap <= TACKLE_MAX_GAP_S && contact <= TACKLE_RADIUS)) {
      const clearance = length >= 20 && sign && ((sign > 0 && s.x1 <= 35) || (sign < 0 && s.x1 >= 70));
      out.push({ type: clearance ? 'clearance' : 'pass', outcome: clearance ? 'cleared' : 'intercepted', receiver: null, ...base });
      const before = b.filter((q) => q.shot === s.shot && q.s < n.startS && q.s >= n.startS - 3 && Number.isFinite(q.speed)).map((q) => q.speed).sort((p, q) => p - q);
      if (length >= INTERCEPT_MIN_FLIGHT && before.length && before[before.length >> 1] >= INTERCEPT_MIN_SPEED) {
        out.push({ type: 'interception', seg: n.seg, team: n.team, t: n.start, x: n.x0, y: n.y0, opponent: s.seg });
      }
    }
    out.push({ type: 'recovery', seg: n.seg, team: n.team, t: n.start, x: n.x0, y: n.y0, opponent: s.seg });
  });
  out.sort((p, q) => p.t - q.t);
  return { events: out, spells, possession: b };
}
