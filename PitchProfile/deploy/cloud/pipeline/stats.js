/* Per-player and per-team statistics: a port of match_stats.physical (positions smoothed over about a
   second, speed over 0.4 s baselines, steps above 11 m/s dropped) plus the on-ball counts. */

const SMOOTH_S = 1.0, STEP_S = 0.4, MAX_SPEED = 11.0, SPRINT_KMH = 25.2, HIGH_KMH = 19.8;

function physical(track, sampleHz) {
  // track: [{s, x, y}] of one segment in sample order
  const win = Math.max(3, Math.round(SMOOTH_S * sampleHz) | 1), half = win >> 1, stride = Math.max(1, Math.round(STEP_S * sampleHz));
  const sm = [];
  for (let i = 0; i < track.length; i++) {
    const a = track.slice(Math.max(0, i - half), i + half + 1).filter((p) => Math.abs(p.s - track[i].s) <= half);
    if (a.length < half) continue;
    sm.push({ s: track[i].s, x: a.reduce((v, p) => v + p.x, 0) / a.length, y: a.reduce((v, p) => v + p.y, 0) / a.length });
  }
  let distance = 0, seconds = 0, high = 0;
  const speeds = [];
  for (let i = stride; i < sm.length; i += stride) {
    const p = sm[i - stride], q = sm[i];
    if (q.s - p.s !== stride) continue;
    const dt = stride / sampleHz, step = Math.hypot(q.x - p.x, q.y - p.y), v = step / dt;
    if (v > MAX_SPEED) continue;
    distance += step; seconds += dt; speeds.push(v * 3.6);
    if (v * 3.6 >= HIGH_KMH) high += step;
  }
  return { distance, seconds, speeds, high };
}

export function playerStats(players, positions, ev, sampleHz, seenBySeg = {}) {
  // positions: {seg: [{s, x, y}]} ; players from identity.group
  return players.map((p) => {
    let distance = 0, seen = 0, high = 0;
    const speeds = [];
    for (const seg of p.segs) {
      const tr = (positions[seg] || []).filter((q) => Number.isFinite(q.x));
      seen += seenBySeg[seg] ?? (positions[seg] || []).length / sampleHz;
      const ph = physical(tr, sampleHz);
      distance += ph.distance; high += ph.high; speeds.push(...ph.speeds);
    }
    speeds.sort((a, b) => a - b);
    const mine = ev.filter((e) => p.segs.includes(e.seg));
    const count = (type, f = () => true) => mine.filter((e) => e.type === type && f(e)).length;
    const passes = count('pass'), complete = count('pass', (e) => e.outcome === 'complete');
    return {
      key: p.key, team: p.team, number: p.number, role: p.role, seconds: seen, distance, highSpeed: high,
      topSpeed: speeds.length >= 3 ? speeds[Math.min(speeds.length - 1, Math.floor(0.98 * speeds.length))] : null,
      touches: count('touch'), passes, complete, carries: count('carry'), progressive: mine.filter((e) => e.progressive).length,
      interceptions: count('interception'), recoveries: count('recovery'), clearances: count('clearance'), pressures: count('pressure'),
    };
  });
}

export function teamStats(spells, ev, playerRows) {
  const teams = {};
  for (const t of ['A', 'B']) {
    const sp = spells.filter((s) => s.team === t);
    const passes = ev.filter((e) => e.team === t && e.type === 'pass');
    teams[t] = {
      possession: sp.reduce((v, s) => v + (s.end - s.start) + 0.08, 0),
      passes: passes.length, complete: passes.filter((e) => e.outcome === 'complete').length,
      carries: ev.filter((e) => e.team === t && e.type === 'carry').length,
      interceptions: ev.filter((e) => e.team === t && e.type === 'interception').length,
      recoveries: ev.filter((e) => e.team === t && e.type === 'recovery').length,
      pressures: ev.filter((e) => e.team === t && e.type === 'pressure').length,
      distance: playerRows.filter((r) => r.team === t).reduce((v, r) => v + r.distance, 0),
    };
  }
  const total = teams.A.possession + teams.B.possession;
  for (const t of ['A', 'B']) teams[t].share = total ? teams[t].possession / total : null;
  return teams;
}
