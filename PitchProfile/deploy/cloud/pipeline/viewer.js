/* Results of the in-browser pipeline: the clip with every model's output drawn on it, a pitch map, the
   event feed, and player and team statistics, all on the video's clock. */
import * as C from './calib.js';
import * as HG from './homography.js';

const FALLBACK = { A: 'rgb(114,186,255)', B: 'rgb(255,154,126)' };
/* A kit's median shirt colour, brightened enough to read on the pitch and the dark page. */
const bright = (rgb) => { const k = 235 / Math.max(60, ...rgb); return `rgb(${rgb.map((v) => Math.round(Math.min(255, v * k))).join(',')})`; };
const ROLE = { goalkeeper: 'rgb(242,177,52)', referee: 'rgb(170,170,170)' };
const EVENT_NAMES = { pass: 'Pass', carry: 'Carry', interception: 'Interception', recovery: 'Recovery', clearance: 'Clearance', pressure: 'Pressure', deflection: 'Deflection' };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}.${Math.floor((t % 1) * 10)}`;

export function show(r, els) {
  const TEAM = { A: r.kits.A ? bright(r.kits.A) : FALLBACK.A, B: r.kits.B ? bright(r.kits.B) : FALLBACK.B };
  const players = new Map(r.players.map((p) => [p.key, p]));
  const label = (key) => {
    const p = players.get(key);
    if (!p) return 'unknown';
    const team = p.team ? `Team ${p.team}` : p.role === 'goalkeeper' ? 'Goalkeeper' : '';
    return p.number !== null ? `${team} #${p.number}` : `${team} · unnamed ${key.split('-u')[1] || ''}`.trim();
  };
  const colourOf = (seg) => {
    const s = r.segInfo.get(seg);
    if (!s) return 'rgb(220,220,220)';
    return ROLE[s.role] || TEAM[s.team] || 'rgb(220,220,220)';
  };
  const lines = C.markings();
  const v = els.video, ov = els.overlay, map = els.map;
  ov.width = r.W; ov.height = r.H;
  const layers = () => Object.fromEntries([...els.layers.querySelectorAll('input')].map((i) => [i.value, i.checked]));

  function drawFrame() {
    const i = Math.max(0, Math.min(r.samples.length - 1, Math.round(v.currentTime * r.hz)));
    const s = r.samples[i], L = layers();
    const g = ov.getContext('2d');
    g.drawImage(v, 0, 0, ov.width, ov.height);
    const lw = Math.max(2, Math.round(r.W / 640));
    g.lineWidth = lw;
    g.font = `bold ${11 + 3 * lw}px system-ui, sans-serif`;
    if (L.pitch && s.H) {
      const toImage = HG.invert(s.H);
      if (toImage) {
        g.strokeStyle = 'rgba(194,243,107,.75)';
        for (const line of lines) {
          g.beginPath();
          let started = false;
          for (const [x, y] of line) {
            const [u, w] = HG.apply(toImage, x, y);
            if (!Number.isFinite(u) || Math.abs(u) > 5 * r.W || Math.abs(w) > 5 * r.H) { started = false; continue; }
            if (!started) { g.moveTo(u, w); started = true; } else g.lineTo(u, w);
          }
          g.stroke();
        }
      }
    }
    if (L.boxes) {
      for (const d of s.people) {
        const seg = r.segOf.get(d.track);
        if (!seg || d.score < 0.3) continue;
        const [x1, y1, x2, y2] = d.box, col = colourOf(seg);
        g.strokeStyle = col; g.fillStyle = col;
        g.strokeRect(x1, y1, x2 - x1, y2 - y1);
        if (L.ids) {
          const p = players.get(r.of[seg]);
          const text = p ? (p.number !== null ? `#${p.number}` : r.segInfo.get(seg)?.role === 'goalkeeper' ? 'GK' : '') : r.segInfo.get(seg)?.role === 'referee' ? 'REF' : '';
          if (text) g.fillText(text, x1, Math.max(14, y1 - 4));
        }
      }
    }
    const b = r.ball[i];
    if (L.ball && b) {
      g.strokeStyle = b.interpolated ? 'rgba(255,230,0,.5)' : 'rgb(255,230,0)';
      g.beginPath(); g.arc(b.cx, b.cy, 9 + lw, 0, 2 * Math.PI); g.stroke();
    }
    if (L.events) {
      const e = r.events.find((q) => q.type !== 'touch' && q.type !== 'pressure' && Math.abs(q.t - s.t) <= 0.6);
      if (e) {
        g.fillStyle = 'rgba(10,12,14,.8)'; g.fillRect(12, 12, 420, 40);
        g.fillStyle = 'rgb(194,243,107)';
        g.fillText(`${EVENT_NAMES[e.type] || e.type}${e.outcome ? ' (' + e.outcome + ')' : ''} · ${label(e.player)}`, 22, 40);
      }
    }
    drawMap(i);
    els.time.textContent = `${clock(v.currentTime)} · frame ${i + 1} of ${r.samples.length}${s.H ? '' : ' · no pitch fit'}`;
  }

  function drawMap(i) {
    const g = map.getContext('2d'), k = map.width / 115, ox = 5 * k, oy = 5 * k;
    g.fillStyle = '#1f3d2b'; g.fillRect(0, 0, map.width, map.height);
    g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1.5;
    for (const line of lines) { g.beginPath(); line.forEach(([x, y], j) => (j ? g.lineTo(ox + x * k, oy + y * k) : g.moveTo(ox + x * k, oy + y * k))); g.stroke(); }
    const s = r.samples[i];
    for (const d of s.people) {
      const seg = r.segOf.get(d.track);
      if (!seg || !d.xy || d.score < 0.3) continue;
      g.fillStyle = colourOf(seg);
      g.beginPath(); g.arc(ox + d.xy[0] * k, oy + d.xy[1] * k, 5, 0, 2 * Math.PI); g.fill();
      const p = players.get(r.of[seg]);
      if (p && p.number !== null) { g.fillStyle = '#fff'; g.font = '10px system-ui'; g.fillText(p.number, ox + d.xy[0] * k + 6, oy + d.xy[1] * k - 5); }
    }
    const b = r.ball[i];
    if (b && Number.isFinite(b.x)) { g.fillStyle = 'rgb(255,230,0)'; g.beginPath(); g.arc(ox + b.x * k, oy + b.y * k, 4, 0, 2 * Math.PI); g.fill(); }
    if (!s.H) { g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(0, 0, map.width, map.height); g.fillStyle = '#ddd'; g.font = '14px system-ui'; g.fillText('No pitch fit in this frame', 16, 26); }
  }

  let raf = 0;
  const end = r.duration;
  const loop = () => {
    if (v.currentTime >= end) { v.pause(); v.currentTime = end - 0.01; }
    drawFrame();
    els.seek.value = String(Math.round((1000 * v.currentTime) / end));
    if (!v.paused) raf = requestAnimationFrame(loop);
  };
  v.onplay = () => { els.play.textContent = 'Pause'; cancelAnimationFrame(raf); loop(); };
  v.onpause = () => { els.play.textContent = 'Play'; };
  v.onseeked = () => { drawFrame(); els.seek.value = String(Math.round((1000 * v.currentTime) / end)); };
  els.play.onclick = () => { if (v.paused) { if (v.currentTime >= end - 0.05) v.currentTime = 0; v.play(); } else v.pause(); };
  els.seek.oninput = () => { v.currentTime = (Number(els.seek.value) / 1000) * end; };
  els.layers.onchange = drawFrame;
  if (v.readyState >= 2) drawFrame(); else v.addEventListener('loadeddata', drawFrame, { once: true });

  // Pitch positions, distances and events all depend on the pitch fit; say so when it rarely succeeded.
  const fitted = r.samples.filter((s) => s.H).length / r.samples.length;
  els.note.hidden = fitted >= 0.5;
  els.note.textContent = `The pitch was fitted on ${Math.round(100 * fitted)}% of frames. Positions, distances, the pitch map and events need the pitch lines in view, so they cover only those frames. Broadcast footage (a high, wide camera) fits on most frames.`;

  // Team summary
  const kit = (t) => `<i class="kit" style="background:${TEAM[t]}"></i>`;
  const dir = (t) => (r.attacks[t] ? (r.attacks[t] > 0 ? 'attacks right →' : '← attacks left') : 'direction unknown');
  const pct = (a, b) => (b ? `${Math.round((100 * a) / b)}%` : '—');
  const T = r.teams;
  els.teams.innerHTML = `<table><thead><tr><th></th><th>${kit('A')}Team A <small>${dir('A')}</small></th><th>${kit('B')}Team B <small>${dir('B')}</small></th></tr></thead><tbody>
    ${[['Possession', pct(T.A.possession, T.A.possession + T.B.possession), pct(T.B.possession, T.A.possession + T.B.possession)],
      ['Passes (completed)', `${T.A.passes} (${T.A.complete})`, `${T.B.passes} (${T.B.complete})`],
      ['Pass accuracy', pct(T.A.complete, T.A.passes), pct(T.B.complete, T.B.passes)],
      ['Carries', T.A.carries, T.B.carries], ['Interceptions', T.A.interceptions, T.B.interceptions],
      ['Recoveries', T.A.recoveries, T.B.recoveries], ['Pressures', T.A.pressures, T.B.pressures],
      ['Distance on screen', `${Math.round(T.A.distance)} m`, `${Math.round(T.B.distance)} m`]]
      .map(([k, a, b]) => `<tr><td>${k}</td><td>${a}</td><td>${b}</td></tr>`).join('')}</tbody></table>`;

  // Player table
  const rows = [...r.rows].sort((a, b) => b.seconds - a.seconds);
  els.players.innerHTML = `<table><thead><tr><th>Player</th><th>On screen</th><th>Distance</th><th>Top speed</th><th>Touches</th><th>Passes</th><th>Carries</th><th>Int.</th><th>Rec.</th><th>Press.</th></tr></thead><tbody>
    ${rows.map((p) => `<tr><td><i class="dot" style="background:${p.role === 'goalkeeper' ? ROLE.goalkeeper : TEAM[p.team] || '#ccc'}"></i>${esc(label(p.key))}${p.role === 'goalkeeper' ? ' <small>GK</small>' : ''}</td>
      <td>${p.seconds.toFixed(1)} s</td><td>${Math.round(p.distance)} m</td><td>${p.topSpeed ? p.topSpeed.toFixed(1) + ' km/h' : '—'}</td>
      <td>${p.touches}</td><td>${p.passes ? `${p.complete}/${p.passes}` : '0'}</td><td>${p.carries}</td><td>${p.interceptions}</td><td>${p.recoveries}</td><td>${p.pressures}</td></tr>`).join('')}</tbody></table>`;

  // Event feed
  const feed = r.events.filter((e) => e.type !== 'touch');
  els.events.innerHTML = feed.length
    ? feed.map((e) => `<button class="ev" data-t="${e.t}"><b>${clock(e.t)}</b> ${EVENT_NAMES[e.type] || e.type}${e.outcome && e.type === 'pass' ? ` <small>${e.outcome}</small>` : ''}<span>${esc(label(e.player))}</span></button>`).join('')
    : '<p class="hint">No events found: the ball was not seen on a player long enough.</p>';
  els.events.onclick = (ev) => { const b = ev.target.closest('[data-t]'); if (b) { v.currentTime = Math.max(0, Number(b.dataset.t) - 0.5); v.play(); } };

  // What ran
  const tm = r.timings;
  els.summary.innerHTML = `<table><tbody>
    <tr><td>A · Detection, cuts, tracking</td><td>${r.samples.length} frames at ${r.hz} a second · ${r.shots} camera shot${r.shots > 1 ? 's' : ''} · ${r.tracks.length} tracklets · detector ${Math.round(r.detMs)} ms a frame</td><td>${tm.track.toFixed(0)} s</td></tr>
    <tr><td>B · Pitch, teams, ball</td><td>${r.fits} of ${r.calibrations} pitch fits valid (keypoint net ${r.calibMs ? Math.round(r.calibMs) + ' ms' : '—'}) · ${Object.keys(r.ball).length} frames with the ball</td><td>${tm.pitch.toFixed(1)} s</td></tr>
    <tr><td>C · Identity</td><td>${r.players.length} players, ${r.players.filter((p) => p.number !== null).length} with a shirt number</td><td>${tm.identity.toFixed(0)} s</td></tr>
    <tr><td>D · Events</td><td>${feed.length} events from ${r.spells.length} possession spells</td><td>${tm.events.toFixed(1)} s</td></tr>
    <tr><td>E · Statistics</td><td>${r.rows.length} players</td><td>${tm.stats.toFixed(1)} s</td></tr>
    <tr><td>Models</td><td>Downloaded and prepared once per visit</td><td>${tm.load.toFixed(0)} s</td></tr></tbody></table>`;
}
