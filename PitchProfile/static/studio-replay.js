import { runningHTML } from './studio-playerstats.js';
import {
  el,
  esc,
  colour,
  icon,
  clock,
  number,
  pct,
  eventName,
  teamName,
  swatch,
} from './studio-views.js';

// Time windows are indexed once, then read synchronously from the video clock.
// An empty sample deliberately clears the last-known positions after a cut.
export class FrameStore {
  constructor(match, refresh, onError) {
    this.match = match;
    this.refresh = refresh;
    this.onError = onError;
    this.windows = new Map();
    this.pending = new Set();
    this.failed = new Map();
    this.controller = new AbortController();
  }
  close() {
    this.controller.abort();
  }
  async load(index, mode) {
    const key = index + ':' + mode;
    if (
      this.windows.has(key) ||
      this.pending.has(key) ||
      Date.now() - (this.failed.get(key) || 0) < 5000
    )
      return;
    this.pending.add(key);
    try {
      const r = await fetch(
        '/api/studio/matches/' +
          encodeURIComponent(this.match.id) +
          '/frames?window=' +
          index +
          '&raw=' +
          (mode === 'raw' || mode === 'all') +
          '&spatial=' +
          (mode === 'spatial' || mode === 'all'),
        { signal: this.controller.signal },
      );
      if (!r.ok) throw Error('Could not load tracking at this time.');
      const data = await r.json(),
        samples = new Map();
      for (const channel of ['players', 'ball', 'detections', 'calibration']) {
        for (const row of data[channel]) {
          const tick = Math.round(row[0] * this.match.sampling_hz);
          let sample = samples.get(tick);
          if (!sample) {
            sample = { players: [], detections: [], ball: null, rawAvailable: data.raw_available };
            samples.set(tick, sample);
          }
          if (channel === 'ball' || channel === 'calibration') sample[channel] = row;
          else sample[channel].push(row);
        }
      }
      this.windows.set(key, { samples, rawAvailable: data.raw_available });
      if (this.windows.size > 6) this.windows.delete(this.windows.keys().next().value);
      this.refresh();
    } catch (err) {
      if (!this.controller.signal.aborted) {
        this.failed.set(key, Date.now());
        this.onError(err.message);
      }
    } finally {
      this.pending.delete(key);
    }
  }
  at(t, mode, playing) {
    const tick = Math.round(t * this.match.sampling_hz);
    const index = Math.floor(tick / this.match.sampling_hz / 12);
    this.load(index, mode);
    if (playing && t > index * 12 + 8 && (index + 1) * 12 < this.match.duration_seconds)
      this.load(index + 1, mode);
    const window = this.windows.get(index + ':' + mode);
    return window
      ? window.samples.get(tick) || {
          players: [],
          detections: [],
          ball: null,
          rawAvailable: window.rawAvailable,
        }
      : null;
  }
  trail(t, mode, selected) {
    const hz = this.match.sampling_hz,
      end = Math.round(t * hz);
    const ball = [],
      player = [];
    let lastBall = null,
      lastPlayer = null,
      followBall = true,
      followPlayer = !!selected;
    for (let tick = end; tick >= Math.max(0, end - Math.floor(3 * hz)); tick--) {
      const index = Math.floor(tick / hz / 12);
      const window = this.windows.get(index + ':' + mode);
      if (!window) {
        this.load(index, mode);
        break;
      }
      const frame = window.samples.get(tick);
      const b = frame?.ball,
        p = selected && frame?.players.find((row) => row[1] === selected);
      if (
        !b ||
        !validPoint(b[1], b[2]) ||
        b[5] ||
        b[6] == null ||
        (lastBall && (b[6] !== lastBall[6] || b[7] !== lastBall[7]))
      )
        followBall = false;
      if (!p || !validPoint(p[2], p[3]) || p[9] == null || (lastPlayer && p[9] !== lastPlayer[9]))
        followPlayer = false;
      if (followBall) {
        ball.push([b[1], b[2]]);
        lastBall = b;
      }
      if (followPlayer) {
        player.push([p[2], p[3]]);
        lastPlayer = p;
      }
      if (!followPlayer && !followBall) break;
    }
    return { ball, player };
  }
}

const ns = 'http://www.w3.org/2000/svg';
function svg(tag, attrs) {
  const node = document.createElementNS(ns, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  return node;
}
export const validPoint = (x, y) =>
  Number.isFinite(x) && Number.isFinite(y) && x >= 0 && x <= 105 && y >= 0 && y <= 68;
function hull(points) {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  function edge(list) {
    const result = [];
    for (const p of list) {
      while (result.length >= 2) {
        const [a, b] = result.slice(-2);
        if ((b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])) break;
        result.pop();
      }
      result.push(p);
    }
    return result.slice(0, -1);
  }
  return [...edge(sorted), ...edge(sorted.reverse())];
}
export function mappedPlayers(frame) {
  const best = new Map();
  for (const r of frame?.players || []) {
    if (validPoint(r[2], r[3]) && (!best.has(r[1]) || r[8] > best.get(r[1])[8])) best.set(r[1], r);
  }
  return [...best.values()];
}
function boardLayers(m, rows, frame, options, trails, pass) {
  const shapes = [],
    teams = [];
  for (const k of ['A', 'B']) {
    const pts = rows.filter((r) => m.players[r[1]]?.team_key === k).map((r) => [r[2], r[3]]);
    if (options.shape && pts.length >= 3) {
      const boundary = hull(pts);
      if (boundary.length >= 3)
        shapes.push(
          `<polygon points="${boundary.join(' ')}" stroke="${colour(k)}" fill="${colour(k)}" fill-opacity=".13" stroke-opacity=".8" stroke-width=".43"/>`,
        );
    }
    const spread = (axis) => Math.max(...pts.map((p) => p[axis])) - Math.min(...pts.map((p) => p[axis]));
    const attack = m.teams?.[k]?.attacks;
    const direction =
      attack === 'right' ? 'Attacks right' : attack === 'left' ? 'Attacks left' : 'Direction unknown';
    teams.push(
      `<div><strong>${swatch(k)}${esc(teamName(m, k))}</strong><span>${direction} · ${frame ? pts.length : '—'} visible</span><small>${pts.length > 1 ? number(spread(1)) + ' × ' + number(spread(0)) + ' m' : '—'} <span>width × depth</span></small></div>`,
    );
  }
  el('team-shapes').innerHTML = shapes.join('');
  el('board-teams').innerHTML = teams.join('');
  el('map-thirds').setAttribute('visibility', options.thirds ? 'visible' : 'hidden');
  const paths = [],
    key = [];
  const b = frame?.ball;
  if (shapes.length) key.push('Outline = visible team shape');
  if (b && validPoint(b[1], b[2])) key.push(b[5] ? 'Ball estimated' : 'Ball observed');
  else key.push(frame ? 'Ball position unavailable' : 'Loading ball position');
  if (options.paths) {
    for (const [points, tint, label] of [
      [trails?.ball, '#f5f8ea', 'Ball trail'],
      [trails?.player, '#d0ff85', 'Player trail'],
    ]) {
      if (points?.length > 1) {
        paths.push(
          `<polyline points="${points.join(' ')}" fill="none" stroke="${tint}" stroke-width=".7" opacity=".78"/>`,
        );
        key.push(label + ' ≤3s');
      }
    }
    if (pass && frame && rows.length) {
      paths.push(
        `<path d="M${pass.x} ${pass.y} L${pass.end_x} ${pass.end_y}" stroke="#ffdc83" stroke-width=".65" stroke-dasharray="1.4 1" fill="none"/><circle cx="${pass.end_x}" cy="${pass.end_y}" r="1" fill="none" stroke="#ffdc83" stroke-width=".5"/>`,
      );
      key.push(`<span class="pass-key">Pass · ${clock(pass.time_s)}</span>`);
    }
  }
  el('map-paths').innerHTML = paths.join('');
  el('board-key').innerHTML = key.join(' <span aria-hidden="true">·</span> ');
}
export function mapFrame(m, frame, selected, options, trails, pass, t) {
  const layer = el('dots'),
    seen = new Set(),
    previous = new Map([...layer.children].map((n) => [n.dataset.player, n]));
  const valid = mappedPlayers(frame);
  boardLayers(m, valid, frame, options, trails, pass);
  valid.forEach(([, id, x, y]) => {
    if (seen.has(id)) return;
    seen.add(id);
    const p = m.players[id];
    if (!p) return;
    let dot = previous.get(id);
    if (!dot) {
      dot = svg('g', {
        class: 'map-player',
        role: 'button',
        tabindex: '0',
        'data-player': id,
        'aria-label': 'Inspect ' + p.name,
      });
      const title = svg('title', {});
      title.textContent = p.name;
      const text = svg('text', { y: '.72' });
      text.textContent = p.jersey ?? '';
      dot.append(
        title,
        svg('circle', { r: 3.3, fill: 'transparent' }),
        svg('circle', { class: 'ring', r: 2.7 }),
        svg('circle', {
          class: 'target',
          r: 1.88,
          fill: colour(p.team_key),
          stroke: '#101c22',
          'stroke-width': '.38',
        }),
        text,
      );
      layer.append(dot);
    }
    dot.setAttribute('transform', `translate(${x} ${y})`);
    dot.setAttribute('aria-pressed', String(id === selected));
    dot.querySelector('.ring').style.display = id === selected ? '' : 'none';
  });
  previous.forEach((node, id) => {
    if (!seen.has(id)) node.remove();
  });
  const b = frame?.ball;
  el('ball-dot').innerHTML =
    b && validPoint(b[1], b[2])
      ? `<circle cx="${b[1]}" cy="${b[2]}" r="1.2" fill="${b[5] ? 'none' : '#fff'}" stroke="${b[5] ? '#fff' : '#28322d'}" stroke-width=".5"/>`
      : '';
  el('map-count').textContent = clock(t) + ' · ' + (frame ? seen.size + ' visible' : 'Loading tracks');
  el('map-empty').hidden = !!seen.size;
  el('map-empty').textContent = frame ? 'No mapped players in this frame' : 'Loading tracking…';
}

export function drawOverlay(m, frame, tab, enabled, selected, action, layers = {}) {
  // In the combined view every group can be switched off: A boxes and ball, B pitch lines and team colours,
  // C numbers and names, D event highlights, E speed labels. A single group's own page always draws that group.
  const combined = tab === 'all';
  const on = (k) => !combined || layers[k] !== false;
  const drawn = { boxes: 0, labels: 0, dots: 0, pitch: false, ball: false };
  const canvas = el('boxes'),
    video = el('video'),
    ctx = canvas.getContext('2d');
  const cw = canvas.clientWidth,
    ch = canvas.clientHeight,
    dpr = window.devicePixelRatio || 1;
  if (!cw || !ch) return drawn;
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);
  if (!m || !enabled || !frame || !m.width || !m.height) return drawn;
  const ratio = (video.videoWidth || m.width) / (video.videoHeight || m.height);
  const w = Math.min(cw, ch * ratio),
    h = w / ratio,
    sx = w / m.width,
    sy = h / m.height;
  ctx.translate((cw - w) / 2, (ch - h) / 2);
  if (frame.calibration && on('B')) {
    const H = frame.calibration[1];
    ctx.lineWidth = tab === 'B' ? 1.8 : 1;
    ctx.strokeStyle = tab === 'B' ? '#d6fc86' : '#d1ff926e';
    ctx.setLineDash(tab === 'B' ? [] : [4, 5]);
    for (const line of m.markings) {
      let connected = false;
      ctx.beginPath();
      for (const [x, y] of line) {
        const z = H[6] * x + H[7] * y + H[8];
        const u = ((H[0] * x + H[1] * y + H[2]) * sx) / z,
          v = ((H[3] * x + H[4] * y + H[5]) * sy) / z;
        if (!Number.isFinite(u + v) || Math.abs(u) > 4 * w || Math.abs(v) > 4 * h) {
          connected = false;
          continue;
        }
        if (connected) ctx.lineTo(u, v);
        else ctx.moveTo(u, v);
        connected = true;
      }
      ctx.stroke();
      if (connected) drawn.pitch = true;
    }
    ctx.setLineDash([]);
  }
  function box(x, y, bw, bh, tint, label, active = false, outline = true) {
    if (![x, y, bw, bh].every(Number.isFinite)) return;
    x *= sx;
    y *= sy;
    bw *= sx;
    bh *= sy;
    const c = Math.min(6, bw / 2, bh / 2);
    if (outline) drawn.boxes++;
    if (label) drawn.labels++;
    ctx.strokeStyle = tint;
    ctx.lineWidth = active ? 2 : 1.3;
    ctx.beginPath();
    for (const [a, b, hdir, vdir] of outline ? [
      [x, y, 1, 1],
      [x + bw, y, -1, 1],
      [x, y + bh, 1, -1],
      [x + bw, y + bh, -1, -1],
    ] : []) {
      ctx.moveTo(a + hdir * c, b);
      ctx.lineTo(a, b);
      ctx.lineTo(a, b + vdir * c);
    }
    ctx.stroke();
    if (label) {
      ctx.font = '600 10px Consolas, monospace';
      const width = ctx.measureText(label).width + 6;
      const labelX = Math.max(0, Math.min(w - width, x));
      ctx.fillStyle = '#12191be8';
      ctx.fillRect(labelX, Math.max(0, y - 13), width, 12);
      ctx.fillStyle = tint;
      ctx.fillText(label, labelX + 3, Math.max(10, y - 4), w - 6);
    }
  }
  if (tab === 'all' && frame.rawAvailable && on('A')) {
    frame.detections.forEach(([, , , x, y, bw, bh]) => box(x, y, bw, bh, '#e4e8ea80', ''));
  }
  if (tab === 'A' && frame.rawAvailable) {
    frame.detections.forEach(([, id, cls, x, y, w, h, conf]) =>
      box(
        x,
        y,
        w,
        h,
        '#c4f775',
        id + ' ' + ({ 1: 'GK', 2: 'P', 3: 'REF' }[cls] || '') + ' ' + pct(conf),
      ),
    );
  } else {
    for (const [, id, px, py, x, y, bw, bh, conf] of frame.players) {
      const p = m.players[id];
      if (!p) continue;
      const tint = selected === id ? '#c6ff6d' : combined && !on('B') ? '#e4e8eacc' : colour(p.team_key);
      if (tab === 'B') {
        if (!validPoint(px, py)) continue;
        ctx.fillStyle = tint;
        ctx.beginPath();
        ctx.arc((x + bw / 2) * sx, (y + bh) * sy, 3, 0, 2 * Math.PI);
        ctx.fill();
      } else {
        const acting = action?.identity === id && on('D');
        if (tab === 'D' && !acting && id !== selected) continue;
        let label = p.jersey != null && on('C') ? '#' + p.jersey : '';
        if (tab === 'A') label = pct(conf);
        if (tab === 'C' || (id === selected && !combined)) label = p.name;
        if (tab === 'E' && Number.isFinite(p.physical?.top_speed_kmh))
          label = number(p.physical.top_speed_kmh, 1) + ' km/h peak';
        if (combined && (acting || id === selected)) {
          const parts = [];
          if (on('C')) parts.push(p.name);
          if (on('E') && Number.isFinite(p.physical?.top_speed_kmh))
            parts.push('peak ' + number(p.physical.top_speed_kmh, 1) + ' km/h');
          label = parts.join(' · ');
        }
        if (acting && ['centre', 'D', 'all'].includes(tab))
          label = (combined && label ? label + ' · ' : '') + eventName(action);
        const outline = !combined || on('A') || id === selected || acting;
        if (combined && !outline && on('B') && validPoint(px, py)) {
          // boxes are off but pitch & teams are on: a team-coloured dot at the feet, as on the pitch page
          ctx.fillStyle = tint;
          ctx.beginPath();
          ctx.arc((x + bw / 2) * sx, (y + bh) * sy, 3, 0, 2 * Math.PI);
          ctx.fill();
          drawn.dots++;
        }
        if (!outline && !label) continue;
        box(x, y, bw, bh, tint, label, id === selected || acting, outline);
      }
    }
  }
  const b = frame.ball;
  if (b && Number.isFinite(b[3]) && Number.isFinite(b[4]) && on('A')) {
    ctx.strokeStyle = '#eaff90';
    ctx.lineWidth = 1.6;
    ctx.setLineDash(b[5] ? [2, 2] : []);
    ctx.beginPath();
    ctx.arc(b[3] * sx, b[4] * sy, 6, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    drawn.ball = true;
  }
  return drawn;
}

// The jump lands a frame after the action, so that action counts as reached and the next press moves on
const momentButton = (label, e, stampOf, none) =>
  e
    ? `<button data-jump="${(e.time_s + 0.04).toFixed(3)}" title="${esc(label + ' · ' + stampOf(e))}">${label} · ${esc(stampOf(e))}</button>`
    : `<button disabled>${none}</button>`;
export function profileCard(m, id, expanded, frame, latest, next, t, running = null, before = null) {
  const p = m.players[id];
  if (!p)
    return (
      '<div class="profile-hint">' + icon('pointer') + 'Select a player on the pitch to inspect</div>'
    );
  const visible = frame?.players.some((r) => r[1] === id);
  const stampOf = (e) =>
    clock(e.time_s) + ' · ' + (e.receiver_identity === id && e.identity !== id ? 'Received pass' : eventName(e));
  const stamp = latest ? stampOf(latest) : '';
  const status =
    latest && t - latest.time_s <= 3
      ? stamp
      : visible
        ? 'Visible in this frame'
        : 'Outside the current view';
  let html = `<button class="profile-open" aria-expanded="${expanded}"><span class="avatar" style="--team:${colour(p.team_key)}">${p.jersey != null ? '#' + esc(p.jersey) : icon('identity')}</span><span><strong>${esc(p.name)}</strong><small>${esc(status)}</small></span>${icon('chevron')}</button>`;
  if (expanded) {
    const rows = mappedPlayers(frame),
      current = rows.find((r) => r[1] === id);
    if (current) {
      const [, , x, y] = current,
        direction = m.teams?.[p.team_key]?.attacks;
      const third = Math.min(2, Math.floor(x / 35));
      const zone =
        direction === 'right' || direction === 'left'
          ? ['Defensive', 'Middle', 'Attacking'][direction === 'right' ? third : 2 - third]
          : ['Left', 'Middle', 'Right'][third];
      const opponents = rows.filter(
        (r) => ['A', 'B'].includes(m.players[r[1]]?.team_key) && m.players[r[1]].team_key !== p.team_key,
      );
      const nearest = opponents
        .map((r) => ({ name: m.players[r[1]].name, d: Math.hypot(x - r[2], y - r[3]) }))
        .sort((a, b) => a.d - b.d)[0];
      html += `<div class="profile-location"><strong>${zone} third</strong><span>${number(x, 1)}, ${number(y, 1)} m</span>${nearest ? '<small>Nearest mapped opponent · ' + esc(nearest.name) + ' · ' + number(nearest.d, 1) + ' m</small>' : '<small>No opponent mapped</small>'}</div>`;
    } else {
      html += '<div class="profile-location idle"><strong>Not on the map right now</strong><span></span><small>His position shows when he is in view</small></div>';
    }
    // "Last" is the action before the one he is on: sitting on an action, a second press goes one further back
    const lastEvent = latest && t - latest.time_s > 0.75 ? latest : before;
    const role = (p.position_group || p.role || 'Player').replace(/_/g, ' ');
    html += `<div class="profile-more"><p>${esc(role)}</p>${running ? runningHTML(running) : `<p>${number(p.visible_seconds == null ? null : p.visible_seconds / 60, 1)} min observed · ${number(p.actions?.passes)} passes · ${number(p.actions?.dribbles)} dribbles · ${number(p.physical?.top_speed_kmh, 1)} km/h peak</p>`}<div class="moment-list">${momentButton('Last', lastEvent, stampOf, 'No earlier action')}${momentButton('Next', next, stampOf, 'No later action')}</div></div>`;
  }
  return html;
}
