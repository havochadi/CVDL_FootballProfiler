export const el = (id) => document.getElementById(id);
export const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
export const number = (v, digits = 0) =>
  Number.isFinite(v) ? v.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—';
export const pct = (v) => (Number.isFinite(v) ? number(v * 100, 1) + '%' : '—');
export const clock = (s) => {
  const t = Math.max(0, Math.floor(s || 0));
  return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
};
export const colour = (team) => ({ A: '#ff9a7e', B: '#72baff' })[team] || '#c8d2cd';
export const eventName = (e) =>
  (e.type || 'action').replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()) +
  (e.confident === false ? ' candidate' : '');
export const scope = (m) =>
  m.scope === 'upload' ? 'Uploaded video' : m.scope === 'half' ? 'Half ' + m.half : 'Full match';
export const dateLabel = (date) =>
  date
    ? new Date(date.slice(0, 10) + 'T12:00:00').toLocaleDateString('en-GB', {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
      })
    : '';
export const matchTitle = (m) =>
  m.fixture_teams?.home && m.fixture_teams.away
    ? m.fixture_teams.home + ' vs ' + m.fixture_teams.away
    : m.title;
export function teamName(m, key) {
  return (
    m.clubs.find((c) => c.id === m.bindings[key])?.name || m.teams?.[key]?.name || key || 'Unassigned'
  );
}
export const swatch = (key) => `<i class="swatch" style="--team:${colour(key)}"></i>`;
const paths = {
  layout: 'M3 4h18v16H3z M8 4v16',
  centre: 'M3 5h18v14H3z M9 22h6 M12 19v3 M8 10l3 3 5-5',
  library: 'M3 7h7l2 2h9v10H3z M4 5V3h6l2 2h7v2',
  performance: 'M3 19h18 M5 16v-4 M10 16V8 M15 16v-6 M20 16V4',
  detect: 'M8 4H4v4 M16 4h4v4 M20 16v4h-4 M8 20H4v-4 M9 9h6v6H9z',
  pitch: 'M2 5h20v14H2z M12 5v14 M2 9h3v6H2 M22 9h-3v6h3 M14.5 12a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0',
  identity: 'M4 4h16v16H4z M8 17c0-5 8-5 8 0 M14.5 9a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0',
  activity: 'M2 12h5l3-8 4 16 3-8h5',
  live: 'M14 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0 M7.8 7.8a6 6 0 0 0 0 8.4 M16.2 7.8a6 6 0 0 1 0 8.4 M4.9 4.9a10 10 0 0 0 0 14.2 M19.1 4.9a10 10 0 0 1 0 14.2',
  stats: 'M4 20V9h4v11 M10 20V4h4v16 M16 20v-8h4v8',
  review: 'M3 5h18v14H3z M7 9h4 M7 13h3 M14 13l2 2 3-4',
  menu: 'M3 6h18 M3 12h18 M3 18h18',
  upload: 'M12 15V3 M7 8l5-5 5 5 M4 14v5h16v-5',
  switch: 'M4 8h15l-3-3 M20 16H5l3 3',
  video: 'M3 6h13v12H3z M16 10l5-3v10l-5-3z',
  layers: 'm12 3 10 5-10 5L2 8z M3 12l9 5 9-5 M3 16l9 5 9-5',
  play: 'm8 4 12 8-12 8z',
  pause: 'M8 5v14 M16 5v14',
  rewind: 'M4 9a8 8 0 1 1 0 6 M4 4v5h5',
  muted: 'M3 9h4l5-4v14l-5-4H3z M16 9l5 6 M21 9l-5 6',
  sound: 'M3 9h4l5-4v14l-5-4H3z M15 8a6 6 0 0 1 0 8 M18 5a10 10 0 0 1 0 14',
  expand: 'M9 3H3v6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6',
  search: 'M16 10a6 6 0 1 1-12 0 6 6 0 0 1 12 0 M15 15l6 6',
  close: 'M5 5l14 14 M19 5 5 19',
  calendar: 'M3 6h18v15H3z M7 3v6 M17 3v6 M3 11h18',
  pin: 'M12 21s7-7 7-12A7 7 0 1 0 5 9c0 5 7 12 7 12z M14 9a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 6v6l4 2',
  pointer: 'm5 3 5 17 3-7 7-3z',
  chevron: 'm6 9 6 6 6-6',
  pass: 'M3 17c4-9 10-10 17-10 M15 3l5 4-4 5',
  ball: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M9 10l3-2 3 2-1 4h-4z',
  score: 'M7 3h10v6a5 5 0 0 1-10 0z M7 5H3v3a4 4 0 0 0 5 4 M17 5h4v3a4 4 0 0 1-5 4 M12 14v5 M8 21h8',
};
export const icon = (key) =>
  `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${paths[key] || paths.activity}"/></svg>`;
export const groups = {
  A: {
    label: 'Detection & tracking',
    icon: 'detect',
    models: 'YOLO26x · BoT-SORT · camera-cut detection',
    title: 'Detection & tracking',
  },
  B: {
    label: 'Pitch mapping',
    icon: 'pitch',
    models: 'HRNetV2-W48 pitch keypoints · homography · kit clustering · ball path',
    title: 'Pitch mapping & spatial grounding',
  },
  C: {
    label: 'Player identity',
    icon: 'identity',
    models: 'CLIP ViT-B/16 · ResNet-34 legibility · PARSeq shirt reader',
    title: 'Player identity',
  },
  D: {
    label: 'Events',
    icon: 'activity',
    models: 'T-DEED action spotting · possession and event rules',
    title: 'Events',
  },
  E: {
    label: 'Statistics',
    icon: 'stats',
    models: 'Trajectory smoothing · speed and sprint rules · observed-time statistics',
    title: 'Statistics & evaluation',
  },
};
export function modelNames(m, key) {
  if (key === 'C' && m.run.identity_readers.length === 1 && m.run.identity_readers[0] === 'legacy') {
    return 'ResNet-34 legibility · PARSeq shirt reader';
  }
  if (key === 'D' && !m.run.spotter)
    return 'Possession and event rules · spotter unavailable in this run';
  return groups[key].models;
}
export const tile = (name, value, note = '') =>
  `<div class="tile"><span>${esc(name)}</span><strong>${esc(value)}</strong>${note ? '<small>' + esc(note) + '</small>' : ''}</div>`;
const head = (title, ico) => `<div class="panel-head"><h2>${icon(ico)}${title}</h2></div>`;

/* Possession spells as running totals, so "how long had each side had the ball by time t" is one binary search.
   spells: [[start_s, end_s, team], ...] sorted by start (possession.json), end = start + the spell's duration. */
export function possessionTimeline(spells) {
  const starts = [], ends = [], teams = [], cumA = [], cumB = [];
  let a = 0, b = 0;
  for (const [start, end, team] of spells || []) {
    starts.push(start); ends.push(end); teams.push(team);
    if (team === 'A') a += end - start; else b += end - start;
    cumA.push(a); cumB.push(b);
  }
  return { starts, ends, teams, cumA, cumB };
}
export function possessionAt(tl, t) {
  let lo = 0, hi = tl.starts.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (tl.starts[mid] <= t) lo = mid + 1; else hi = mid;
  }
  const i = lo - 1;
  if (i < 0) return [0, 0];
  let a = tl.cumA[i], b = tl.cumB[i];
  const unplayed = Math.max(0, tl.ends[i] - Math.max(t, tl.starts[i]));        // the spell in progress counts up to t
  if (tl.teams[i] === 'A') a -= unplayed; else b -= unplayed;
  return [a, b];
}

/* live: null for the whole recording, or { end, t, possession } for the replay up to time t: end = how many events have
   happened, possession = [seconds A, seconds B] or null when this recording has no possession timeline saved. */
export function statistics(m, live = null) {
  if (live === null ? !m.team_stats.length : !m.events.length) {
    return '<p class="stats-note">' +
      (live === null ? 'No saved team estimates for this recording.' : 'No model events recorded for this recording.') +
      '</p>';
  }
  let teams = ['A', 'B'].map((k) => m.team_stats.find((t) => t.team === k) || {});
  const times = teams.map((team) => team.on_ball?.time_on_ball_s);
  const possessionSeconds = times.every(Number.isFinite) ? times[0] + times[1] : null;
  let items = [
    ['Observed possession', 'possession_share'],
    ['Passes', 'passes'],
    ['Shot attempts', 'shots'],
    ['Carries', 'carries'],
  ];
  if (live !== null) {
    // The same four rows as the whole-recording panel, counted from the events up to the playhead, so the last frame
    // of the match shows the whole-recording figures.
    const counts = { A: { pass: 0, shot: 0, carry: 0 }, B: { pass: 0, shot: 0, carry: 0 } };
    for (const e of m.events.slice(0, live.end)) {
      if (counts[e.team] && e.confident !== false && e.type in counts[e.team]) counts[e.team][e.type] += 1;
    }
    const held = live.possession ? live.possession[0] + live.possession[1] : 0;
    teams = ['A', 'B'].map((key, i) => ({
      possession_share: live.possession && held > 0 ? live.possession[i] / held : null,
      on_ball: { passes: counts[key].pass, shots: counts[key].shot, carries: counts[key].carry },
    }));
  }
  return (
    '<div class="stat-legend">' +
    ['A', 'B'].map((k) => `<span>${swatch(k)}Kit group ${k}</span>`).join('') +
    '</div>' +
    items
      .map(([name, key]) => {
        const share = key === 'possession_share';
        const [a, b] = teams.map((t) => (share ? t[key] : t.on_ball?.[key]));
        const bar =
          [a, b].every(Number.isFinite) && a + b > 0
            ? ['A', 'B']
                .map(
                  (k, i) => `<i style="width:${(100 * [a, b][i]) / (a + b)}%;--team:${colour(k)}"></i>`,
                )
                .join('')
            : '';
        return `<div class="stat-row"><div class="stat-values"><b>${share ? pct(a) : number(a, 1)}</b><span>${name}</span><b>${share ? pct(b) : number(b, 1)}</b></div><div class="bar">${bar}</div></div>`;
      })
      .join('') +
    '<p class="stats-note">' +
    (live === null
      ? 'PitchProfile computed these totals from the video using player and ball tracking and action detection.' +
        (possessionSeconds > 0
          ? ' Possession is each group’s share of the ' + clock(Math.round(possessionSeconds)) + ' of possession assigned by the model.'
          : '')
      : 'Up to ' + clock(live.t) + ' of the replay: actions assigned to a kit group so far.' +
        (live.possession
          ? ' Possession is each group’s share of the ' + clock(Math.round(live.possession[0] + live.possession[1])) + ' of possession assigned so far.'
          : ' Possession is not available: this analysis did not save its possession timeline.')) +
    '</p>'
  );
}

export function performance(m) {
  const run = m.run,
    players = Object.values(m.players),
    credited = m.events.filter((e) => e.identity).length;
  const rate = run.wall_s ? run.samples_processed / run.wall_s : null;
  const coverage = [
    ['Pitch view across the video', m.coverage?.pitch_view_share],
    ['Ball seen in pitch-view frames', m.coverage?.ball_observed_share],
    [
      'Profiles with a shirt number',
      players.length ? players.filter((p) => p.jersey != null).length / players.length : null,
    ],
    ['Listed events credited to a player', m.events.length ? credited / m.events.length : null],
  ];
  const bins = Array(48).fill(0);
  m.events.forEach((e) => bins[Math.min(47, Math.floor((48 * e.time_s) / m.duration_seconds))]++);
  const max = Math.max(1, ...bins);
  const spots = m.events.filter((e) => e.model === 'video' && e.confident);
  const measured = players.filter((p) => Number.isFinite(p.physical?.distance_m));
  const rows = [
    ['A', 'Detection throughput', number(rate, 1) + ' samples/s'],
    [
      'B',
      'Calibrated broadcast time',
      m.coverage?.live_seconds == null ? '—' : clock(m.coverage.live_seconds),
    ],
    [
      'C',
      'Profiles with a shirt number',
      players.filter((p) => p.jersey != null).length + ' / ' + players.length,
    ],
    [
      'D',
      'Confident action spots with a player',
      spots.length ? spots.filter((e) => e.identity).length + ' / ' + spots.length : '—',
    ],
    ['E', 'Profiles with a distance estimate', measured.length + ' / ' + players.length],
  ];
  return `<h2 class="perf-top">Match performance</h2><div class="tiles">${tile('Sampled frames', number(run.samples))}${tile('Detection throughput', number(rate, 1), 'samples / second')}${tile('Detection runtime', run.wall_s == null ? '—' : clock(run.wall_s), 'minutes : seconds')}${tile('Camera cuts', number(run.camera_cuts))}</div>
  <div class="perf-grid"><section class="panel">${head('Model coverage', 'performance')}<div class="detail-body">${coverage.map(([label, v]) => `<div class="measure"><div><span>${label}</span><b>${pct(v)}</b></div><div class="measure-track"><i style="width:${Math.max(0, Math.min(100, (v || 0) * 100))}%"></i></div></div>`).join('')}</div></section>
  <section class="panel">${head('Event activity', 'activity')}<div class="detail-body"><small class="muted">Detected events across this replay</small><div class="activity-chart">${bins.map((n, i) => `<button data-jump="${(m.duration_seconds * i) / 48}" style="height:${Math.max(3, (n / max) * 100)}%" aria-label="Review ${clock((m.duration_seconds * i) / 48)}, ${n} events" title="${clock((m.duration_seconds * i) / 48)} · ${n} events"></button>`).join('')}</div><div class="axis"><span>00:00</span><span>${clock(m.duration_seconds)}</span></div><p>Select a time bin to open its footage.</p></div></section></div>
  <section class="panel perf-stages">${head('Performance by segment', 'layers')}<div class="detail-body">${rows.map(([key, label, val]) => `<button class="segment-launch" data-diagnostic="${key}" aria-haspopup="dialog"><span class="stage-key">${key}</span><span class="launch-name"><strong>${esc(groups[key].title)}</strong><small>${esc(modelNames(m, key))}</small></span><span class="launch-value"><b>${esc(val)}</b><small>${esc(label)}</small></span>${icon('performance')}</button>`).join('')}</div></section>
  <p class="performance-note">Coverage and runtime come from this analysis. Measuring accuracy requires labelled ground truth for this match.</p>`;
}
