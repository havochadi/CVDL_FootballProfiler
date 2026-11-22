import {
  esc,
  icon,
  groups,
  tile,
  number,
  pct,
  clock,
  eventName,
  swatch,
  modelNames,
} from './studio-views.js';
import { mappedPlayers, validPoint } from './studio-replay.js';

const average = (values) => {
  const finite = values.filter(Number.isFinite);
  return finite.length ? finite.reduce((a, b) => a + b, 0) / finite.length : null;
};
const rawClass = (cls) => ({ 1: 'Goalkeeper', 2: 'Outfield', 3: 'Referee' })[cls] || 'Other';
const row = (label, value) =>
  `<div class="evidence-row"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
const note = (message) => `<p class="evidence-note">${esc(message)}</p>`;
const units = (value, unit, digits = 1) =>
  Number.isFinite(value) ? number(value, digits) + ' ' + unit : '—';
const grid = (...tiles) => '<div class="tiles">' + tiles.join('') + '</div>';

export function segmentSnapshot(m, frame, t, end, selected) {
  const mapped = mappedPlayers(frame),
    tracks = frame?.players || [],
    detections = frame?.detections || [];
  const visible = [...new Set(tracks.map((r) => r[1]))].filter((id) => m.players[id]);
  const recent = m.events.slice(Math.max(0, end - 3), end).reverse();
  const p = m.players[selected];
  const named = visible.filter((id) => m.players[id].jersey != null);
  const ball = frame?.ball;
  const ballOnPitch = ball && validPoint(ball[1], ball[2]);
  return {
    m,
    frame,
    t,
    end,
    selected,
    p,
    mapped,
    tracks,
    detections,
    visible,
    named,
    recent,
    ball,
    ballOnPitch,
  };
}

export function overview() {
  return `<div class="pipeline-heading"><h2>Live model outputs</h2><span class="mono" id="pipeline-clock"></span></div>
  <div class="pipeline-strip">${Object.entries(groups)
    .map(
      ([k, g]) =>
        `<button data-tab="${k}" class="pipeline-step" title="Inspect ${esc(g.title)}"><span>${icon(g.icon)}${g.label}</span><strong id="signal-${k}">—</strong><small id="signal-note-${k}"></small></button>`,
    )
    .join('')}</div>`;
}

export function updateOverview(s) {
  const { frame, detections, mapped, named, visible, recent, t, end } = s;
  const latest = recent[0];
  const values = {
    A: [frame?.rawAvailable ? number(detections.length) + ' boxes' : '—', 'Raw detections in frame'],
    B: [
      frame ? number(mapped.length) + ' mapped' : '—',
      frame?.calibration ? number(frame.calibration[2]) + ' fit inliers' : 'Pitch coordinates',
    ],
    C: [frame ? named.length + ' / ' + visible.length : '—', 'Visible profiles with a number'],
    D: [latest ? eventName(latest) : '—', latest ? 'Latest at ' + clock(latest.time_s) : 'No event yet'],
    E: [number(end) + ' events', 'Listed through playhead'],
  };
  document.getElementById('pipeline-clock').textContent = clock(t);
  Object.entries(values).forEach(([k, [value, help]]) => {
    document.getElementById('signal-' + k).textContent = value;
    document.getElementById('signal-note-' + k).textContent = help;
  });
}

function detection(s) {
  const raw = s.detections;
  const summary = grid(
    tile('Tracked boxes', s.frame?.rawAvailable ? number(raw.length) : '—'),
    tile('Linked profiles', s.frame ? number(s.visible.length) : '—'),
    tile('Mean box confidence', pct(average(raw.map((r) => r[7])))),
  );
  if (!raw.length)
    return (
      summary +
      note(
        s.frame?.rawAvailable
          ? 'No person boxes at this sample.'
          : 'Raw detector evidence is unavailable at this sample.',
      )
    );
  const totals = [1, 2, 3]
    .map((c) => number(raw.filter((r) => r[2] === c).length) + ' ' + rawClass(c).toLowerCase())
    .join(' · ');
  const table = [...raw]
    .sort((a, b) => b[7] - a[7])
    .slice(0, 4)
    .map((r) => row(r[1] + ' · ' + rawClass(r[2]), pct(r[7])))
    .join('');
  return summary + note(totals) + '<h4>Highest-confidence tracks in frame</h4>' + table;
}
function spatial(s) {
  const fit = s.frame?.calibration,
    b = s.ball;
  const summary = grid(
    tile('Mapped profiles', s.frame ? number(s.mapped.length) : '—'),
    tile('Fit inliers', number(fit?.[2])),
    tile('Reprojection error', units(fit?.[3], 'px', 2)),
  );
  let nearest = null;
  if (s.ballOnPitch && !b[5])
    for (const r of s.mapped) {
      const metres = Math.hypot(r[2] - b[1], r[3] - b[2]);
      if (!nearest || metres < nearest.metres)
        nearest = { name: s.m.players[r[1]]?.name || r[1], metres };
    }
  return (
    summary +
    row(
      'Mapped ball',
      s.ballOnPitch
        ? `${b[5] ? 'Estimated' : 'Observed'} · (${number(b[1], 1)}, ${number(b[2], 1)}) m`
        : 'Unavailable',
    ) +
    row(
      'Nearest mapped player to observed ball',
      nearest ? nearest.name + ' · ' + units(nearest.metres, 'm') : '—',
    ) +
    note(
      'Coordinates use a 105 × 68 metre pitch. Fit error measures the pixel residual of the retained keypoints.',
    )
  );
}
function identity(s) {
  let current = s.selected ? [s.selected, ...s.visible.filter((id) => id !== s.selected)] : s.visible;
  const list = current
    .slice(0, 4)
    .map((id) => {
      const p = s.m.players[id];
      return `<button class="identity-sample" data-player="${esc(id)}"><b>${swatch(p.team_key)}${esc(p.name)}</b>
      <span>${p.automatic_jersey == null ? 'Reader unresolved' : 'Reader #' + esc(p.automatic_jersey)} · ${number(p.readable_views)} readable views</span>
      <small>${esc((p.identity_status || 'unresolved').replace(/_/g, ' '))}${Number.isFinite(p.number_guess_share) ? ' · ' + pct(p.number_guess_share) + ' vote share' : ''}</small></button>`;
    })
    .join('');
  return (
    grid(
      tile('Visible profiles', s.frame ? number(s.visible.length) : '—'),
      tile('Have a shirt number', s.frame ? number(s.named.length) : '—'),
      tile('Profiles in recording', number(Object.keys(s.m.players).length)),
    ) +
    '<h4>Identity evidence for visible or selected players</h4>' +
    (list || note('No linked player in this frame.')) +
    note('Shirt readings and line-up matches accumulate across the recording.')
  );
}
function events(s) {
  const latest = s.recent[0],
    last = latest ? clock(latest.time_s) : '—';
  const list = s.recent
    .map((e) => {
      const who = s.m.players[e.identity]?.name || 'Uncredited';
      const receiver = s.m.players[e.receiver_identity]?.name;
      const source = e.model === 'video' ? 'T-DEED' : 'Possession rules';
      return `<button class="action-evidence" data-jump="${e.time_s}"><time>${clock(e.time_s)}</time><span><b>${esc(eventName(e))}</b>
      <small>${esc(who)}${receiver ? ' to ' + esc(receiver) : ''}</small></span><span>${source}<small>${Number.isFinite(e.score) ? pct(e.score) : esc(e.outcome || '—')}</small></span></button>`;
    })
    .join('');
  return (
    grid(
      tile('Events through playhead', number(s.end)),
      tile('Latest event', last),
      tile('Spotter in run', s.m.run.spotter ? 'Recorded' : 'Unavailable'),
    ) +
    '<h4>Latest model decisions</h4>' +
    (list || note('No listed event has occurred yet.')) +
    note(
      'Video decisions carry spotter scores. Rule events use recorded possession changes and outcomes.',
    )
  );
}
function movement(s, leaders) {
  const p = s.p || leaders[0],
    f = p?.physical;
  if (!p) return note('This recording has no measured player movement.');
  const headline = s.p ? 'Selected profile' : 'Distance leader';
  return (
    '<h4>' +
    headline +
    ' · ' +
    esc(p.name) +
    '</h4>' +
    grid(
      tile(
        'Observed distance',
        units(Number.isFinite(f?.distance_m) ? f.distance_m / 1000 : null, 'km', 2),
      ),
      tile('Peak speed', units(f?.top_speed_kmh, 'km/h')),
      tile('Sprints', number(f?.sprints)),
    ) +
    row('Observed moving time', f?.moving_seconds != null ? clock(f.moving_seconds) : '—') +
    row('Distance per observed minute', units(f?.distance_per_min_m, 'm/min')) +
    row(
      'Passes / carries / shots',
      [p.actions?.passes, p.actions?.carries, p.actions?.shots].map((v) => number(v)).join(' / '),
    ) +
    note('Totals cover the recording. Movement uses continuous, smoothed pitch positions.')
  );
}
export function stageOutput(s, tab, leaders) {
  const render = { A: detection, B: spatial, C: identity, D: events, E: () => movement(s, leaders) };
  const keys = tab === 'all' ? Object.keys(groups) : [tab];
  return keys
    .map((k) => {
      const g = groups[k],
        title = tab === 'all' ? g.title : 'Segment output';
      const awaiting = !s.frame && ['A', 'B', 'C'].includes(k);
      return `<section class="panel segment-panel"><div class="panel-head"><h2>${icon(g.icon)}${esc(title)}</h2><span class="mono">${k === 'E' ? 'Full recording' : clock(s.t)}</span></div>
      <div class="detail-body">${tab === 'all' ? '<p class="segment-models">' + esc(modelNames(s.m, k)) + '</p>' : ''}${awaiting ? note('Loading frame evidence…') : render[k](s)}</div></section>`;
    })
    .join('');
}
