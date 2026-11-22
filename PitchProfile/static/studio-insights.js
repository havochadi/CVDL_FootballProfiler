import { esc, number, pct, clock, groups, matchTitle, scope } from './studio-views.js';
import * as ch from './studio-charts.js';
import { journey, benchmarks } from './studio-journey.js';

const { C, card, stat, legend } = ch;
const finite = (v) => typeof v === 'number' && Number.isFinite(v);
const sum = (rows, f) => rows.reduce((n, r) => n + (finite(f(r)) ? f(r) : 0), 0);
const mean = (values) => {
  const v = values.filter(finite);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};
const fixed = (digits) => (v) => number(v, digits);
const percent = (v) => number(v * 100, 0) + '%';
const percent1 = (v) => number(v * 100, 1) + '%';
const hours = (s) => number(s / 3600, 1) + ' h';
const compact = (v) => (v >= 1e6 ? number(v / 1e6, 2) + ' M' : number(v));

/* ---------- data ---------- */
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw Error((await r.json().catch(() => ({}))).detail || 'The local engine did not answer.');
  return r.json();
}
let corpusRequest = null,
  retrainRequest = null;
const details = new Map();
export function loadCorpus(force = false) {
  if (force || !corpusRequest)
    corpusRequest = getJSON('/api/studio/insights/corpus').catch((e) => ((corpusRequest = null), Promise.reject(e)));
  return corpusRequest;
}
export function loadRetraining() {
  retrainRequest ??= getJSON('/api/studio/insights/retraining').catch(() => ({}));
  return retrainRequest;
}
export function loadDetail(id) {
  if (!details.has(id))
    details.set(
      id,
      getJSON('/api/studio/insights/recordings/' + encodeURIComponent(id)).catch((e) => (details.delete(id), Promise.reject(e))),
    );
  return details.get(id);
}
export const forget = () => {
  corpusRequest = null;
  details.clear();
};

/* ---------- per-recording scalars ---------- */
const halfMean = (r, f) => mean(r.halves.map(f));
const minutesOf = (r) => (r.duration_s || 0) / 60;
export const METRICS = [
  { key: 'ppf', label: 'Players / frame', hint: 'Players and goalkeepers found per pitch-view frame at confidence 0.3 or more', get: (r) => halfMean(r, (h) => h.players_per_frame?.mean), format: fixed(1), better: 'high' },
  { key: 'conf', label: 'Detection confidence', hint: 'Mean confidence of player boxes', get: (r) => halfMean(r, (h) => h.confidence_mean), format: percent, better: 'high' },
  { key: 'track', label: 'Track length (s)', hint: 'Mean length of a tracklet', get: (r) => halfMean(r, (h) => h.tracklet_mean_s), format: fixed(1), better: 'high' },
  { key: 'fit', label: 'Pitch-fit success', hint: 'Share of calibration attempts that gave a valid fit', get: (r) => halfMean(r, (h) => h.pitch?.valid_share), format: percent, better: 'high' },
  { key: 'view', label: 'Pitch in view', hint: 'Share of the recording with a usable pitch view', get: (r) => r.coverage?.pitch_view_share, format: percent, better: 'high' },
  { key: 'ball', label: 'Ball seen', hint: 'Share of pitch-view samples with a ball candidate', get: (r) => halfMean(r, (h) => h.ball_candidate_share), format: percent, better: 'high' },
  { key: 'named', label: 'Shirt numbers', hint: 'Share of on-screen player time carried by profiles with a shirt number', get: (r) => r.identity?.named_share, format: percent, better: 'high' },
  { key: 'events', label: 'Events / min', hint: 'Detected events per minute of footage', get: (r) => r.events?.per_minute, format: fixed(1), better: 'high' },
  { key: 'credit', label: 'Credited to a player', hint: 'Share of events credited to a player', get: (r) => r.events?.credited_share, format: percent, better: 'high' },
  { key: 'sep', label: 'Kit separation', hint: 'Colour distance between the two kit clusters (larger separates the teams more clearly)', get: (r) => mean(r.teams?.separation || []), format: fixed(0), better: 'high' },
  { key: 'speed', label: 'Analysis speed (fps)', hint: 'Samples analysed per second of detector time', get: (r) => (r.run?.wall_s ? r.run.samples / r.run.wall_s : null), format: fixed(1), better: 'high' },
];
const metric = (key) => METRICS.find((m) => m.key === key);
const title = (r) => (r.fixture_teams?.home && r.fixture_teams.away ? r.fixture_teams.home + ' v ' + r.fixture_teams.away : r.title);
const shortTitle = (r) => (r.fixture_teams?.home && r.fixture_teams.away ? r.fixture_teams.home + ' v ' + r.fixture_teams.away : r.title);
const link = (r) => '#performance/' + encodeURIComponent(r.id);
const clubName = (r, key) => r.teams?.clubs?.[key] || 'Kit group ' + key;
const dateText = (r) => (r.date || '').slice(0, 10);

/* ---------- shared bits ---------- */
const loading = (text) => `<p class="ins-status" role="status">${esc(text)}</p>`;
const failure = (e) => `<p class="ins-status" role="alert">${esc(e.message || e)}</p>`;
const grid = (cards, cols = 2) => `<div class="ins-grid cols-${cols}">${cards.join('')}</div>`;
const section = (heading, text, body) =>
  `<section class="ins-section"><div class="ins-heading"><h2>${esc(heading)}</h2>${text ? `<p>${esc(text)}</p>` : ''}</div>${body}</section>`;
const strip = (items, cls = '') => `<div class="ins-stats ${cls}">${items.join('')}</div>`;

function histogram(values, current, bins, format, name, plain = false) {
  const v = values.filter(finite);
  if (!v.length) return ch.empty('No measurements to compare.');
  const lo = Math.min(...v, current ?? Infinity),
    hi = Math.max(...v, current ?? -Infinity);
  const width = (hi - lo) / bins || 1;
  const index = (x) => Math.min(bins - 1, Math.floor((x - lo) / width));
  const others = Array(bins).fill(0),
    here = Array(bins).fill(0);
  v.forEach((x) => (others[index(x)] += 1));
  if (finite(current)) {
    others[index(current)] -= 1;
    here[index(current)] += 1;
  }
  const labels = others.map((_, i) => format(lo + width * i));
  return (
    ch.columns({ labels, series: plain ? [{ name: 'Recordings', values: others, colour: C.lime }] : [{ name: 'Other recordings', values: others, colour: '#4a5964' }, { name: name || 'This recording', values: here, colour: C.amber }], stacked: true, height: 170, format: fixed(0), title: 'Distribution across recordings' }) +
    (plain ? '' : legend([['Other recordings', '#4a5964'], [name || 'This recording', C.amber]]))
  );
}

function continuous(r, key) {
  const halves = r.halves.filter((h) => h[key] || h.pitch?.[key]);
  const values = [],
    markers = [];
  halves.forEach((h, i) => {
    const series = h[key] || h.pitch[key];
    if (i) markers.push({ x: values.length, label: 'Second half' });
    values.push(...series);
  });
  return { values, markers, x: values.map((_, i) => i) };
}
const minuteLabel = (v) => v + '′';

function pickerRow(rows, id) {
  return `<label class="recording-picker">Recording<select data-recording-tab="performance">${rows
    .map((row) => `<option value="${esc(row.id)}" ${row.id === id ? 'selected' : ''}>${esc(matchTitle(row) + ' · ' + scope(row))}</option>`)
    .join('')}</select></label>`;
}

/* ---------- overview ---------- */
function retrainingCards(report) {
  const rows = (report.matches || []).filter((m) => m.before && m.after);
  if (!rows.length) return '';
  const best = (key) => rows.map((m) => ({ label: shortTitle(m), before: m.before[key], after: m.after[key], href: '#performance/' + encodeURIComponent(m.id) }));
  const better = (key) => rows.filter((m) => finite(m.after[key]) && finite(m.before[key]) && m.after[key] > m.before[key]).length;
  const total = rows.length;
  const ppf = best('players_per_frame');
  const names = best('named_share');
  const events = best('events');
  const fewer = rows.filter((m) => m.after.players_per_frame < m.before.players_per_frame - 0.5).map((m) => shortTitle(m));
  const callout = `<div class="ins-callout"><strong>${better('players_per_frame')} of ${total} matches</strong> show more players per frame with the retrained detector; ${fewer.length ? `<strong>${fewer.length} show fewer</strong> (${esc(fewer.join(', '))}), so the gains on the labelled clips did not carry over to every broadcast.` : 'none show fewer.'} Shirt numbers cover more on-screen time in <strong>${better('named_share')} of ${total}</strong>.</div>`;
  return section(
    'What retraining the detector changed',
    `The same ${total} matches analysed before (Roboflow detectors) and after (retrained YOLOv8x), measured from their saved output.`,
    callout +
      grid([
        card('Players found per frame', 'Players and goalkeepers per pitch-view frame, confidence 0.3 or more.', ch.dumbbell({ rows: ppf, format: fixed(1), domain: [0, 20] })),
        card('Shirt-number coverage', 'Share of on-screen player time carried by profiles with a shirt number.', ch.dumbbell({ rows: names, format: percent, domain: [0, 1] })),
        card('Tracking: tracklets per recording', 'Fewer, longer tracks mean fewer breaks to repair. Lower is better.', ch.dumbbell({ rows: best('tracklets'), format: fixed(0), better: 'low' })),
        card('Events detected', 'Events found per recording (video model and rules).', ch.dumbbell({ rows: events, format: fixed(0) })),
      ]),
  );
}

function journeyCards() {
  const x = journey.stages.map((_, i) => i);
  const fmt = (i) => journey.stages[Math.round(i)] || '';
  const series = journey.series.map((s) => ({ name: s.name, values: s.values, colour: s.colour }));
  const experiments = journey.experiments;
  const count = (verdict) => experiments.filter((e) => e.verdict === verdict).length;
  return section(
    'How the models improved over the project',
    'Measured on three unseen FOOTPASS games (2.03 million player samples). Each step is a change recorded in EXPERIMENTS.md.',
    grid([
      card('Accuracy at each stage of the project', 'Share of visible player time and credited actions that were right.', ch.lines({ x, series, yMax: 100, format: (v) => v + '%', xFormat: fmt, height: 250, title: 'Accuracy at each stage' }) + legend(series.map((s) => [s.name, s.colour]))),
      card('Detector and tracker on SoccerNet clips', 'Tracking score (HOTA) after each experiment on the 49 hand-labelled test clips.', ch.hbars({ rows: journey.hota.map((h) => ({ label: h.name, note: h.note, value: h.value, colour: h.colour })), max: 70, format: fixed(1) })),
    ]) +
      card(
        `Sixteen experiments: ${count('adopted')} adopted, ${count('dropped')} dropped, ${count('measured')} measurements`,
        'Every change was measured against the previous version on unseen data before it was kept.',
        `<div class="ins-experiments">${experiments.map((e) => `<div class="exp ${e.verdict}"><b>${esc(e.id)}</b><span><strong>${esc(e.name)}</strong><small>${esc(e.result)}</small></span><em>${e.verdict === 'adopted' ? 'Adopted' : e.verdict === 'dropped' ? 'Not adopted' : 'Measured'}</em></div>`).join('')}</div>`,
        'wide',
      ),
  );
}

export async function overview(node) {
  node.innerHTML = loading('Reading the match archive…');
  let corpus, retrain;
  try {
    [corpus, retrain] = await Promise.all([loadCorpus(), loadRetraining()]);
  } catch (e) {
    node.innerHTML = failure(e);
    return;
  }
  const rs = corpus.recordings;
  const halves = rs.flatMap((r) => r.halves);
  const stats = strip([
    stat('Matches analysed', number(rs.length), number(halves.length) + ' halves, end to end'),
    stat('Footage', hours(sum(rs, (r) => r.duration_s)), 'broadcast video'),
    stat('Frames analysed', compact(sum(halves, (h) => h.samples)), '12.5 per second'),
    stat('Player boxes', compact(sum(halves, (h) => h.boxes)), 'detected and scored'),
    stat('Tracklets', number(sum(halves, (h) => h.tracklets)), 'followed through camera shots'),
    stat('Events found', number(sum(rs, (r) => r.events?.total)), number(sum(rs, (r) => r.events?.spots)) + ' video-model spots'),
    stat('Player profiles', number(sum(rs, (r) => r.identity?.profiles)), number(sum(rs, (r) => r.identity?.with_number)) + ' with a shirt number'),
    stat('Detector time', hours(sum(halves, (h) => h.wall_s)), 'on one RTX 3090'),
  ], 'quad');
  const matrix = ch.heat({
    rows: rs.map((r) => ({ ...r, label: shortTitle(r), href: link(r) })),
    cols: ['ppf', 'view', 'fit', 'ball', 'named', 'credit', 'events'].map((k) => ({ ...metric(k), get: (r) => metric(k).get(r) })),
    sort: 'ppf',
  });
  node.innerHTML =
    stats +
    retrainingCards(retrain) +
    journeyCards() +
    section('Every match at a glance', 'One row per recording and one column per measurement. Open a row to inspect that match model by model.', `<div class="ch-card wide"><div class="ch-body" data-matrix>${matrix}</div></div>`);
  bindHeat(node, rs);
}

function bindHeat(node, rs, keys = ['ppf', 'view', 'fit', 'ball', 'named', 'credit', 'events'], state = { sort: 'ppf', down: true }) {
  const target = node.querySelector('[data-matrix]');
  if (!target) return;
  target.onclick = (e) => {
    const b = e.target.closest('[data-heat-sort]');
    if (!b) return;
    const key = b.dataset.heatSort;
    state.down = state.sort === key ? !state.down : true;
    state.sort = key;
    target.innerHTML = ch.heat({
      rows: rs.map((r) => ({ ...r, label: shortTitle(r), href: link(r) })),
      cols: keys.map((k) => metric(k)),
      sort: key,
      descending: state.down,
    });
  };
}

/* ---------- all matches ---------- */
function eventMix(rs) {
  const types = ['pass', 'carry', 'pressure', 'block', 'header', 'throw_in', 'recovery', 'interception', 'tackle', 'cross', 'shot'];
  const palette = [C.lime, C.blue, C.coral, C.amber, C.violet, C.teal, C.grey, '#e9e47a', '#f08bc2', '#6fa8ff', '#ff6e6e'];
  const totals = rs.map((r) => types.map((t) => (r.events?.by_type?.[t] ? r.events.by_type[t].video + r.events.by_type[t].rules : 0)));
  const share = totals.map((row) => {
    const s = row.reduce((a, b) => a + b, 0) || 1;
    return row.map((v) => (100 * v) / s);
  });
  return (
    ch.columns({ labels: rs.map((r) => (r.fixture_teams?.home || r.title || '').slice(0, 4)), series: types.map((t, k) => ({ name: t.replace('_', ' '), values: share.map((row) => row[k]), colour: palette[k] })), stacked: true, height: 250, format: (v) => number(v, 0) + '%', yMax: 100, title: 'Event mix per match' }) +
    legend(types.map((t, k) => [t.replace('_', ' '), palette[k]]))
  );
}

function kitTable(rs) {
  return `<div class="ins-kits">${[...rs]
    .sort((a, b) => (mean(a.teams?.separation || []) ?? 0) - (mean(b.teams?.separation || []) ?? 0))
    .map((r) => {
      const sep = mean(r.teams?.separation || []);
      const c = r.teams?.colours || {};
      return `<a class="kit" href="${link(r)}"><span class="swatches"><i style="background:${esc(c.A || '#555')}"></i><i style="background:${esc(c.B || '#555')}"></i></span><span class="kit-name">${esc(shortTitle(r))}</span><span class="kit-bar"><em style="width:${Math.min(100, (100 * (sep || 0)) / 80)}%"></em></span><strong>${number(sep, 0)}</strong>${r.teams?.bound ? '' : '<small>no club names</small>'}</a>`;
    })
    .join('')}</div>`;
}

export async function matches(node) {
  node.innerHTML = loading('Reading the match archive…');
  let corpus;
  try {
    corpus = await loadCorpus();
  } catch (e) {
    node.innerHTML = failure(e);
    return;
  }
  const rs = corpus.recordings;
  const keys = METRICS.map((m) => m.key);
  const state = { sort: 'ppf', down: true };
  const options = (selected) => keys.map((k) => `<option value="${k}" ${k === selected ? 'selected' : ''}>${esc(metric(k).label)}</option>`).join('');
  const points = (kx, ky) => rs.map((r) => ({ x: metric(kx).get(r), y: metric(ky).get(r), label: shortTitle(r), href: link(r), colour: r.teams?.bound ? C.lime : C.coral }));
  const drawScatter = (kx, ky) => ch.scatter({ points: points(kx, ky), xLabel: metric(kx).label, yLabel: metric(ky).label, xFormat: metric(kx).format, yFormat: metric(ky).format });
  const bins = (k, n = 8) => histogram(rs.map((r) => metric(k).get(r)), null, n, metric(k).format, 'Recordings', true);
  node.innerHTML =
    strip([
      stat('Recordings', number(rs.length)),
      stat('Players per frame', number(mean(rs.map((r) => metric('ppf').get(r))), 1), 'archive mean'),
      stat('Pitch fit success', pct(mean(rs.map((r) => metric('fit').get(r)))), 'archive mean'),
      stat('Shirt-number coverage', pct(mean(rs.map((r) => metric('named').get(r)))), 'archive mean'),
      stat('Events per minute', number(mean(rs.map((r) => metric('events').get(r))), 1), 'archive mean'),
    ]) +
    section('All measurements, all matches', 'Sort by any column to see which matches the models handled best and worst.', `<div class="ch-card wide"><div class="ch-body" data-matrix>${ch.heat({ rows: rs.map((r) => ({ ...r, label: shortTitle(r), href: link(r) })), cols: METRICS, sort: 'ppf' })}</div></div>`) +
    section(
      'How the measurements relate',
      'Choose two measurements. Each point is a match; coral points have no club names saved.',
      `<div class="ch-card wide"><div class="ins-pick"><label class="recording-picker">Horizontal<select data-axis="x">${options('view')}</select></label><label class="recording-picker">Vertical<select data-axis="y">${options('ppf')}</select></label></div><div class="ch-body" data-scatter>${drawScatter('view', 'ppf')}</div></div>`,
    ) +
    section(
      'Spread across the archive',
      'How the matches are distributed on four measurements.',
      grid([
        card('Players found per frame', 'Matches grouped by mean players per pitch-view frame.', bins('ppf')),
        card('Pitch-fit success', 'Share of calibration attempts that gave a valid pitch fit.', bins('fit')),
        card('Shirt-number coverage', 'On-screen player time carried by numbered profiles.', bins('named')),
        card('Events per minute', 'Events found per minute of footage.', bins('events')),
      ]),
    ) +
    section(
      'What happens in each match',
      'The share of each kind of event, match by match, and how clearly the kits separate the two teams.',
      grid([
        card('Event mix', 'Each column is one match (first letters of the home team).', eventMix(rs)),
        card('Kit separation', 'Larger bars mean the two kit clusters are further apart. Matches with the smallest bars are the ones where team assignment is least reliable.', kitTable(rs)),
      ]),
    );
  bindHeat(node, rs, keys, state);
  const redraw = () => {
    node.querySelector('[data-scatter]').innerHTML = drawScatter(node.querySelector('[data-axis="x"]').value, node.querySelector('[data-axis="y"]').value);
  };
  node.querySelectorAll('[data-axis]').forEach((s) => (s.onchange = redraw));
}

/* ---------- one recording ---------- */
const teamColour = (k) => (k === 'A' ? C.a : k === 'B' ? C.b : C.grey);
function teamsLegend(r) {
  return legend([[clubName(r, 'A'), C.a], [clubName(r, 'B'), C.b]]);
}

function sectionA(r, corpus, retrain) {
  const players = continuous(r, 'players_per_minute');
  const cuts = continuous(r, 'cuts_per_minute');
  const classes = ['player', 'goalkeeper', 'referee'].map((k) => ({ label: k[0].toUpperCase() + k.slice(1) + (k === 'referee' ? 's' : k === 'player' ? 's' : 's'), value: sum(r.halves, (h) => h.class_counts?.[k]), colour: k === 'player' ? C.lime : k === 'goalkeeper' ? C.amber : C.grey }));
  const old = (retrain.matches || []).find((m) => m.id === r.id);
  const delta = (key, label, format, better = 'high') => {
    const a = old?.before?.[key],
      b = old?.after?.[key];
    if (!finite(a) || !finite(b)) return '';
    const up = better === 'high' ? b >= a : b <= a;
    return `<div class="ins-delta"><span>${esc(label)}</span><em>${esc(format(a))}</em><i>→</i><strong class="${up ? 'up' : 'down'}">${esc(format(b))}</strong></div>`;
  };
  const retrained = old
    ? card('Before and after retraining', 'This recording analysed with the Roboflow detectors, then with the retrained YOLOv8x.', `<div class="ins-deltas">${delta('players_per_frame', 'Players per frame', fixed(1))}${delta('confidence_mean', 'Mean confidence', percent)}${delta('tracklets', 'Tracklets (fewer is better)', fixed(0), 'low')}${delta('named_share', 'Shirt-number coverage', percent)}${delta('events', 'Events found', fixed(0))}</div>`)
    : '';
  return [
    strip([
      stat('Players per frame', number(metric('ppf').get(r), 1), 'on pitch-view frames'),
      stat('Mean confidence', pct(metric('conf').get(r))),
      stat('Player boxes', number(sum(r.halves, (h) => h.boxes))),
      stat('Tracklets', number(sum(r.halves, (h) => h.tracklets)), 'mean ' + number(metric('track').get(r), 1) + ' s'),
      stat('Camera cuts', number(sum(r.halves, (h) => h.cuts)), number(sum(r.halves, (h) => h.cuts) / minutesOf(r), 1) + ' per minute'),
      stat('Detector time', r.run?.wall_s ? clock(r.run.wall_s) : '—', number(metric('speed').get(r), 1) + ' samples / s'),
    ]),
    grid([
      card('Players found through the match', 'Mean players and goalkeepers per pitch-view frame, minute by minute.', ch.lines({ x: players.x, series: [{ name: 'Players per frame', values: players.values, colour: C.lime }], area: true, yMax: 24, marks: players.markers, xFormat: minuteLabel, height: 220, title: 'Players found per minute' })),
      card('Detection confidence', 'How sure the detector was about each player box. A tall right-hand side is a confident detector.', ch.columns({ labels: ['0', '.1', '.2', '.3', '.4', '.5', '.6', '.7', '.8', '.9'], series: [{ name: 'Boxes', values: sum2(r.halves.map((h) => h.confidence_hist)), colour: C.blue }], format: fixed(0), title: 'Confidence histogram' })),
      card('Size of the players in the picture', 'Box height in pixels. Small players far from the camera are the hardest to detect.', ch.columns({ labels: ['< 40 px', '40–80', '80–150', '150–300', '> 300'], series: [{ name: 'Boxes', values: sum2(r.halves.map((h) => h.height_hist)), colour: C.coral }], format: fixed(0), title: 'Box height histogram' })),
      card('How long each track lasts', 'Tracklets by length. Camera cuts end every track, so most are short.', ch.columns({ labels: ['< 2 s', '2–5 s', '5–10 s', '10–30 s', '> 30 s'], series: [{ name: 'Tracklets', values: sum2(r.halves.map((h) => h.tracklet_hist)), colour: C.teal }], format: fixed(0), title: 'Tracklet length histogram' })),
      card('Camera cuts per minute', 'Each cut restarts the tracker. Replays and close-ups appear as bursts of cuts.', ch.columns({ labels: cuts.x.map(minuteLabel), series: [{ name: 'Cuts', values: cuts.values, colour: C.violet }], format: fixed(0), height: 190, title: 'Cuts per minute' })),
      card('What the detector found', 'Boxes by class over the whole recording.', ch.hbars({ rows: classes, format: fixed(0) })),
      card('This recording against the archive', 'Players found per frame in every match; amber is this one.', histogram(corpus.recordings.map((x) => metric('ppf').get(x)), metric('ppf').get(r), 8, fixed(1), 'This recording')),
      retrained,
    ]),
  ];
}
const sum2 = (arrays) => (arrays[0] || []).map((_, i) => sum(arrays, (a) => a?.[i]));

function sectionB(r, corpus) {
  const fit = continuous(r, 'valid_per_minute');
  const ball = continuous(r, 'ball_per_minute');
  const c = r.teams?.colours || {};
  const sep = mean(r.teams?.separation || []);
  const rmse = r.halves.map((h) => h.pitch?.rmse_p50).filter(finite);
  return [
    strip([
      stat('Pitch in view', pct(metric('view').get(r)), 'of the recording'),
      stat('Pitch-fit success', pct(metric('fit').get(r)), 'valid fits per attempt'),
      stat('Fit error (median)', number(mean(rmse), 2) + ' px', 'reprojection of the pitch points'),
      stat('Calibrated time', r.coverage?.live_seconds != null ? clock(r.coverage.live_seconds) : '—', 'usable broadcast time'),
      stat('Ball seen', pct(metric('ball').get(r)), 'of pitch-view samples'),
      stat('Kit separation', number(sep, 0), 'colour distance between kits'),
    ]),
    grid([
      card('Pitch fit through the match', 'Share of calibration attempts that produced a valid fit, minute by minute. Gaps are close-ups and replays.', ch.lines({ x: fit.x, series: [{ name: 'Valid fits', values: fit.values.map((v) => (finite(v) ? 100 * v : v)), colour: C.lime }], yMax: 100, area: true, marks: fit.markers, format: (v) => v + '%', xFormat: minuteLabel, height: 220, title: 'Pitch fit per minute' })),
      card('Ball seen through the match', 'Share of pitch-view samples with at least one ball candidate.', ch.lines({ x: ball.x, series: [{ name: 'Ball candidate', values: ball.values.map((v) => (finite(v) ? 100 * v : v)), colour: C.amber }], yMax: 100, area: true, marks: ball.markers, format: (v) => v + '%', xFormat: minuteLabel, height: 220, title: 'Ball seen per minute' })),
      card('The two kits', 'The two kit colours the model found. Teams are assigned by which colour each player is nearest to.', `<div class="ins-kitcard"><span class="big-swatch" style="background:${esc(c.A || '#555')}"></span><span class="big-swatch" style="background:${esc(c.B || '#555')}"></span><div><strong>${esc(clubName(r, 'A'))}</strong><small>${esc(c.A || '')}</small></div><div><strong>${esc(clubName(r, 'B'))}</strong><small>${esc(c.B || '')}</small></div></div>${ch.split({ parts: [{ name: clubName(r, 'A'), value: r.identity?.per_team?.A?.visible_s, colour: C.a }, { name: clubName(r, 'B'), value: r.identity?.per_team?.B?.visible_s, colour: C.b }] })}<p class="ch-note">Share of on-screen player time by team.</p>`),
      card('Possession', 'Share of the possession time the model assigned to each team.', ch.split({ parts: [{ name: clubName(r, 'A'), value: r.stats?.possession?.A, colour: C.a }, { name: clubName(r, 'B'), value: r.stats?.possession?.B, colour: C.b }] })),
      card('Pitch-fit success against the archive', 'Share of calibration attempts with a valid fit in every match; amber is this one.', histogram(corpus.recordings.map((x) => metric('fit').get(x)), metric('fit').get(r), 8, percent, 'This recording')),
      card('Kit separation against the archive', 'Colour distance between the two kits in every match; amber is this one. Small values mean the teams are hard to tell apart by colour.', histogram(corpus.recordings.map((x) => metric('sep').get(x)), metric('sep').get(r), 8, fixed(0), 'This recording')),
    ]),
  ];
}

function playerRows(r, field, format, limit = 14) {
  return (r.players || [])
    .filter((p) => finite(p[field]) && p[field] > 0)
    .sort((a, b) => b[field] - a[field])
    .slice(0, limit)
    .map((p) => ({ label: p.name || p.id, badge: p.jersey != null ? '#' + p.jersey : '', value: p[field], colour: teamColour(p.team), note: '' }));
}

function sectionC(r, corpus) {
  const id = r.identity || {};
  const rows = (r.players || []).slice(0, 16).map((p) => ({ label: p.name || p.id, badge: p.jersey != null ? '#' + p.jersey : '?', value: (p.visible_s || 0) / 60, colour: p.jersey != null ? teamColour(p.team) : '#5b6772', note: p.jersey != null ? '' : 'no number' }));
  const named = corpus.recordings.map((x) => x.identity?.named_share);
  return [
    strip([
      stat('Player profiles', number(id.profiles), 'identities linked across cuts'),
      stat('With a shirt number', number(id.with_number), pct(id.profiles ? id.with_number / id.profiles : null)),
      stat('Numbered time', pct(id.named_share), 'of on-screen player time'),
      stat('Goalkeepers', number(id.goalkeepers), 'identified'),
      stat('Club names', r.teams?.bound ? 'Saved' : 'Not saved', r.teams?.bound ? clubName(r, 'A') + ' / ' + clubName(r, 'B') : 'bind kit groups to clubs'),
    ]),
    grid([
      card('Who was on screen, and for how long', 'Minutes on screen per profile. Grey bars are profiles whose number could not be read.', ch.hbars({ rows, format: fixed(1) }) + teamsLegend(r)),
      card('Numbers by team', 'Profiles with and without a shirt number.', ch.columns({ labels: [clubName(r, 'A'), clubName(r, 'B')], series: [{ name: 'With a number', values: ['A', 'B'].map((k) => id.per_team?.[k]?.numbered), colour: C.lime }, { name: 'Without', values: ['A', 'B'].map((k) => (id.per_team?.[k]?.profiles || 0) - (id.per_team?.[k]?.numbered || 0)), colour: '#5b6772' }], stacked: true, format: fixed(0), height: 190 }) + legend([['With a number', C.lime], ['Without', '#5b6772']])),
      card('Readable views per profile', 'How many thumbnails showed a legible number. Few readable views is why a player stays unnamed.', ch.columns({ labels: ['< 5', '5–9', '10–24', '25–49', '50–99', '100+'], series: [{ name: 'Profiles', values: id.views_hist || [], colour: C.blue }], format: fixed(0), height: 190 })),
      card('How decisive the number votes were', 'Share of a profile’s votes that agreed on its number. Names need a clear majority.', ch.columns({ labels: ['0', '.1', '.2', '.3', '.4', '.5', '.6', '.7', '.8', '.9'], series: [{ name: 'Profiles', values: id.vote_hist || [], colour: C.violet }], format: fixed(0), height: 190 })),
      card('This recording against the archive', 'Shirt-number coverage of on-screen time in every match; amber is this one.', histogram(named, id.named_share, 8, percent, 'This recording')),
    ]),
  ];
}

function typeRows(r) {
  const order = ['pass', 'carry', 'pressure', 'block', 'header', 'throw_in', 'recovery', 'high_pass', 'interception', 'tackle', 'cross', 'shot', 'take_on', 'clearance'];
  const by = r.events?.by_type || {};
  const rows = order.filter((t) => by[t]).map((t) => ({ t, video: by[t].video, rules: by[t].rules }));
  const top = Math.max(1, ...rows.map((x) => x.video + x.rules));
  return `<div class="ins-stacked">${rows
    .map(
      (x) =>
        `<div><span>${esc(x.t.replace('_', ' '))}</span><i><em style="width:${(100 * x.rules) / top}%;background:${C.blue}" title="Rules: ${x.rules}"></em><em style="width:${(100 * x.video) / top}%;background:${C.lime}" title="Video model: ${x.video}"></em></i><strong>${number(x.video + x.rules)}</strong></div>`,
    )
    .join('')}</div>${legend([['Hand-written rules', C.blue], ['T-DEED video model', C.lime]])}`;
}

function sectionD(r, corpus) {
  const ev = r.events || {},
    tl = ev.timeline || {};
  const labels = (tl.A || []).map((_, i) => i * 5 + '′');
  const video = Object.values(ev.by_type || {}).reduce((n, x) => n + x.video, 0),
    rules = Object.values(ev.by_type || {}).reduce((n, x) => n + x.rules, 0);
  const spotRows = Object.entries(ev.spot_labels || {})
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => ({ label: k.toLowerCase().replace(/^./, (c) => c.toUpperCase()), value: v, colour: C.lime }));
  return [
    strip([
      stat('Events found', number(ev.total), number(ev.per_minute, 1) + ' per minute'),
      stat('Video-model events', number(video), pct(video / Math.max(1, video + rules)) + ' of all'),
      stat('Rule-based events', number(rules)),
      stat('Credited to a player', pct(ev.credited_share), 'the rest are team-level'),
      stat('Video-model spots', number(ev.spots), 'before thresholds'),
    ]),
    grid([
      card('Events by type', 'Counts by event type, split by whether the video model or the hand-written rules found them.', typeRows(r)),
      card('Activity through the match', 'Events in each five-minute window, by team.', ch.columns({ labels, series: [{ name: clubName(r, 'A'), values: tl.A || [], colour: C.a }, { name: clubName(r, 'B'), values: tl.B || [], colour: C.b }, { name: 'No team', values: tl.none || [], colour: '#4a5964' }], stacked: true, height: 220, format: fixed(0), labelEvery: 2 }) + legend([[clubName(r, 'A'), C.a], [clubName(r, 'B'), C.b], ['No team', '#4a5964']])),
      card('How sure the video model was', 'Scores of every spot it proposed. Most are low and are discarded; the tail on the right becomes events.', ch.columns({ labels: ['0', '.1', '.2', '.3', '.4', '.5', '.6', '.7', '.8', '.9'], series: [{ name: 'Spots', values: ev.spot_hist || [], colour: C.violet }], format: fixed(0), height: 200 })),
      card('Confident video-model spots', 'Spots scoring 0.5 or more, by action.', ch.hbars({ rows: spotRows, format: fixed(0) })),
      card('Events per minute: this match and the archive', 'Amber is this recording.', histogram(corpus.recordings.map((x) => x.events?.per_minute), ev.per_minute, 8, fixed(0), 'This recording')),
    ]),
  ];
}

function sectionE(r, selected, setSelected) {
  const stats = r.stats || {};
  const zones = ['walk', 'jog', 'run', 'high_speed', 'sprint'];
  const people = (r.players || []).filter((p) => finite(p.distance_m) && finite(p.top_speed_kmh) && p.distance_m > 0);
  const sprinters = playerRows(r, 'sprints', fixed(0), 10);
  const heatOptions = Object.keys(r.heatmaps || {}).map((id) => {
    const p = r.players.find((x) => x.id === id);
    return `<option value="${esc(id)}" ${id === selected ? 'selected' : ''}>${esc((p?.name || id) + (p?.visible_s ? ' · ' + number(p.visible_s / 60, 0) + ' min' : ''))}</option>`;
  });
  const first = selected || Object.keys(r.heatmaps || {})[0];
  const picked = (r.players || []).find((p) => p.id === first);
  return [
    strip([
      stat('Distance, ' + clubName(r, 'A'), number(stats.distance_km?.A, 1) + ' km', 'seen on screen'),
      stat('Distance, ' + clubName(r, 'B'), number(stats.distance_km?.B, 1) + ' km', 'seen on screen'),
      stat('Sprints', number(stats.sprints), 'at 25.2 km/h or faster'),
      stat('Profiles measured', number(stats.measured), 'with a distance estimate'),
      stat('Top speed', number(Math.max(0, ...people.map((p) => p.top_speed_kmh)), 1) + ' km/h', '98th percentile of steps'),
    ]),
    grid([
      card('Distance covered by player', 'Kilometres while on screen; players the camera follows more look like they run further.', ch.hbars({ rows: playerRows(r, 'distance_m', fixed(1), 14).map((x) => ({ ...x, value: x.value / 1000 })), format: (v) => number(v, 2) + ' km' }) + teamsLegend(r)),
      card('Time at each speed', 'Minutes on screen in each speed zone, summed over each team’s players.', ch.columns({ labels: zones.map((z) => z.replace('_', ' ')), series: [{ name: clubName(r, 'A'), values: zones.map((z) => (stats.zones?.A?.[z] || 0) / 60), colour: C.a }, { name: clubName(r, 'B'), values: zones.map((z) => (stats.zones?.B?.[z] || 0) / 60), colour: C.b }], format: fixed(0), height: 210 }) + teamsLegend(r)),
      card('Distance against top speed', 'One point per player. Fast players who also cover ground sit top right.', ch.scatter({ points: people.map((p) => ({ x: p.distance_m / 1000, y: p.top_speed_kmh, label: p.name || p.id, colour: teamColour(p.team), r: 5 })), xLabel: 'Distance (km)', yLabel: 'Top speed (km/h)', xFormat: fixed(1), yFormat: fixed(0), fit: false, height: 240, unit: 'players' })),
      card('Most sprints', 'Sprints are three steps in a row at 25.2 km/h or more.', ch.hbars({ rows: sprinters, format: fixed(0) })),
      card('Where a player was seen', `Positions while on screen, attacking to the right.${picked ? ' ' + (picked.name || picked.id) + '.' : ''}`, `<label class="recording-picker ins-heatpick">Player<select data-heat-player>${heatOptions.join('')}</select></label>${r.heatmaps?.[first] ? ch.pitch({ grid: r.heatmaps[first], title: 'Heatmap of ' + (picked?.name || first) }) : ch.empty('No heatmap saved.')}`, 'wide'),
    ]),
  ];
}

const sections = { A: sectionA, B: sectionB, C: sectionC, D: sectionD, E: sectionE };
const sectionNames = { A: 'Detection & tracking', B: 'Pitch mapping & teams', C: 'Player identity', D: 'Events', E: 'Statistics' };

async function dashboard(node, id, keys, withPicker, rows, wrapTitle) {
  node.innerHTML = loading('Measuring this recording…');
  let r, corpus, retrain;
  try {
    [r, corpus, retrain] = await Promise.all([loadDetail(id), loadCorpus().catch(() => ({ recordings: [] })), loadRetraining()]);
  } catch (e) {
    node.innerHTML = failure(e);
    return;
  }
  let selected = null;
  const draw = () => {
    node.innerHTML =
      (withPicker ? `<div class="ins-top">${pickerRow(rows, id)}<p>${esc(title(r))} · ${esc(dateText(r))} · ${clock(r.duration_s)} of footage</p></div>` : '') +
      (keys.length === 1
        ? `<div class="ins-bench"><p>Benchmark results · measured on data the model did not train on</p>${strip(benchmarks[keys[0]].map(([n, v, note]) => stat(n, v, note)))}</div><div class="ins-group solo"><h2>This recording</h2><p>${esc(title(r))} · ${clock(r.duration_s)} of footage</p></div>`
        : '') +
      keys
        .map((k) => {
          const parts = k === 'E' ? sectionE(r, selected) : sections[k](r, corpus, retrain);
          return (keys.length > 1 ? `<div class="ins-group" id="seg-${k}"><h2><i>${k}</i>${esc(sectionNames[k])}</h2><p>${esc(groups[k].models)}</p></div>` : '') + parts.join('');
        })
        .join('');
    node.querySelectorAll('[data-heat-player]').forEach((s) => (s.onchange = () => ((selected = s.value), draw())));
  };
  draw();
}

/* ---------- entry points ---------- */
export function performance(node, mode, m, rows) {
  if (mode === 'overview') return overview(node);
  if (mode === 'matches') return matches(node);
  const id = m?.id || rows.find((x) => x.scope === 'match')?.id || rows[0]?.id;
  if (!id) {
    node.innerHTML = failure('No analysed recordings are available.');
    return;
  }
  return dashboard(node, id, ['A', 'B', 'C', 'D', 'E'], true, rows);
}

export function modelPage(node, key, m, rows) {
  return dashboard(node, m.id, [key], false, rows);
}
