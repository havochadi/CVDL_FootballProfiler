import { esc, number, pct, clock, groups, matchTitle, scope } from './studio-views.js';
import * as ch from './studio-charts.js';
import { benchmarks } from './studio-journey.js';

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
const clubName = (r, key) => r.teams?.clubs?.[key] || 'Kit group ' + key;
const dateText = (r) => (r.date || '').slice(0, 10);

/* ---------- shared bits ---------- */
const loading = (text) => `<p class="ins-status" role="status">${esc(text)}</p>`;
const failure = (e) => `<p class="ins-status" role="alert">${esc(e.message || e)}</p>`;
const grid = (cards, cols = 2) => `<div class="ins-grid cols-${cols}">${cards.join('')}</div>`;
const section = (heading, text, body) =>
  `<section class="ins-section"><div class="ins-heading"><h2>${esc(heading)}</h2>${text ? `<p>${esc(text)}</p>` : ''}</div>${body}</section>`;
const more = (label, cards, cols = 2) =>
  cards.length ? `<details class="ins-more"><summary>${esc(label)} <span>${cards.length}</span></summary>${grid(cards, cols)}</details>` : '';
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

/* ---------- one recording ---------- */
const teamColour = (k) => (k === 'A' ? C.a : k === 'B' ? C.b : C.grey);
function teamsLegend(r) {
  return legend([[clubName(r, 'A'), C.a], [clubName(r, 'B'), C.b]]);
}
const sum2 = (arrays) => (arrays[0] || []).map((_, i) => sum(arrays, (a) => a?.[i]));
function playerRows(r, field, limit = 10) {
  return (r.players || [])
    .filter((p) => finite(p[field]) && p[field] > 0)
    .sort((a, b) => b[field] - a[field])
    .slice(0, limit)
    .map((p) => ({ label: p.name || p.id, badge: p.jersey != null ? '#' + p.jersey : '', value: p[field], colour: teamColour(p.team) }));
}
const confidenceLabels = ['0', '.1', '.2', '.3', '.4', '.5', '.6', '.7', '.8', '.9'];

/* Each group gives four headline numbers, the charts worth looking at first, and the rest. */
function sectionA(r, corpus, retrain) {
  const players = continuous(r, 'players_per_minute');
  const cuts = continuous(r, 'cuts_per_minute');
  const classes = [['player', 'Players', C.lime], ['goalkeeper', 'Goalkeepers', C.amber], ['referee', 'Referees', C.grey]].map(([k, label, colour]) => ({ label, value: sum(r.halves, (h) => h.class_counts?.[k]), colour }));
  const old = (retrain.matches || []).find((m) => m.id === r.id);
  const delta = (key, label, format, better = 'high') => {
    const a = old?.before?.[key],
      b = old?.after?.[key];
    if (!finite(a) || !finite(b)) return '';
    const up = better === 'high' ? b >= a : better === 'low' ? b <= a : null;      // null: a score, not a quality: no colour
    return `<div class="ins-delta"><span>${esc(label)}</span><em>${esc(format(a))}</em><i>→</i><strong class="${up === null ? '' : up ? 'up' : 'down'}">${esc(format(b))}</strong></div>`;
  };
  const confidence = card('Detection confidence', 'How sure the detector was about each player box. A tall right-hand side is a confident detector.', ch.columns({ labels: confidenceLabels, series: [{ name: 'Boxes', values: sum2(r.halves.map((h) => h.confidence_hist)), colour: C.blue }], format: fixed(0), title: 'Confidence histogram' }));
  const retrained = old
    ? card('Before and after retraining', 'This recording with the Roboflow detectors, then with the retrained detector. Mean confidence is a score, not accuracy: it fell because the retrained detector is less sure of small, distant players, while it finds more of them and fits its boxes more tightly (EXPERIMENTS.md, E19).', `<div class="ins-deltas">${delta('players_per_frame', 'Players per frame', fixed(1))}${delta('confidence_mean', 'Mean confidence', percent, 'none')}${delta('tracklets', 'Tracklets (fewer is better)', fixed(0), 'low')}${delta('named_share', 'Shirt-number coverage', percent)}</div>`)
    : '';
  return {
    stats: [
      stat('Players per frame', number(metric('ppf').get(r), 1), 'on pitch-view frames'),
      stat('Mean confidence', pct(metric('conf').get(r))),
      stat('Tracklets', number(sum(r.halves, (h) => h.tracklets)), 'mean ' + number(metric('track').get(r), 1) + ' s'),
      stat('Camera cuts', number(sum(r.halves, (h) => h.cuts)), number(sum(r.halves, (h) => h.cuts) / minutesOf(r), 1) + ' per minute'),
    ],
    primary: [
      card('Players found through the match', 'Mean players and goalkeepers per pitch-view frame, minute by minute.', ch.lines({ x: players.x, series: [{ name: 'Players per frame', values: players.values, colour: C.lime }], area: true, yMax: 24, marks: players.markers, xFormat: minuteLabel, height: 220, title: 'Players found per minute' })),
      retrained || confidence,
    ],
    secondary: [
      retrained ? confidence : '',
      card('Size of the players in the picture', 'Box height in pixels. Small players far from the camera are the hardest to detect.', ch.columns({ labels: ['< 40 px', '40–80', '80–150', '150–300', '> 300'], series: [{ name: 'Boxes', values: sum2(r.halves.map((h) => h.height_hist)), colour: C.coral }], format: fixed(0), title: 'Box height histogram' })),
      card('How long each track lasts', 'Tracklets by length. Camera cuts end every track, so most are short.', ch.columns({ labels: ['< 2 s', '2–5 s', '5–10 s', '10–30 s', '> 30 s'], series: [{ name: 'Tracklets', values: sum2(r.halves.map((h) => h.tracklet_hist)), colour: C.teal }], format: fixed(0), title: 'Tracklet length histogram' })),
      card('Camera cuts per minute', 'Each cut restarts the tracker. Replays and close-ups appear as bursts of cuts.', ch.columns({ labels: cuts.x.map(minuteLabel), series: [{ name: 'Cuts', values: cuts.values, colour: C.violet }], format: fixed(0), height: 190, title: 'Cuts per minute' })),
      card('What the detector found', 'Boxes by class over the whole recording.', ch.hbars({ rows: classes, format: fixed(0) })),
      card('This recording against the archive', 'Players found per frame in every match; amber is this one.', histogram(corpus.recordings.map((x) => metric('ppf').get(x)), metric('ppf').get(r), 8, fixed(1), 'This recording')),
    ].filter(Boolean),
  };
}

function sectionB(r, corpus) {
  const fit = continuous(r, 'valid_per_minute');
  const ball = continuous(r, 'ball_per_minute');
  const c = r.teams?.colours || {};
  return {
    stats: [
      stat('Pitch in view', pct(metric('view').get(r)), 'of the recording'),
      stat('Pitch-fit success', pct(metric('fit').get(r)), 'valid fits per attempt'),
      stat('Ball seen', pct(metric('ball').get(r)), 'of pitch-view samples'),
      stat('Kit separation', number(mean(r.teams?.separation || []), 0), 'colour distance between kits'),
    ],
    primary: [
      card('Pitch fit through the match', 'Share of calibration attempts that gave a valid fit, minute by minute. Gaps are close-ups and replays.', ch.lines({ x: fit.x, series: [{ name: 'Valid fits', values: fit.values.map((v) => (finite(v) ? 100 * v : v)), colour: C.lime }], yMax: 100, area: true, marks: fit.markers, format: (v) => v + '%', xFormat: minuteLabel, height: 220, title: 'Pitch fit per minute' })),
      card('The two kits', 'The kit colours the model found. Each player goes to the nearest one; assign teams by hand if they are alike.', `<div class="ins-kitcard"><span class="big-swatch" style="background:${esc(c.A || '#555')}"></span><span class="big-swatch" style="background:${esc(c.B || '#555')}"></span><div><strong>${esc(clubName(r, 'A'))}</strong><small>${esc(c.A || '')}</small></div><div><strong>${esc(clubName(r, 'B'))}</strong><small>${esc(c.B || '')}</small></div></div>${ch.split({ parts: [{ name: clubName(r, 'A'), value: r.identity?.per_team?.A?.visible_s, colour: C.a }, { name: clubName(r, 'B'), value: r.identity?.per_team?.B?.visible_s, colour: C.b }] })}<p class="ch-note">Share of on-screen player time by team.</p>`),
    ],
    secondary: [
      card('Ball seen through the match', 'Share of pitch-view samples with at least one ball candidate.', ch.lines({ x: ball.x, series: [{ name: 'Ball candidate', values: ball.values.map((v) => (finite(v) ? 100 * v : v)), colour: C.amber }], yMax: 100, area: true, marks: ball.markers, format: (v) => v + '%', xFormat: minuteLabel, height: 220, title: 'Ball seen per minute' })),
      card('Possession', 'Share of the possession time the model assigned to each team.', ch.split({ parts: [{ name: clubName(r, 'A'), value: r.stats?.possession?.A, colour: C.a }, { name: clubName(r, 'B'), value: r.stats?.possession?.B, colour: C.b }] })),
      card('Pitch-fit success against the archive', 'Valid fits per attempt in every match; amber is this one.', histogram(corpus.recordings.map((x) => metric('fit').get(x)), metric('fit').get(r), 8, percent, 'This recording')),
      card('Kit separation against the archive', 'Colour distance between the two kits in every match; amber is this one. Small values mean the teams are hard to tell apart by colour.', histogram(corpus.recordings.map((x) => metric('sep').get(x)), metric('sep').get(r), 8, fixed(0), 'This recording')),
    ],
  };
}

function sectionC(r, corpus) {
  const id = r.identity || {};
  const rows = (r.players || []).slice(0, 10).map((p) => ({ label: p.name || p.id, badge: p.jersey != null ? '#' + p.jersey : '?', value: (p.visible_s || 0) / 60, colour: p.jersey != null ? teamColour(p.team) : '#5b6772', note: p.jersey != null ? '' : 'no number' }));
  return {
    stats: [
      stat('Player profiles', number(id.profiles), 'identities linked across cuts'),
      stat('With a shirt number', number(id.with_number), pct(id.profiles ? id.with_number / id.profiles : null)),
      stat('Numbered time', pct(id.named_share), 'of on-screen player time'),
      stat('Goalkeepers', number(id.goalkeepers), 'identified'),
    ],
    primary: [
      card('Who was on screen, and for how long', 'Minutes on screen for the ten most-seen profiles. Grey bars could not be given a number.', ch.hbars({ rows, format: fixed(1) }) + teamsLegend(r)),
      card('Numbers by team', 'Profiles with and without a shirt number.', ch.columns({ labels: [clubName(r, 'A'), clubName(r, 'B')], series: [{ name: 'With a number', values: ['A', 'B'].map((k) => id.per_team?.[k]?.numbered), colour: C.lime }, { name: 'Without', values: ['A', 'B'].map((k) => (id.per_team?.[k]?.profiles || 0) - (id.per_team?.[k]?.numbered || 0)), colour: '#5b6772' }], stacked: true, format: fixed(0), height: 190 }) + legend([['With a number', C.lime], ['Without', '#5b6772']])),
    ],
    secondary: [
      card('Readable views per profile', 'How many thumbnails showed a legible number. Few readable views is why a player stays unnamed.', ch.columns({ labels: ['< 5', '5–9', '10–24', '25–49', '50–99', '100+'], series: [{ name: 'Profiles', values: id.views_hist || [], colour: C.blue }], format: fixed(0), height: 190 })),
      card('How decisive the number votes were', 'Share of a profile’s votes that agreed on its number. Names need a clear majority.', ch.columns({ labels: confidenceLabels, series: [{ name: 'Profiles', values: id.vote_hist || [], colour: C.violet }], format: fixed(0), height: 190 })),
      card('This recording against the archive', 'Shirt-number coverage of on-screen time in every match; amber is this one.', histogram(corpus.recordings.map((x) => x.identity?.named_share), id.named_share, 8, percent, 'This recording')),
    ],
  };
}

function typeRows(r) {
  const order = ['pass', 'carry', 'pressure', 'block', 'header', 'throw_in', 'recovery', 'high_pass', 'interception', 'tackle', 'cross', 'shot'];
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
    .slice(0, 8)
    .map(([k, v]) => ({ label: k.toLowerCase().replace(/^./, (c) => c.toUpperCase()), value: v, colour: C.lime }));
  return {
    stats: [
      stat('Events found', number(ev.total), number(ev.per_minute, 1) + ' per minute'),
      stat('Video-model events', number(video), pct(video / Math.max(1, video + rules)) + ' of all'),
      stat('Rule-based events', number(rules)),
      stat('Credited to a player', pct(ev.credited_share), 'the rest are team-level'),
    ],
    primary: [
      card('Events by type', 'Counts by event type, split by whether the video model or the hand-written rules found them.', typeRows(r)),
      card('Activity through the match', 'Events in each five-minute window, by team.', ch.columns({ labels, series: [{ name: clubName(r, 'A'), values: tl.A || [], colour: C.a }, { name: clubName(r, 'B'), values: tl.B || [], colour: C.b }, { name: 'No team', values: tl.none || [], colour: '#4a5964' }], stacked: true, height: 220, format: fixed(0), labelEvery: 2 }) + legend([[clubName(r, 'A'), C.a], [clubName(r, 'B'), C.b], ['No team', '#4a5964']])),
    ],
    secondary: [
      card('How sure the video model was', 'Scores of every spot it proposed. Most are low and are discarded; the tail on the right becomes events.', ch.columns({ labels: confidenceLabels, series: [{ name: 'Spots', values: ev.spot_hist || [], colour: C.violet }], format: fixed(0), height: 200 })),
      card('Confident video-model spots', 'Spots scoring 0.5 or more, by action.', ch.hbars({ rows: spotRows, format: fixed(0) })),
      card('Events per minute against the archive', 'Amber is this recording.', histogram(corpus.recordings.map((x) => x.events?.per_minute), ev.per_minute, 8, fixed(0), 'This recording')),
    ],
  };
}

function sectionE(r, corpus, retrain, selected) {
  const stats = r.stats || {};
  const zones = ['walk', 'jog', 'run', 'high_speed', 'sprint'];
  const people = (r.players || []).filter((p) => finite(p.distance_m) && finite(p.top_speed_kmh) && p.distance_m > 0);
  const heatOptions = Object.keys(r.heatmaps || {}).map((id) => {
    const p = r.players.find((x) => x.id === id);
    return `<option value="${esc(id)}" ${id === selected ? 'selected' : ''}>${esc((p?.name || id) + (p?.visible_s ? ' · ' + number(p.visible_s / 60, 0) + ' min' : ''))}</option>`;
  });
  const first = selected || Object.keys(r.heatmaps || {})[0];
  const picked = (r.players || []).find((p) => p.id === first);
  return {
    stats: [
      stat('Distance, ' + clubName(r, 'A'), number(stats.distance_km?.A, 1) + ' km', 'seen on screen'),
      stat('Distance, ' + clubName(r, 'B'), number(stats.distance_km?.B, 1) + ' km', 'seen on screen'),
      stat('Sprints', number(stats.sprints), 'at 25.2 km/h or faster'),
      stat('Top speed', number(Math.max(0, ...people.map((p) => p.top_speed_kmh)), 1) + ' km/h', '98th percentile of steps'),
    ],
    primary: [
      card('Distance covered by player', 'Kilometres while on screen for the ten players who covered most.', ch.hbars({ rows: playerRows(r, 'distance_m', 10).map((x) => ({ ...x, value: x.value / 1000 })), format: (v) => number(v, 2) + ' km' }) + teamsLegend(r)),
      card('Time at each speed', 'Minutes on screen in each speed zone, summed over each team’s players.', ch.columns({ labels: zones.map((z) => z.replace('_', ' ')), series: [{ name: clubName(r, 'A'), values: zones.map((z) => (stats.zones?.A?.[z] || 0) / 60), colour: C.a }, { name: clubName(r, 'B'), values: zones.map((z) => (stats.zones?.B?.[z] || 0) / 60), colour: C.b }], format: fixed(0), height: 210 }) + teamsLegend(r)),
    ],
    secondary: [
      card('Where a player was seen', `Positions while on screen, attacking to the right.${picked ? ' ' + (picked.name || picked.id) + '.' : ''}`, `<label class="recording-picker ins-heatpick">Player<select data-heat-player>${heatOptions.join('')}</select></label>${r.heatmaps?.[first] ? ch.pitch({ grid: r.heatmaps[first], title: 'Heatmap of ' + (picked?.name || first) }) : ch.empty('No heatmap saved.')}`, 'wide'),
      card('Distance against top speed', 'One point per player. Fast players who also cover ground sit top right.', ch.scatter({ points: people.map((p) => ({ x: p.distance_m / 1000, y: p.top_speed_kmh, label: p.name || p.id, colour: teamColour(p.team), r: 5 })), xLabel: 'Distance (km)', yLabel: 'Top speed (km/h)', xFormat: fixed(1), yFormat: fixed(0), fit: false, height: 240, unit: 'players' })),
      card('Most sprints', 'Sprints are three steps in a row at 25.2 km/h or more.', ch.hbars({ rows: playerRows(r, 'sprints', 8), format: fixed(0) })),
    ],
  };
}

const sections = { A: sectionA, B: sectionB, C: sectionC, D: sectionD, E: sectionE };
const sectionNames = { A: 'Detection & tracking', B: 'Pitch mapping & teams', C: 'Player identity', D: 'Events', E: 'Statistics' };

async function dashboard(node, id, keys, withPicker, rows) {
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
    const parts = Object.fromEntries(keys.map((k) => [k, sections[k](r, corpus, retrain, selected)]));
    if (keys.length === 1) {
      const p = parts[keys[0]];
      node.innerHTML =
        `<div class="ins-bench"><p>Benchmark results · measured on data the model did not train on</p>${strip(benchmarks[keys[0]].slice(0, 4).map(([n, v, note]) => stat(n, v, note)))}</div>` +
        `<div class="ins-group solo"><h2>This recording</h2><p>${esc(title(r))} · ${clock(r.duration_s)} of footage</p></div>` +
        strip(p.stats) +
        grid(p.primary) +
        more('More charts', p.secondary);
    }
    node.querySelectorAll('[data-heat-player]').forEach((s) => (s.onchange = () => ((selected = s.value), draw())));
  };
  draw();
}

/* ---------- entry point ---------- */
export function modelPage(node, key, m, rows) {
  return dashboard(node, m.id, [key], false, rows);
}
