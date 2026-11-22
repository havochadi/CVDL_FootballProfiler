import {
  el,
  esc,
  groups,
  clock,
  number,
  pct,
  tile,
  colour,
  matchTitle,
  modelNames,
  scope,
} from './studio-views.js';

const dialog = el('performance-dialog');
const cache = new WeakMap();
const charts = new Map();
let match = null,
  segment = null,
  inspectedTime = 0;
const teal = '#74d9c1',
  blue = '#84bfff',
  amber = '#f4c680';
const series = (label, color, read) => ({ label, color, read });
const share = (value, total) => (Number.isFinite(value) && total > 0 ? value / total : null);
const nsum = (values) =>
  values.some(Number.isFinite) ? values.reduce((sum, v) => sum + (Number.isFinite(v) ? v : 0), 0) : null;
const asTime = (t) => (t < 1 && t > 0 ? number(t, 2) + 's' : clock(t));
const cards = (...items) => '<div class="diagnostic-metrics">' + items.join('') + '</div>';
const empty = () => '<p class="graph-empty">No measurements recorded for this chart.</p>';
const total = (bins, key) => nsum(bins.map((b) => b[key]));
function spanLabel(bin) {
  return asTime(bin.start) + ' – ' + asTime(bin.end);
}

function bars(title, caption, rows, unit = '') {
  const values = rows.filter((r) => Number.isFinite(r[1]));
  const max = unit === '%' ? 100 : Math.max(1, ...values.map((r) => r[1]));
  return `<section class="graph-card"><h3>${esc(title)}</h3><p>${esc(caption)}</p>${
    values.length
      ? '<div class="bar-series">' +
        values
          .map(
            ([name, value, tint]) =>
              `<div><div class="bar-caption"><span>${esc(name)}</span><b>${number(value, 1)}${unit ? ' ' + esc(unit) : ''}</b></div><div class="graph-rail"><i style="width:${(100 * value) / max}%;background:${tint || teal}"></i></div></div>`,
          )
          .join('') +
        '</div>'
      : empty()
  }</section>`;
}
function timeseries(id, title, caption, bins, lines, unit, fixedMax) {
  const seriesData = lines.map((line) => ({ ...line, values: bins.map(line.read) }));
  const all = seriesData.flatMap((line) => line.values).filter(Number.isFinite);
  const heading = `<h3>${esc(title)}</h3><p>${esc(caption)}</p>`;
  if (!all.length) return '<section class="graph-card">' + heading + empty() + '</section>';
  const max = fixedMax || Math.max(1, Math.ceil(Math.max(...all) * 10) / 10);
  const x = (t) => 42 + (348 * t) / match.duration_seconds,
    y = (v) => 105 - (86 * v) / max;
  const svgLines = seriesData
    .map((line) => {
      let path = '',
        dots = '',
        prev = null;
      line.values.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          prev = null;
          return;
        }
        const b = bins[i],
          px = x((b.start + b.end) / 2),
          py = y(v);
        path +=
          (prev && Math.abs(prev.end - b.start) < 0.01 ? ' L' : ' M') +
          px.toFixed(2) +
          ' ' +
          py.toFixed(2);
        dots += `<circle cx="${px}" cy="${py}" r="2" fill="${line.color}"/>`;
        prev = b;
      });
      return `<path d="${path}" stroke="${line.color}" fill="none" stroke-width="1.9"/>${dots}`;
    })
    .join('');
  charts.set(id, { bins, seriesData, unit, x });
  const axes = [0, 0.5, 1]
    .map(
      (k) =>
        `<line x1="42" x2="390" y1="${y(max * k)}" y2="${y(max * k)}"/><text x="37" y="${y(max * k) + 3}" text-anchor="end">${number(max * k, 1)}</text>`,
    )
    .join('');
  return `<section class="graph-card" data-series="${id}">${heading}<div class="graph-legend">${lines.map((l) => `<span><i style="background:${l.color}"></i>${esc(l.label)}</span>`).join('')}</div>
    <svg viewBox="0 0 400 130" role="img" aria-label="${esc(title)} over replay time"><g class="graph-axis">${axes}<text x="42" y="123">00:00</text><text x="390" y="123" text-anchor="end">${asTime(match.duration_seconds)}</text></g>${svgLines}<line class="graph-cursor" y1="15" y2="106"/></svg>
    <input class="graph-scrub" type="range" aria-label="Inspect ${esc(title)} by time interval" min="0" max="${bins.length - 1}" value="0" step="1">
    <div class="graph-reading"><output></output><button type="button" data-jump="0">View replay</button></div></section>`;
}
function inspect(card) {
  const chart = charts.get(card.dataset.series);
  if (!chart) return;
  const next = chart.bins.findIndex((b) => inspectedTime < b.end);
  const index = next < 0 ? chart.bins.length - 1 : next;
  const b = chart.bins[index],
    x = chart.x((b.start + b.end) / 2),
    marker = card.querySelector('.graph-cursor');
  marker.setAttribute('x1', x);
  marker.setAttribute('x2', x);
  const text = chart.seriesData
    .map(
      (s) =>
        s.label +
        ' ' +
        (Number.isFinite(s.values[index]) ? number(s.values[index], 1) + chart.unit : '—'),
    )
    .join(' · ');
  card.querySelector('output').textContent = spanLabel(b) + ' · ' + text;
  const input = card.querySelector('input');
  input.value = index;
  input.setAttribute('aria-valuetext', spanLabel(b) + ' · ' + text);
  card.querySelector('[data-jump]').dataset.jump = b.start;
}
function inspectTime(t) {
  inspectedTime = t;
  dialog.querySelectorAll('[data-series]').forEach(inspect);
}
function detection(bins) {
  const samples = total(bins, 'samples'),
    boxes = total(bins, 'boxes');
  return (
    cards(
      tile('Logged samples', number(samples)),
      tile('Tracked boxes', number(boxes)),
      tile('Camera cuts', number(match.run.camera_cuts)),
    ) +
    '<div class="diagnostic-graphs">' +
    timeseries(
      'boxes',
      'Tracked people per sample',
      'Mean number of tracker boxes across sampled broadcast frames.',
      bins,
      [series('Boxes', teal, (b) => share(b.boxes, b.samples))],
      '',
    ) +
    timeseries(
      'confidence',
      'Detector confidence',
      'Mean confidence of saved person boxes in each interval.',
      bins,
      [series('Confidence', blue, (b) => (Number.isFinite(b.confidence) ? 100 * b.confidence : null))],
      '%',
      100,
    ) +
    bars('Tracked classes', 'Box observations include repeated sightings of the same track.', [
      ['Outfield players', total(bins, 'outfield'), teal],
      ['Goalkeepers', total(bins, 'keepers'), blue],
      ['Referees', total(bins, 'referees'), amber],
    ]) +
    '</div>'
  );
}
function spatial(bins) {
  const attempts = total(bins, 'attempts'),
    fits = total(bins, 'fits');
  return (
    cards(
      tile('Fit attempts', number(attempts)),
      tile('Accepted fits', number(fits)),
      tile('Acceptance rate', pct(share(fits, attempts))),
    ) +
    '<div class="diagnostic-graphs">' +
    timeseries(
      'fits',
      'Calibration acceptance',
      'Accepted fits as a share of attempted keypoint fits in each interval.',
      bins,
      [
        series('Accepted', teal, (b) => {
          const rate = share(b.fits, b.attempts);
          return rate == null ? null : 100 * rate;
        }),
      ],
      '%',
      100,
    ) +
    timeseries(
      'residual',
      'Reprojection error',
      'Mean pixel residual among accepted fits. Lower values indicate closer alignment.',
      bins,
      [series('Residual', amber, (b) => b.error_px)],
      ' px',
    ) +
    timeseries(
      'inliers',
      'Keypoints supporting each fit',
      'Mean inlier count among accepted homographies.',
      bins,
      [series('Inliers', blue, (b) => b.inliers)],
      '',
    ) +
    bars(
      'Spatial coverage',
      'Pitch-view samples as a share of the full recording, and observed ball samples relative to pitch-view samples.',
      [
        ['Pitch view / all samples', match.coverage?.pitch_view_share, teal],
        ['Observed ball / pitch-view samples', match.coverage?.ball_observed_share, blue],
      ].map(([label, rate, color]) => [label, Number.isFinite(rate) ? 100 * rate : null, color]),
      '%',
    ) +
    '</div>'
  );
}
function identity(people) {
  const readable = people.filter((p) => Number.isFinite(p.readable_views));
  const statuses = new Map();
  people.forEach((p) => {
    const label = (p.identity_status || 'Unknown').replace(/_/g, ' ');
    statuses.set(label, (statuses.get(label) || 0) + 1);
  });
  const ranges = [
    ['0 views', 0, 1],
    ['1–4 views', 1, 5],
    ['5–19 views', 5, 20],
    ['20+ views', 20, Infinity],
  ];
  return (
    cards(
      tile('Player profiles', number(people.length)),
      tile('Reader supplied a number', number(people.filter((p) => p.automatic_jersey != null).length)),
      tile(
        'Reviewed identities',
        number(people.filter((p) => ['confirmed', 'corrected'].includes(p.identity_status)).length),
      ),
    ) +
    '<div class="diagnostic-graphs">' +
    bars(
      'Identity resolution',
      'Final profile status after shirt reading, kit binding, line-up lookup and review.',
      [...statuses].sort((a, b) => b[1] - a[1]),
    ) +
    bars(
      'Readable shirt evidence',
      'Profiles grouped by the number of readable shirt views. ' +
        (people.length - readable.length) +
        ' profiles lack a saved view count.',
      readable.length
        ? ranges.map(([label, min, max]) => [
            label,
            readable.filter((p) => p.readable_views >= min && p.readable_views < max).length,
            blue,
          ])
        : [],
    ) +
    '</div>'
  );
}
function events() {
  const events = match.events,
    video = events.filter((e) => e.model === 'video');
  const accepted = video.filter((e) => e.confident === true);
  const scored = video.filter((e) => Number.isFinite(e.score));
  const bands = [
    ['Below 25%', 0, 0.25],
    ['25–49%', 0.25, 0.5],
    ['50–74%', 0.5, 0.75],
    ['75% and above', 0.75, Infinity],
  ];
  const n = Math.max(1, Math.min(24, Math.ceil(match.duration_seconds / 10)));
  const bins = Array.from({ length: n }, (_, i) => ({
    start: (i * match.duration_seconds) / n,
    end: ((i + 1) * match.duration_seconds) / n,
    video: 0,
    rules: 0,
  }));
  const types = new Map();
  for (const e of events) {
    const b = bins[Math.max(0, Math.min(n - 1, Math.floor((n * e.time_s) / match.duration_seconds)))];
    b[e.model]++;
    const key = (e.type || 'unknown').replace(/_/g, ' ');
    types.set(key, (types.get(key) || 0) + 1);
  }
  return (
    cards(
      tile('Listed events', number(events.length)),
      tile('Confident video spots', number(accepted.length)),
      tile(
        'Confident spots credited',
        pct(share(accepted.filter((e) => e.identity).length, accepted.length)),
      ),
    ) +
    '<div class="diagnostic-graphs">' +
    timeseries(
      'sources',
      'Events by model',
      'Counts per time interval, including video candidates retained in the event feed.',
      bins,
      [
        series('T-DEED', blue, (b) => (match.run.spotter || video.length ? b.video : null)),
        series('Rules', teal, (b) => b.rules),
      ],
      '',
    ) +
    bars(
      'Most frequent actions',
      'Six most frequent action labels in the recording’s event feed.',
      [...types].sort((a, b) => b[1] - a[1]).slice(0, 6),
    ) +
    bars(
      'Video spotter scores',
      'Number of retained video candidates in each score band, including those below the action-specific acceptance threshold.',
      scored.length
        ? bands.map(([label, lo, hi]) => [
            label,
            scored.filter((e) => e.score >= lo && e.score < hi).length,
            blue,
          ])
        : [],
    ) +
    bars(
      'Video attribution',
      'Player credit for video spots that cleared the run’s action threshold.',
      accepted.length
        ? [
            ['Credited to player', accepted.filter((e) => e.identity).length, teal],
            ['Uncredited', accepted.filter((e) => !e.identity).length, amber],
          ]
        : [],
    ) +
    '</div>'
  );
}
function movement(people) {
  const measured = people
    .filter((p) => Number.isFinite(p.physical?.distance_m))
    .sort((a, b) => b.physical.distance_m - a.physical.distance_m);
  const distance = nsum(measured.map((p) => p.physical.distance_m));
  const zones = [
    ['Walking', 'walk'],
    ['Jogging', 'jog'],
    ['Running', 'run'],
    ['High speed', 'high_speed'],
    ['Sprinting', 'sprint'],
  ];
  const observed = people.map((p) => p.physical?.moving_seconds).filter(Number.isFinite);
  const durations = [
    ['Under 1 minute', 0, 60],
    ['1 to under 5 minutes', 60, 300],
    ['5 to under 15 minutes', 300, 900],
    ['15 minutes or more', 900, Infinity],
  ];
  return (
    cards(
      tile('Measured profiles', number(measured.length)),
      tile('Observed distance', distance == null ? '—' : number(distance / 1000, 1) + ' km'),
      tile('Recorded sprints', number(nsum(people.map((p) => p.physical?.sprints)))),
    ) +
    '<div class="diagnostic-graphs">' +
    bars(
      'Observed distance leaders',
      'Distance accumulated in measurable track segments for the six leading profiles.',
      measured.slice(0, 6).map((p) => [p.name, p.physical.distance_m / 1000, colour(p.team_key)]),
      'km',
    ) +
    bars(
      'Time in speed zones',
      'Summed player-minutes across measured profiles. Several players can contribute during one minute of footage.',
      zones.map(([label, key]) => {
        const s = nsum(people.map((p) => p.physical?.zone_seconds?.[key]));
        return [label, s == null ? null : s / 60, amber];
      }),
      'min',
    ) +
    bars(
      'Movement observation time',
      'Profiles grouped by the duration of track segments usable for movement estimates.',
      observed.length
        ? durations.map(([label, lo, hi]) => [
            label,
            observed.filter((s) => s >= lo && s < hi).length,
            blue,
          ])
        : [],
    ) +
    '</div>'
  );
}
async function render(key) {
  const m = match;
  segment = key;
  charts.clear();
  el('diagnostic-fixture').textContent = matchTitle(m) + ' · ' + scope(m);
  el('diagnostic-title').textContent = groups[key].title;
  el('diagnostic-tabs')
    .querySelectorAll('button')
    .forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.segment === key)));
  let bins = [];
  if (key === 'A' || key === 'B') {
    el('diagnostic-body').innerHTML = '<p role="status">Loading this recording’s sample logs…</p>';
    try {
      if (!cache.has(m)) {
        cache.set(
          m,
          fetch('/api/studio/matches/' + encodeURIComponent(m.id) + '/diagnostics')
            .then(async (r) => {
              if (!r.ok) throw Error();
              return (await r.json()).bins;
            })
            .catch((err) => {
              cache.delete(m);
              throw err;
            }),
        );
      }
      bins = await cache.get(m);
    } catch {
      if (match === m && segment === key)
        el('diagnostic-body').innerHTML =
          '<p role="status">Sample logs could not be loaded.</p><button class="secondary" data-segment="' +
          key +
          '">Retry</button>';
      return;
    }
  }
  if (match !== m || segment !== key || !dialog.open) return;
  const people = Object.values(m.players);
  const views = {
    A: () => detection(bins),
    B: () => spatial(bins),
    C: () => identity(people),
    D: events,
    E: () => movement(people),
  };
  el('diagnostic-body').innerHTML =
    `<p class="diagnostic-models">${esc(modelNames(m, key))}</p>` +
    views[key]() +
    (key === 'A' || key === 'B'
      ? '<p class="diagnostic-footnote">Sample logs come from the source recording or its component halves. Gaps indicate unavailable measurements.</p>'
      : '');
  inspectTime(inspectedTime);
}
export function openDiagnostic(m, key, t) {
  match = m;
  inspectedTime = t;
  if (!dialog.open) {
    el('diagnostic-tabs').innerHTML = Object.entries(groups)
      .map(([k, g]) => `<button data-segment="${k}" type="button">${k} · ${esc(g.label)}</button>`)
      .join('');
    dialog.showModal();
  }
  render(key);
}
dialog.addEventListener('input', (e) => {
  const card = e.target.closest('[data-series]');
  if (card) {
    const bin = charts.get(card.dataset.series)?.bins[Number(e.target.value)];
    if (bin) inspectTime((bin.start + bin.end) / 2);
  }
});
dialog.addEventListener('click', (e) => {
  const button = e.target.closest('[data-segment]');
  if (button) {
    render(button.dataset.segment);
    return;
  }
  if (e.target.closest('[data-jump]')) {
    dialog.close();
    return;
  }
  const plot = e.target.closest('[data-series] svg');
  if (plot) {
    const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(plot.getScreenCTM().inverse());
    inspectTime(Math.max(0, Math.min(1, (point.x - 42) / 348)) * match.duration_seconds);
  }
});
dialog.addEventListener('close', () => {
  segment = null;
  match = null;
  charts.clear();
});
