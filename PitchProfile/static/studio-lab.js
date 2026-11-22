import {
  esc,
  groups,
  icon,
  number,
  pct,
  scope,
  clock,
  matchTitle,
  modelNames,
} from './studio-views.js';
import { loadResearch, researchView, reportCard, paired } from './studio-research.js';
const methods = {
  A: 'Detect people and keep tracks through a camera shot.',
  B: 'Project player and ball positions onto a 105 × 68 metre pitch.',
  C: 'Link appearances and shirt-number evidence across camera cuts.',
  D: 'Combine video action spots with possession-based event rules.',
  E: 'Turn measurable trajectories and credited actions into player statistics.',
};
export function picker(rows, id, tab) {
  return `<label class="recording-picker">Recording<select data-recording-tab="${esc(tab)}">${rows.map((r) => `<option value="${esc(r.id)}" ${r.id === id ? 'selected' : ''}>${esc(matchTitle(r) + ' · ' + scope(r))}</option>`).join('')}</select></label>`;
}
export function modelHeader(key, m, rows) {
  return `<header class="lab-mast"><div><p class="kicker">GROUP ${key} · Model inspection</p><h1>${esc(groups[key].title)}</h1><p>${methods[key]}</p><small class="model-recipe">${esc(modelNames(m, key))}</small></div>${picker(rows, m.id, key)}</header><div class="lab-switch"><button data-inspect="dashboard" aria-pressed="true">Dashboard</button><button data-inspect="live" aria-pressed="false">Replay analysis</button><button data-inspect="research" aria-pressed="false">Benchmark studies</button></div>`;
}
export async function study(node, key) {
  node.innerHTML = '<p role="status">Loading evaluation reports…</p>';
  const token = Symbol();
  node.studyToken = token;
  try {
    const d = await loadResearch();
    if (node.studyToken === token) node.innerHTML = researchView(d, key);
  } catch (e) {
    if (node.studyToken === token)
      node.innerHTML = `<p role="status">${esc(e.message)}</p><button class="secondary" data-study-retry="${key}">Retry</button>`;
  }
}
export function instrument(s, k) {
  const { m, detections, visible, p, frame } = s;
  if (k === 'A') {
    return reportCard(
      'Detector confidence',
      'Current frame · tracked person boxes grouped by confidence.',
      paired(
        [0, 0.25, 0.5, 0.75].map((x) => [
          Math.round(x * 100) + '–' + Math.round((x + 0.25) * 100) + '%',
          frame?.rawAvailable
            ? detections.filter(
                (r) => Number.isFinite(r[7]) && r[7] >= x && (x === 0.75 || r[7] < x + 0.25),
              ).length
            : null,
        ]),
        ['Boxes'],
        Math.max(1, detections.length),
        '',
      ),
    );
  }
  if (k === 'B') return '';
  if (k === 'C')
    return reportCard(
      'Identity evidence',
      'Current view · select a player to inspect their saved shirt readings.',
      visible.length
        ? visible
            .map((id) => {
              const q = m.players[id];
              return `<button class="reader-row" data-player="${esc(id)}"><b>${esc(q.name)}</b><i style="--share:${100 * (q.number_guess_share || 0)}%"></i><small>${pct(q.number_guess_share)} vote share · ${number(q.readable_views)} views</small></button>`;
            })
            .join('')
        : '<p>No linked profiles in this frame.</p>',
    );
  if (k === 'D') {
    const start = Math.max(0, s.t - 30),
      events = [];
    for (let i = s.end - 1; i >= 0 && m.events[i].time_s >= start; i--) events.push(m.events[i]);
    return reportCard(
      'Action timeline',
      'Last 30 seconds · select an action to inspect its footage.',
      `<div class="event-track">${events.map((e, i) => `<button data-jump="${e.time_s}" style="left:${Math.min(97, ((e.time_s - start) / Math.max(0.001, s.t - start)) * 97)}%;top:${e.model === 'video' ? 10 : 52}px" aria-label="${esc(e.type)} at ${clock(e.time_s)}" title="${esc(e.type)} · ${clock(e.time_s)}"></button>`).join('')}</div><div class="plot-legend"><span>${clock(start)} · video / rules</span><span>${clock(s.t)}</span></div>`,
    );
  }
  const q =
    p ||
    Object.values(m.players)
      .filter((p) => Number.isFinite(p.physical?.distance_m))
      .sort((a, b) => b.physical.distance_m - a.physical.distance_m)[0];
  return reportCard(
    'Movement by speed zone',
    (q?.name || 'Player') + ' · minutes accumulated across this recording.',
    paired(
      Object.entries(q?.physical?.zone_seconds || {}).map(([k, v]) => [k.replaceAll('_', ' '), v / 60]),
      ['Observed minutes'],
      Math.max(1, ...Object.values(q?.physical?.zone_seconds || {})) / 60,
      ' min',
    ),
  );
}
function groupsNav(key) {
  return (
    '<div class="study-tabs">' +
    Object.entries({ overview: { icon: 'performance', label: 'Project results' }, ...groups })
      .map(
        ([k, g]) =>
          `<button data-study-key="${k}" aria-pressed="${k === key}">${icon(g.icon)}${esc(g.label)}</button>`,
      )
      .join('') +
    '</div>'
  );
}
export async function cropStrip(node, m, id) {
  const key = m.id + '/' + (id || '');
  if (node.dataset.profile === key) return;
  node.dataset.profile = key;
  node.textContent = id ? 'Loading identity crops…' : 'No saved profiles.';
  if (!id) return;
  try {
    const r = await fetch(
      '/api/datasets/' +
        encodeURIComponent(m.id) +
        '/match/crops/' +
        encodeURIComponent(id) +
        '?limit=5',
    );
    if (!r.ok) throw Error();
    const { crops } = await r.json();
    if (node.dataset.profile !== key) return;
    node.innerHTML =
      '<h3>Identity crops</h3><p>' +
      esc(m.players[id].name) +
      ' · saved across the recording</p>' +
      (crops.length
        ? '<div>' +
          crops
            .map((url, i) => '<img src="' + esc(url) + '" alt="Track crop ' + (i + 1) + '">')
            .join('') +
          '</div>'
        : '<small>No saved crops for this profile.</small>');
  } catch {
    if (node.dataset.profile === key) node.textContent = 'Saved crops are unavailable for this profile.';
  }
}
export async function lab(node, mode, m, rows) {
  const rec = m?.id || rows.find((r) => r.scope === 'match')?.id || rows[0]?.id;
  const tabs = [
    ['overview', 'Overview', '#performance'],
    ['matches', 'All matches', '#performance/compare'],
    ...(rec ? [['match', 'Single match', '#performance/' + encodeURIComponent(rec)]] : []),
    ['studies', 'Benchmarks', '#performance/benchmarks'],
  ];
  node.innerHTML = `<header class="lab-mast"><div><p class="kicker">Computer vision &amp; deep learning</p><h1>Model performance</h1><p>What the models measured across every analysed match, one match at a time, and on labelled benchmarks.</p></div></header>
  <nav class="lab-switch" aria-label="Evaluation scope">${tabs.map(([k, name, url]) => `<a href="${url}" aria-current="${mode === k ? 'page' : 'false'}">${name}</a>`).join('')}</nav><div class="lab-body"></div>`;
  const body = node.querySelector('.lab-body');
  if (mode === 'studies') {
    body.innerHTML = groupsNav('overview') + '<section class="study-content"></section>';
    const section = body.querySelector('section');
    body.onclick = (e) => {
      const b = e.target.closest('[data-study-key]');
      if (b) {
        body
          .querySelectorAll('[data-study-key]')
          .forEach((x) => x.setAttribute('aria-pressed', x === b));
        study(section, b.dataset.studyKey);
      }
    };
    await study(section, 'overview');
    return;
  }
  const { performance } = await import('./studio-insights.js');
  await performance(body, mode, m, rows);
}
