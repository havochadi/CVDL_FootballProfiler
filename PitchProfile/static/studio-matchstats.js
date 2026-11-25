/* Match stats: the whole-match figures for both teams and for every player, from the match's saved statistics. */
import { colour, esc, number, pct, teamName, swatch, clock } from './studio-views.js';

const finite = (v) => typeof v === 'number' && Number.isFinite(v);
const km = (v) => (finite(v) ? number(v / 1000, 2) : '—');
const one = (v) => (finite(v) ? number(v, 1) : '—');
const whole = (v) => (finite(v) ? number(v) : '—');
const mins = (s) => (finite(s) ? number(s / 60, 1) : '—');

/* Team rows: [label, value of a team, how to show it]. A team's figure is read from team_stats (on_ball counts,
   possession) or summed over its players (movement, which only covers time on screen). */
function teamValues(m, key) {
  const t = m.team_stats.find((x) => x.team === key) || {};
  const players = Object.values(m.players).filter((p) => p.team_key === key);
  const sum = (f) => players.reduce((n, p) => n + (finite(f(p)) ? f(p) : 0), 0);
  const peak = players.map((p) => p.physical?.top_speed_kmh).filter(finite);
  return {
    ...(t.on_ball || {}),
    possession_share: t.possession_share,
    distance_m: sum((p) => p.physical?.distance_m),
    sprints: sum((p) => p.physical?.sprints),
    peak_speed: peak.length ? Math.max(...peak) : null,
    on_screen_s: sum((p) => p.visible_seconds),
  };
}
const GROUPS = [
  ['Possession and passing', [
    ['Observed possession', 'possession_share', (v) => pct(v), true],
    ['Passes', 'passes', whole],
    ['Pass accuracy', 'pass_completion', (v) => pct(v), true],
    ['Progressive passes', 'progressive_passes', whole],
    ['Long passes', 'long_passes', whole],
    ['Crosses', 'crosses', one],
    ['Key passes', 'key_passes', whole],
    ['Touches', 'touches', whole],
  ]],
  ['Attacking', [
    ['Shot attempts', 'shots', whole],
    ['Carries', 'carries', whole],
    ['Progressive carries', 'progressive_carries', whole],
    ['Take-ons', 'take_ons', whole],
    ['Touches in the box', 'touches_in_box', whole],
    ['Passes into the final third', 'passes_into_final_third', whole],
  ]],
  ['Defending', [
    ['Tackles (expected)', 'tackles', one],
    ['Interceptions', 'interceptions', whole],
    ['Recoveries', 'recoveries', whole],
    ['Clearances', 'clearances', whole],
    ['Blocks (expected)', 'blocks', one],
    ['Headers (expected)', 'headers', one],
    ['Pressures', 'pressures', whole],
  ]],
  ['Movement, on screen only', [
    ['Distance covered (km)', 'distance_m', km],
    ['Sprints', 'sprints', whole],
    ['Peak speed (km/h)', 'peak_speed', one],
  ]],
];

function teamPanel(m) {
  const a = teamValues(m, 'A'), b = teamValues(m, 'B');
  const score = (key) => {
    const club = m.clubs.find((c) => c.id === m.bindings[key]);
    return club?.score;
  };
  const head = ['A', 'B']
    .map((k, i) => {
      const s = score(k);
      return `<div class="ms-team ${i ? 'right' : ''}">${swatch(k)}<strong>${esc(teamName(m, k))}</strong>${s != null ? `<em>${esc(s)}</em>` : ''}</div>`;
    })
    .join('<span class="ms-vs">v</span>');
  const body = GROUPS.map(([title, rows]) => {
    const lines = rows
      .filter(([, key]) => finite(a[key]) || finite(b[key]))
      .map(([label, key, fmt]) => {
        const x = a[key], y = b[key];
        const bar = finite(x) && finite(y) && x + y > 0
          ? `<i style="width:${(100 * x) / (x + y)}%;--team:${colour('A')}"></i><i style="width:${(100 * y) / (x + y)}%;--team:${colour('B')}"></i>`
          : '';
        return `<div class="stat-row"><div class="stat-values"><b>${fmt(x)}</b><span>${esc(label)}</span><b>${fmt(y)}</b></div><div class="bar">${bar}</div></div>`;
      })
      .join('');
    return lines ? `<section class="ms-group"><h3>${esc(title)}</h3>${lines}</section>` : '';
  }).join('');
  return `<div class="panel ms-teams"><div class="ms-teamhead">${head}</div><div class="ms-groups">${body}</div>
    <p class="stats-note">Counts are what the broadcast showed, for both teams. Movement covers only the time a player is on screen. Tackles, blocks and headers are the video model's expected counts (the sum of its scores).</p></div>`;
}

const COLUMNS = [
  ['Min', (p) => p.visible_seconds, mins, 'on screen'],
  ['Dist km', (p) => p.physical?.distance_m, km, 'distance covered on screen'],
  ['Top km/h', (p) => p.physical?.top_speed_kmh, one, 'peak speed'],
  ['Sprints', (p) => p.physical?.sprints, whole, ''],
  ['Touches', (p) => p.actions?.touches, whole, ''],
  ['Passes', (p) => p.actions?.passes, whole, ''],
  ['Pass %', (p) => p.actions?.pass_completion, (v) => pct(v), 'completed of tracked passes'],
  ['Carries', (p) => p.actions?.carries, whole, ''],
  ['Shots', (p) => p.actions?.shots, whole, ''],
  ['Tackles', (p) => p.actions?.tackles, one, 'expected'],
  ['Int.', (p) => p.actions?.interceptions, whole, 'interceptions'],
  ['Rec.', (p) => p.actions?.recoveries, whole, 'recoveries'],
];

function playerTable(m, key, state) {
  const all = Object.entries(m.players).filter(([, p]) => p.team_key === key);
  const shown = all.filter(([, p]) => state.all || (p.visible_seconds || 0) >= 60);
  const col = COLUMNS[state.sort] || COLUMNS[0];
  shown.sort((x, y) => {
    const a = col[1](x[1]), b = col[1](y[1]);
    return ((finite(b) ? b : -1) - (finite(a) ? a : -1)) * (state.down ? 1 : -1);
  });
  const best = COLUMNS.map(([, get]) => {
    const values = shown.map(([, p]) => get(p)).filter(finite);
    return values.length ? Math.max(...values) : null;
  });
  const rows = shown
    .map(([id, p]) => {
      const cells = COLUMNS.map(([, get, fmt], i) => {
        const v = get(p);
        return `<td class="${finite(v) && v === best[i] && v > 0 ? 'best' : ''}">${fmt(v)}</td>`;
      }).join('');
      return `<tr><td class="num">${p.jersey != null ? '#' + esc(p.jersey) : ''}</td><td class="who">${esc(p.name)}<small>${esc((p.position_group || p.role || '').replace(/_/g, ' '))}</small></td>${cells}</tr>`;
    })
    .join('');
  const head = COLUMNS.map(([label, , , hint], i) =>
    `<th><button data-sort="${i}" data-team="${key}" title="${esc(hint || label)}" aria-pressed="${state.sort === i}">${esc(label)}${state.sort === i ? (state.down ? ' ↓' : ' ↑') : ''}</button></th>`).join('');
  const hidden = all.length - shown.length;
  return `<div class="panel ms-players"><div class="panel-head"><h2>${swatch(key)}${esc(teamName(m, key))} · players</h2>
    <span class="ms-count">${shown.length} of ${all.length}</span></div>
    <div class="ms-scroll"><table><thead><tr><th></th><th class="who">Player</th>${head}</tr></thead><tbody>${rows || '<tr><td colspan="14">No players.</td></tr>'}</tbody></table></div>
    ${hidden || state.all ? `<button class="secondary ms-more" data-all="${key}">${state.all ? 'Hide players seen for under a minute' : `Show ${hidden} more seen for under a minute`}</button>` : ''}</div>`;
}

export function matchStats(node, m) {
  if (!m.team_stats.length && !Object.keys(m.players).length) {
    node.innerHTML = '<p class="stats-note" role="status">No saved statistics for this recording.</p>';
    return;
  }
  const state = { A: { sort: 0, down: true, all: false }, B: { sort: 0, down: true, all: false } };
  const draw = () => {
    node.innerHTML = `<div class="ms-wrap"><div class="ms-intro"><p class="kicker">Whole match</p><h1>Match stats</h1>
      <p>${esc(m.title || '')} · ${clock(m.duration_seconds)} of footage. The figures of the whole recording; the Match centre shows them as the video plays.</p></div>
      ${teamPanel(m)}${playerTable(m, 'A', state.A)}${playerTable(m, 'B', state.B)}</div>`;
  };
  node.onclick = (e) => {
    const sort = e.target.closest('[data-sort]');
    const more = e.target.closest('[data-all]');
    if (sort) {
      const s = state[sort.dataset.team], i = Number(sort.dataset.sort);
      s.down = s.sort === i ? !s.down : true;
      s.sort = i;
    } else if (more) state[more.dataset.all].all = !state[more.dataset.all].all;
    else return;
    draw();
  };
  draw();
}
