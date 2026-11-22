import { el, esc, number, clock, colour, teamName } from './studio-views.js';

/* Manual team allocation: pick players, say which team each belongs to, then apply. The choices are
   staged in this dialog and sent together, because applying them re-runs the analysis stages. */

const enc = encodeURIComponent;
const choices = [
  ['A', (m) => teamName(m, 'A')],
  ['B', (m) => teamName(m, 'B')],
  ['referee', () => 'Referee or not a player'],
  ['auto', () => 'Back to automatic'],
];

function dialog() {
  let d = el('teams-dialog');
  if (!d) {
    d = document.createElement('dialog');
    d.id = 'teams-dialog';
    d.setAttribute('aria-labelledby', 'teams-title');
    document.body.append(d);
  }
  return d;
}
async function post(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'The change was not accepted.');
  return data;
}

export async function openTeamEditor(m, { start }) {
  const d = dialog();
  const staged = new Map(),
    selected = new Set();
  let filter = 'all',
    state = {},
    message = '';
  try {
    state = await (await fetch('/api/studio/matches/' + enc(m.id) + '/teams')).json();
  } catch {
    state = {};
  }
  const people = Object.entries(m.players)
    .map(([id, p]) => ({ id, ...p }))
    .filter((p) => p.role !== 'Referee')
    .sort((a, b) => (a.team_key || '').localeCompare(b.team_key || '') || (b.visible_seconds || 0) - (a.visible_seconds || 0));
  const shown = () =>
    people.filter((p) => filter === 'all' || (filter === 'unnamed' ? p.jersey == null : p.team_key === filter));
  const label = (key) => (key === 'referee' ? 'Referee / not a player' : key === 'auto' ? 'Automatic' : teamName(m, key));

  function row(p) {
    const change = staged.get(p.id);
    return `<label class="team-row ${selected.has(p.id) ? 'on' : ''}" data-row="${esc(p.id)}">
      <input type="checkbox" data-pick="${esc(p.id)}" ${selected.has(p.id) ? 'checked' : ''} aria-label="Select ${esc(p.name)}">
      <span class="team-crop" data-crop="${esc(p.id)}">${crops.has(p.id) ? '<img alt="" src="' + esc(crops.get(p.id)) + '">' : ''}</span>
      <span class="team-who"><strong>${esc(p.name)}</strong><small>${p.jersey != null ? '#' + esc(p.jersey) + ' · ' : ''}${clock(p.visible_seconds)} on screen</small></span>
      <span class="team-now"><i style="background:${colour(p.team_key)}"></i>${esc(teamName(m, p.team_key))}</span>
      <span class="team-next">${change ? '→ ' + esc(label(change)) : ''}</span></label>`;
  }
  function paint() {
    const rows = shown();
    const filters = [['all', 'Everyone'], ['A', teamName(m, 'A')], ['B', teamName(m, 'B')], ['unnamed', 'No shirt number']];
    d.innerHTML = `<form method="dialog"><button class="icon-button close" aria-label="Close">×</button></form>
      <p class="kicker">Match centre</p><h2 id="teams-title">Assign players to teams</h2>
      <p class="team-help">Kit colours decide the teams automatically and can fail when the kits look alike. Tick the players, choose a team for them, then apply. The analysis re-runs from the saved detections, which takes a few minutes.</p>
      ${state.manual ? `<p class="team-note">${number(state.manual)} tracklets are assigned by hand. <button class="text-button" data-reset>Reset them all</button></p>` : ''}
      ${state.stale ? '<p class="team-note warn">The detections were produced again after those choices were made, so the old choices are ignored.</p>' : ''}
      <div class="team-tools"><div class="pills">${filters.map(([k, n]) => `<button data-filter-team="${esc(k)}" aria-pressed="${filter === k}">${esc(n)}</button>`).join('')}</div>
        <span class="team-count">${selected.size} selected</span><button class="text-button" data-all>Select shown</button><button class="text-button" data-none>Clear</button></div>
      <div class="team-actions" role="group" aria-label="Move the selected players to">${choices.map(([k, name]) => `<button class="secondary" data-move="${k}" ${selected.size ? '' : 'disabled'}>${esc(name(m))}</button>`).join('')}</div>
      <div class="team-list">${rows.map(row).join('') || '<p class="empty">No players in this selection.</p>'}</div>
      ${message ? `<p class="team-note warn" role="alert">${esc(message)}</p>` : ''}
      <div class="team-foot"><span>${staged.size ? staged.size + ' change' + (staged.size > 1 ? 's' : '') + ' ready' : 'No changes yet'}</span><button class="upload-btn" data-apply ${staged.size ? '' : 'disabled'}>Apply and re-analyse</button></div>`;
    lazyCrops();
  }
  const crops = new Map();
  function lazyCrops() {
    const list = d.querySelector('.team-list');
    const io = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          io.unobserve(e.target);
          const pid = e.target.dataset.crop;
          fetch('/api/datasets/' + enc(m.id) + '/match/crops/' + enc(pid) + '?limit=1')
            .then((r) => (r.ok ? r.json() : { crops: [] }))
            .then(({ crops: found }) => {
              if (found?.[0]) {
                crops.set(pid, found[0]);
                e.target.innerHTML = '<img alt="" src="' + esc(found[0]) + '">';
              }
            })
            .catch(() => {});
        }),
      { root: list },
    );
    d.querySelectorAll('[data-crop]').forEach((n) => {
      if (!crops.has(n.dataset.crop)) io.observe(n);
    });
  }
  d.onclick = async (e) => {
    const t = e.target.closest('[data-pick],[data-filter-team],[data-move],[data-all],[data-none],[data-apply],[data-reset]');
    if (!t) return;
    if ('pick' in t.dataset) {
      if (t.checked) selected.add(t.dataset.pick);
      else selected.delete(t.dataset.pick);
      t.closest('.team-row').classList.toggle('on', t.checked);
      d.querySelector('.team-count').textContent = selected.size + ' selected';
      d.querySelectorAll('[data-move]').forEach((b) => (b.disabled = !selected.size));
      return;
    }
    if ('filterTeam' in t.dataset) filter = t.dataset.filterTeam;
    else if ('all' in t.dataset) shown().forEach((p) => selected.add(p.id));
    else if ('none' in t.dataset) selected.clear();
    else if ('move' in t.dataset) {
      selected.forEach((id) => staged.set(id, t.dataset.move));
      selected.clear();
    } else if ('apply' in t.dataset || 'reset' in t.dataset) {
      t.disabled = true;
      try {
        const job = 'reset' in t.dataset
          ? await post('/api/studio/matches/' + enc(m.id) + '/teams/reset')
          : await post('/api/studio/matches/' + enc(m.id) + '/teams', { assignments: Object.fromEntries(staged) });
        d.close();
        start(job.job_id);
      } catch (error) {
        message = error.message;
        t.disabled = false;
        paint();
      }
      return;
    }
    message = '';
    paint();
  };
  paint();
  d.showModal();
}
