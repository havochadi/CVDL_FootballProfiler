import {
  possessionTimeline,
  possessionAt,
  el,
  esc,
  icon,
  groups,
  scope,
  clock,
  dateLabel,
  matchTitle,
  eventName,
  number,
  pct,
  statistics,
} from './studio-views.js';
import { FrameStore, mapFrame, drawOverlay, profileCard, validPoint } from './studio-replay.js';
import { loadTimeline, playerRunning } from './studio-playerstats.js';
import { overview, updateOverview, segmentSnapshot, stageOutput } from './studio-segments.js';
import { openDiagnostic } from './studio-diagnostics.js';
import { modelHeader, study, instrument, cropStrip } from './studio-lab.js';
import { openTeamEditor } from './studio-teams.js';

const labels = { centre: 'Match centre', stats: 'Match stats', library: 'Match library', live: 'Live' };
const featuredId = 'sn-20160207-chelsea-manchester-united';
const store = {
  library: [],
  m: null,
  tab: null,
  request: 0,
  frames: null,
  selected: null,
  expanded: true,
  filter: 'match',
  overlay: true,
  mapLayers: { shape: true, thirds: false, paths: true },
  pendingSeek: null,
  tick: null,
  file: null,
  uploading: false,
};
const video = el('video');
const remember = (key, value) => {
  try {
    localStorage.setItem(key, value);
  } catch {}
};
const recall = (key) => {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};
const OVERLAY_GROUPS = { A: 'Detection', B: 'Pitch & teams', C: 'Identity', D: 'Events', E: 'Speed' };
store.overlayGroups = Object.fromEntries(Object.keys(OVERLAY_GROUPS).map((k) => [k, true]));
try {
  const saved = JSON.parse(recall('studio-overlay-groups') || '{}');
  for (const k of Object.keys(OVERLAY_GROUPS)) if (saved[k] === false) store.overlayGroups[k] = false;
} catch {}
function overlayHud() {
  if (!store.overlay) return '';
  if (groups[store.tab]) return 'GROUP ' + store.tab;
  const off = Object.keys(OVERLAY_GROUPS).filter((k) => !store.overlayGroups[k]);
  const shown = Object.keys(OVERLAY_GROUPS).filter((k) => store.overlayGroups[k]);
  return off.length ? 'MODEL OVERLAY · ' + (shown.join(' ') || 'NONE') : 'MODEL OVERLAY';
}
function overlayChips() {
  const chips = el('overlay-groups');
  chips.hidden = !store.overlay || !!groups[store.tab];
  el('overlay-note').hidden = chips.hidden;
  if (chips.hidden) el('overlay-note').textContent = '';
  chips.querySelectorAll('[data-group]').forEach((b) =>
    b.setAttribute('aria-pressed', String(store.overlayGroups[b.dataset.group])),
  );
  el('stage-hud').textContent = overlayHud();
}
// What the overlay drew in this shot, so a press that changes nothing still says why.
function overlayNote(drawn, frame) {
  const note = el('overlay-note');
  if (!note || !drawn || el('overlay-groups').hidden) return;
  const g = store.overlayGroups;
  const parts = [];
  if (g.A && drawn.boxes) parts.push(drawn.boxes + ' boxes');
  if ((g.C || g.D || g.E) && drawn.labels) parts.push(drawn.labels + ' labels');
  if (g.B && drawn.pitch) parts.push('pitch lines');
  if (g.B && drawn.dots) parts.push(drawn.dots + ' team dots');
  if (g.A && drawn.ball) parts.push('ball');
  const empty = !(drawn.boxes + drawn.labels + drawn.dots) && !drawn.pitch && !drawn.ball;
  const people = frame ? (frame.detections?.length || 0) + (frame.players?.length || 0) : 0;
  const missing = [];
  if (g.B && !drawn.pitch && !drawn.dots) missing.push('pitch lines (the pitch is not fitted in this shot)');
  if (g.C && !drawn.labels) missing.push('shirt numbers (none read in this shot)');
  let text;
  if (!Object.values(g).some(Boolean)) text = 'No group selected';
  else if (empty && !people) text = 'Nothing to draw in this shot: no players in view';
  else if (empty) text = 'Nothing to show for the chosen groups: no ' + (missing.join(' or no ') || 'event or speed at this moment');
  else text = parts.join(' · ') + (missing.length ? ' · no ' + missing.map((m) => m.split(' (')[0]).join(' or ') : '');
  if (note.textContent !== text) note.textContent = text;
}
const showError = (message) => {
  el('notice').textContent = message;
  el('notice').hidden = false;
};
const frameURL = (m, t) =>
  '/api/datasets/' +
  encodeURIComponent(m.id) +
  '/frame?seconds=' +
  Math.max(0, Math.min(t, m.duration_seconds - 0.01));
const hashFor = (tab, id) =>
  '#' + tab + (tab !== 'library' && tab !== 'live' && id ? '/' + encodeURIComponent(id) : '');

async function request(url) {
  const r = await fetch(url);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw Error(body.detail || 'Could not reach the local engine.');
  }
  return r.json();
}
function button(tab, name, symbol, tag = '') {
  return `<button class="nav-btn" data-tab="${tab}">${icon(symbol)}${esc(name)}${tag ? '<small>' + tag + '</small>' : ''}</button>`;
}
document.querySelectorAll('i[data-icon]').forEach((i) => (i.outerHTML = icon(i.dataset.icon)));
el('workspace-nav').innerHTML = Object.entries(labels)
  .map(([k, v]) => button(k, v, k))
  .join('');
el('model-nav').innerHTML =
  button('all', 'All models', 'layers') +
  Object.entries(groups)
    .map(([k, g]) => button(k, g.label, g.icon, k))
    .join('');
function navigate(tab, id = store.m?.id) {
  const hash = hashFor(tab, id);
  if (location.hash === hash) route();
  else location.hash = hash;
}
function navigation(tab) {
  const label = tab === 'all' ? 'All models' : labels[tab] || groups[tab]?.title || labels.library;
  document.title = label + ' • PitchProfile';
  el('crumb').textContent = label;
  document.querySelectorAll('nav [data-tab]').forEach((b) => {
    const active = b.dataset.tab === tab;
    b.classList.toggle('active', active);
    if (active) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  el('rail').classList.remove('open');
  el('menu').setAttribute('aria-expanded', 'false');
}
function featured() {
  return (
    store.library.find((m) => m.id === featuredId) ||
    store.library.find((m) => m.scope === 'match') ||
    store.library[0]
  );
}
function sourceOptions() {
  const m = featured(),
    home = m?.fixture_teams?.home,
    away = m?.fixture_teams?.away;
  const t = m?.id === featuredId ? 2080.32 : (m?.duration_seconds || 0) * 0.25;
  const feature = m
    ? `<button class="featured" data-open="${esc(m.id)}"><img alt="" src="${frameURL(m, t)}"><svg class="feature-tracks" aria-hidden="true" viewBox="0 0 ${m.width || 1280} ${m.height || 720}" preserveAspectRatio="xMidYMid slice"></svg><span class="feature-shade"></span>
    <span class="feature-content"><span class="feature-label"><i></i>Featured replay</span><strong>${esc(home || matchTitle(m))}${away ? ` <em>vs</em><br>${esc(away)}` : ''}</strong>
    <span class="feature-meta">${esc(scope(m))} · ${clock(m.duration_seconds)}${m.date ? ' · ' + esc(dateLabel(m.date)) : ''}</span>
    <span class="feature-play">${icon('play')}Open match</span></span></button>`
    : '';
  el('source-options').innerHTML =
    feature +
    `<button class="upload-source" id="source-upload"><span class="source-icon">${icon('upload')}</span><strong>Upload footage</strong><span>Drop a video of any length here to run a match analysis.</span><b>Choose video</b></button>`;
  el('source-upload').onclick = () => openUpload();
  el('source-upload').disabled = store.uploading;
  dropTarget(el('source-upload'), (file) => openUpload(file));
  const layer = document.querySelector('.feature-tracks');
  if (layer)
    request('/api/studio/matches/' + encodeURIComponent(m.id) + '/frames?window=' + Math.floor(t / 12))
      .then((data) => {
        if (!layer.isConnected) return;
        layer.innerHTML = data.players
          .filter((r) => Math.abs(r[0] - t) < 0.51 / m.sampling_hz)
          .map(
            (r) =>
              `<rect x="${r[4]}" y="${r[5]}" width="${r[6]}" height="${r[7]}" rx="2" fill="none" stroke="#d1ff88" stroke-width="2"/><text x="${r[4]}" y="${r[5] - 4}" fill="#e3ffb2" font-size="15" font-family="monospace">${esc(r[1])}</text>`,
          )
          .join('');
      })
      .catch(() => {});
}
function libraryGrid() {
  const search = el('search').value.trim().toLowerCase();
  const rows = store.library.filter(
    (m) =>
      (store.filter === 'all' || m.scope === store.filter) &&
      [m.title, matchTitle(m), m.date].join(' ').toLowerCase().includes(search),
  );
  el('library-count').textContent = number(rows.length);
  const filters = { match: 'Full matches', half: 'Halves', upload: 'Uploads', all: 'All' };
  el('library-filters').innerHTML = Object.entries(filters)
    .map(
      ([val, name]) =>
        `<button data-filter="${val}" class="${store.filter === val ? 'active' : ''}" aria-pressed="${store.filter === val}">${name}</button>`,
    )
    .join('');
  el('library-grid').innerHTML =
    rows
      .map(
        (
          m,
          i,
        ) => `<button class="library-card" data-open="${esc(m.id)}"><div class="thumb"><img alt="" loading="lazy" src="${frameURL(m, Math.min(35 + i * 13, m.duration_seconds * 0.25))}"><span class="scope">${esc(scope(m))}</span><span class="thumb-play">${icon('play')}</span></div>
    <span class="library-info"><strong>${esc(matchTitle(m))}</strong><small>${esc(dateLabel(m.date) || 'Local analysis')} · ${clock(m.duration_seconds)}</small></span></button>`,
      )
      .join('') || '<p class="empty">No matches in this selection.</p>';
}
function intro(m) {
  store.identityExample = Object.entries(m.players).sort(
    (a, b) => (b[1].readable_views || 0) - (a[1].readable_views || 0),
  )[0]?.[0];
  el('competition').textContent =
    m.competition || (m.scope === 'upload' ? 'Uploaded footage' : 'Match analysis');
  const fixture = m.fixture_teams;
  const club = (side) => m.clubs.find((t) => t.side === side);
  const home = club('home'),
    away = club('away');
  el('fixture-title').innerHTML =
    fixture?.home && fixture.away
      ? esc(fixture.home) + ' <em>vs</em> ' + esc(fixture.away)
      : esc(m.title);
  const meta = (symbol, v) => (v ? '<span>' + icon(symbol) + esc(v) + '</span>' : '');
  el('fixture-meta').innerHTML =
    meta('calendar', dateLabel(m.date)) +
    meta('pin', m.venue) +
    meta('clock', scope(m)) +
    (home?.score != null && away?.score != null
      ? meta('score', 'Fixture record · FT ' + home.score + ' – ' + away.score)
      : '');
  store.mappedPasses = m.events.filter(
    (e) => e.type === 'pass' && validPoint(e.x, e.y) && validPoint(e.end_x, e.end_y),
  );
  store.distanceLeaders = Object.values(m.players)
    .filter((p) => Number.isFinite(p.physical?.distance_m))
    .sort((a, b) => b.physical.distance_m - a.physical.distance_m);
  el('model-overview').innerHTML = overview();
  el('stat-scope').options[0].textContent = scope(m);
  store.possession = undefined;                                  // undefined: not asked for yet, null: not saved
  store.statKey = null;
  el('stat-scope').value = recall('studio-stat-scope') === 'elapsed' ? 'elapsed' : 'full';
  if (el('stat-scope').value === 'elapsed') loadPossession(m);
  showStats();
}
async function loadPossession(m) {
  if (store.possession !== undefined) return;
  store.possession = null;
  try {
    const r = await request('/api/studio/matches/' + encodeURIComponent(m.id) + '/possession');
    if (store.m?.id === m.id && r.available) store.possession = possessionTimeline(r.spells);
  } catch {}
  if (store.m?.id === m.id) {
    store.statKey = null;
    showStats();
  }
}
// The Model estimates panel: the whole recording, or what the video has shown so far (counts from the events up to the
// playhead, possession from the saved spells). Re-drawn only when a figure changes; the clock follows every frame.
function showStats(t = null, end = null) {
  const m = store.m;
  const live = el('stat-scope').value === 'elapsed';
  el('stat-clock').hidden = !live;
  if (!m) return;
  if (!live) {
    if (store.statKey !== 'full') el('team-stats').innerHTML = statistics(m);
    store.statKey = 'full';
    return;
  }
  if (t === null) t = timeNow();
  if (end === null) end = eventsUntil(m.events, t);
  el('stat-clock').textContent = clock(t);
  const possession = store.possession ? possessionAt(store.possession, t) : null;
  const key = [end, possession && Math.round(possession[0]), possession && Math.round(possession[1]), Math.floor(t)].join(':');
  if (store.statKey === key) return;
  store.statKey = key;
  el('team-stats').innerHTML = statistics(m, { end, t, possession });
}
function initialMoment(m) {
  if (m.scope === 'upload') return 0;
  // Open a pre-run replay on one of its observed passes. Kickoff is always on the scrubber.
  const target = m.id === featuredId ? 2080 : Math.min(10, m.duration_seconds * 0.05);
  return m.events.find((e) => e.time_s >= target && e.type === 'pass' && e.identity)?.time_s || 0;
}
function resetVideo() {
  video.pause();
  video.removeAttribute('src');
  video.removeAttribute('poster');
  video.load();
  store.frames?.close();
  store.frames = null;
  store.selected = null;
  store.selectedEvents = [];
  store.m = null;
  store.pendingSeek = null;
  store.tick = null;
  el('dots').replaceChildren();
  el('ball-dot').replaceChildren();
  el('video-error').hidden = true;
  el('feed-filter').value = 'all';
  el('notice').hidden = true;
}
async function route() {
  const [wanted, encodedId] = location.hash.slice(1).split('/');
  let tab = wanted === 'all' || labels[wanted] || groups[wanted] ? wanted : 'library';
  const id = encodedId
    ? decodeURIComponent(encodedId)
    : store.m?.id || recall('studio-match') || featured()?.id;
  let row = store.library.find((m) => m.id === id);
  if (!row && !encodedId) row = featured();
  if (tab !== 'library' && tab !== 'live' && !row) {
    tab = 'library';
    if (encodedId) showError('This analysis is unavailable in the local library.');
  }
  const requestId = ++store.request;
  if (el('performance-dialog').open) el('performance-dialog').close();
  if (el('map-dialog').open) el('map-dialog').close();
  if (tab === 'library' || tab === 'live' || tab === 'stats') video.pause();
  store.tab = tab;
  store.inspect = groups[tab] ? 'dashboard' : 'live';
  el('model-research').hidden = true;
  el('model-dashboard').hidden = true;
  document.querySelector('.fixture-heading').hidden = !!groups[tab];
  navigation(tab);
  el('live').hidden = tab !== 'live';
  if (tab !== 'live' && el('live').firstChild) el('live').replaceChildren();
  if (tab === 'live') {
    el('workspace').hidden = true;
    el('library').hidden = true;
    import('./studio-live.js').then(({ livePage }) => livePage(el('live'))).catch((e) => showError(e.message));
    return;
  }
  el('workspace').hidden = tab === 'library';
  el('library').hidden = tab !== 'library';
  if (tab === 'library') {
    sourceOptions();
    libraryGrid();
    return;
  }
  if (store.m?.id !== row.id) {
    resetVideo();
    el('fixture-title').textContent = matchTitle(row);
    el('competition').textContent = 'Loading analysis';
    el('fixture-meta').replaceChildren();
    el('replay-workspace').hidden = true;
    el('stage-banner').hidden = true;
    let m;
    try {
      m = await request('/api/studio/matches/' + encodeURIComponent(row.id));
    } catch (error) {
      if (requestId === store.request) showError(error.message);
      return;
    }
    if (requestId !== store.request) return;
    store.m = m;
    remember('studio-match', m.id);
    intro(m);
    const start = initialMoment(m);
    store.frames = new FrameStore(m, () => paint(true), showError);
    store.pendingSeek = start;
    el('duration').textContent = clock(m.duration_seconds);
    el('scrub').max = m.duration_seconds;
    video.poster = frameURL(m, start);
    video.src = '/media/' + encodeURIComponent(m.id) + '/' + encodeURIComponent(m.video);
  }
  el('workspace').hidden = false;
  el('match-stats').hidden = tab !== 'stats';
  if (tab === 'stats') {
    el('replay-workspace').hidden = true;
    el('stage-banner').hidden = true;
    el('model-dashboard').hidden = true;
    import('./studio-matchstats.js')
      .then(({ matchStats }) => requestId === store.request && matchStats(el('match-stats'), store.m))
      .catch((e) => showError(e.message));
    return;
  }
  el('replay-workspace').hidden = store.inspect === 'dashboard';
  const g = groups[tab];
  el('model-instrument').hidden = !g || tab === 'B';
  el('map-panel').hidden = !!g && tab !== 'B';
  document.querySelector('.analysis-grid').hidden = !!g;
  if (store.inspect === 'dashboard') {
    video.pause();
    el('model-dashboard').hidden = false;
    import('./studio-insights.js').then(({ modelPage }) => {
      if (requestId === store.request) modelPage(el('model-dashboard'), tab, store.m, store.library);
    });
  }
  const combined = tab === 'all';
  el('stage-banner').hidden = !g;
  el('stage-detail').hidden = !g && !combined;
  el('stage-detail').classList.toggle('combined-detail', combined);
  el('model-overview').hidden = !combined;
  if (g) {
    el('stage-banner').innerHTML = modelHeader(tab, store.m, store.library);
    el('identity-crops').hidden = tab !== 'C';
    const people = Object.entries(store.m.players).sort((a, b) => a[1].name.localeCompare(b[1].name));
    el('instrument-player').innerHTML =
      ['C', 'E'].includes(tab) && people.length
        ? '<label class="recording-picker">Inspect player<select id="model-player"><option value="">Automatic selection</option>' +
          people
            .map(([id, p]) => '<option value="' + esc(id) + '">' + esc(p.name) + '</option>')
            .join('') +
          '</select></label>'
        : '';
    if (el('model-player')) el('model-player').value = store.selected || '';
  }
  overlayChips();
  paint(true);
}
const timeNow = () =>
  store.pendingSeek ?? Math.max(0, video.currentTime - (store.m?.source_offset_s || 0));
function seek(seconds) {
  if (!store.m) return;
  const duration = store.m.duration_seconds;
  const t = Math.max(0, Math.min(seconds, Math.max(0, duration - 0.001)));
  store.pendingSeek = t;
  if (video.readyState >= 1) {
    video.currentTime = t + (store.m.source_offset_s || 0);
    store.pendingSeek = null;
  }
  paint(true);
}
function eventsUntil(events, t) {
  let lo = 0,
    hi = events.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (events[mid].time_s <= t + 0.0001) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
function feedRow(m, e) {
  const p = m.players[e.identity],
    tag = e.model === 'video' ? 'T-DEED' : 'RULES';
  return `<button class="event-row" data-jump="${e.time_s}" title="Seek to ${clock(e.time_s)}"><span class="event-time">${clock(e.time_s)}</span>
    <span class="event-symbol">${icon(e.type.includes('pass') ? 'pass' : e.type === 'shot' ? 'ball' : 'activity')}</span>
    <span><strong>${esc(eventName(e))}</strong><small>${esc(p?.name || 'Uncredited action')}${e.outcome ? ' · ' + esc(e.outcome) : ''}</small></span><span class="event-source">${tag}${e.score != null ? ' · ' + pct(e.score) : ''}</span></button>`;
}
function updateHTML(node, html) {
  if (node._html !== html) {
    const active = document.activeElement;
    const key = node.contains(active) && ['player', 'jump'].find((k) => active.dataset[k] != null);
    const value = key && active.dataset[key];
    const profileFocused = node.contains(active) && active.classList.contains('profile-open');
    node.innerHTML = html;
    node._html = html;
    if (key)
      node
        .querySelector('[data-' + key + '="' + CSS.escape(value) + '"]')
        ?.focus({ preventScroll: true });
    else if (profileFocused) node.querySelector('.profile-open')?.focus({ preventScroll: true });
  }
}
function paint(force = false) {
  const m = store.m;
  if (
    !m ||
    ['research', 'dashboard'].includes(store.inspect) ||
    ['library', 'live', 'stats'].includes(store.tab) ||
    !store.frames
  )
    return;
  const t = timeNow(),
    tick = Math.round(t * m.sampling_hz);
  if (!force && tick === store.tick) return;
  store.tick = tick;
  el('clock').textContent = clock(t);
  el('scrub').value = t;
  el('scrub').style.setProperty('--played', Math.min(100, (100 * t) / m.duration_seconds) + '%');
  const mode =
    store.tab === 'all' || (store.tab === 'centre' && store.overlay)
      ? 'all'
      : store.tab === 'A'
        ? 'raw'
        : store.tab === 'B'
          ? 'spatial'
          : 'players';
  const frame = store.frames.at(t, mode, !video.paused);
  const end = eventsUntil(m.events, t),
    latest = m.events[end - 1],
    live = latest && t - latest.time_s <= 2 ? latest : null;
  overlayNote(
    drawOverlay(
      m,
      frame,
      store.tab === 'centre' ? 'all' : store.tab,
      store.overlay,
      store.selected,
      live,
      store.overlayGroups,
    ),
    frame,
  );
  showStats(t, end);
  const lastPass = store.mappedPasses[eventsUntil(store.mappedPasses, t) - 1];
  const pass = lastPass && t - lastPass.time_s <= 3 ? lastPass : null;
  const trails = store.mapLayers.paths && frame ? store.frames.trail(t, mode, store.selected) : null;
  if (!el('map-panel').hidden) mapFrame(m, frame, store.selected, store.mapLayers, trails, pass, t);
  const selectedEvents = store.selectedEvents || [];
  const playerEnd = store.selected ? eventsUntil(selectedEvents, t) : 0;
  const lastPlayer = selectedEvents[playerEnd - 1];
  updateHTML(
    el('profile'),
    profileCard(
      m,
      store.selected,
      store.expanded,
      frame,
      lastPlayer,
      selectedEvents[playerEnd],
      t,
      store.selected && store.timeline?.id === m.id ? playerRunning(m, store.selected, t, store.timeline.data) : null,
      selectedEvents[playerEnd - 2],
    ),
  );
  const filtered = el('feed-filter').value === 'player';
  const list = filtered ? selectedEvents : m.events,
    stop = filtered ? playerEnd : end;
  updateHTML(
    el('feed'),
    list
      .slice(Math.max(0, stop - 4), stop)
      .reverse()
      .map((e) => feedRow(m, e))
      .join('') ||
      '<p class="empty">' +
        (filtered && !store.selected
          ? 'Select a player on the tactical map.'
          : 'No events yet at this replay time.') +
        '</p>',
  );
  if (groups[store.tab] || store.tab === 'all') {
    const snapshot = segmentSnapshot(m, frame, t, end, store.selected);
    if (store.tab === 'all') updateOverview(snapshot);
    else if (store.tab !== 'B') {
      updateHTML(el('instrument-plot'), instrument(snapshot, store.tab));
      if (store.tab === 'C') cropStrip(el('identity-crops'), m, store.selected || store.identityExample);
    }
    updateHTML(el('stage-detail'), stageOutput(snapshot, store.tab, store.distanceLeaders));
  }
}
function selectPlayer(id) {
  if (!store.m?.players[id]) return;
  store.selected = id;
  if (el('model-player')) el('model-player').value = id;
  store.expanded = true;
  store.selectedEvents = store.m.events.filter((e) => e.identity === id || e.receiver_identity === id);
  const match = store.m;
  if (store.timeline?.id !== match.id) {                       // undefined while loading, null if it could not be
    store.timeline = { id: match.id, data: undefined };
    loadTimeline(match).then((data) => {
      if (store.timeline?.id === match.id) {
        store.timeline.data = data;
        paint(true);
      }
    });
  }
  paint(true);
}
let animation = null;
function animate() {
  paint();
  animation = video.paused ? null : requestAnimationFrame(animate);
}
function mediaButtons() {
  el('map-play').textContent = video.paused ? 'Play replay' : 'Pause replay';
  el('play').innerHTML = icon(video.paused ? 'play' : 'pause');
  el('play').ariaLabel = video.paused ? 'Play replay' : 'Pause replay';
  el('sound').innerHTML = icon(video.muted ? 'muted' : 'sound');
  el('sound').ariaLabel = video.muted ? 'Unmute' : 'Mute';
}
video.addEventListener('loadedmetadata', () => {
  if (store.pendingSeek != null) seek(store.pendingSeek);
  paint(true);
});
for (const name of ['seeked', 'timeupdate', 'loadeddata'])
  video.addEventListener(name, () => paint(true));
video.addEventListener('play', () => {
  mediaButtons();
  if (animation === null) animate();
});
video.addEventListener('pause', mediaButtons);
video.addEventListener('error', () => {
  if (!video.getAttribute('src')) return;
  el('video-error').hidden = false;
  el('video-error').innerHTML =
    '<span>Replay could not be opened.<br>Check that the footage is on the data drive.</span><button class="secondary" id="retry-video">Reload footage</button>';
  el('retry-video').onclick = () => {
    store.pendingSeek = timeNow();
    el('video-error').hidden = true;
    video.load();
  };
});
function togglePlay() {
  if (!store.m || el('replay-workspace').hidden) return;
  if (video.paused) video.play().catch((e) => showError(e.message));
  else video.pause();
}
mediaButtons();
el('play').onclick = togglePlay;
video.onclick = togglePlay;
el('scrub').oninput = (e) => seek(Number(e.target.value));
el('rewind').onclick = () => seek(timeNow() - 5);
el('speed').onclick = () => {
  const rates = [1, 1.5, 2, 0.5];
  video.playbackRate = rates[(rates.indexOf(video.playbackRate) + 1) % rates.length];
  el('speed').textContent = video.playbackRate + '×';
};
el('sound').onclick = () => {
  video.muted = !video.muted;
  mediaButtons();
};
el('fullscreen').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el('player-shell').requestFullscreen();
  } catch (e) {
    showError(e.message);
  }
};
el('overlay-groups').innerHTML =
  Object.entries(OVERLAY_GROUPS)
    .map(
      ([k, name]) =>
        `<button type="button" class="overlay-chip" data-group="${k}" title="${esc(groups[k].title)}" aria-pressed="true"><b>${k}</b>${esc(name)}</button>`,
    )
    .join('') +
  '<button type="button" class="overlay-chip all" data-group="all" title="Show every group">All</button>';
el('overlay-groups').onclick = (e) => {
  const chip = e.target.closest('[data-group]');
  if (!chip) return;
  if (chip.dataset.group === 'all') for (const k of Object.keys(OVERLAY_GROUPS)) store.overlayGroups[k] = true;
  else store.overlayGroups[chip.dataset.group] = !store.overlayGroups[chip.dataset.group];
  remember('studio-overlay-groups', JSON.stringify(store.overlayGroups));
  overlayChips();
  paint(true);
};
el('overlay').onclick = () => {
  store.overlay = !store.overlay;
  el('overlay').setAttribute('aria-pressed', String(store.overlay));
  overlayChips();
  paint(true);
};
el('feed-filter').onchange = () => paint(true);
el('map-enlarge').onclick = () => {
  const dialog = el('map-dialog');
  if (dialog.open) {
    dialog.close();
    return;
  }
  dialog.append(el('map-panel'));
  dialog.showModal();
  el('map-play').hidden = false;
  el('map-enlarge').setAttribute('aria-pressed', 'true');
  el('map-enlarge').setAttribute('aria-label', 'Close expanded map');
  el('map-enlarge').focus();
};
el('map-play').onclick = togglePlay;
el('map-dialog').addEventListener('close', () => {
  document.querySelector('.replay-grid').append(el('map-panel'));
  el('map-play').hidden = true;
  el('map-enlarge').setAttribute('aria-pressed', 'false');
  el('map-enlarge').setAttribute('aria-label', 'Enlarge tactical map');
  el('map-enlarge').focus();
});
el('stat-scope').onchange = () => {
  remember('studio-stat-scope', el('stat-scope').value);
  store.statKey = null;
  if (el('stat-scope').value === 'elapsed' && store.m) loadPossession(store.m);
  showStats();
};
el('change-match').onclick = () => navigate('library');
el('edit-teams').onclick = () => {
  if (store.m && !store.uploading) openTeamEditor(store.m, { start: (id) => watchJob(id) });
};
el('search').oninput = libraryGrid;
el('menu').onclick = () =>
  el('menu').setAttribute('aria-expanded', String(el('rail').classList.toggle('open')));
document.addEventListener('click', (e) => {
  const btn = e.target.closest(
    '[data-tab],[data-open],[data-filter],[data-player],[data-jump],[data-diagnostic],[data-map-layer],.profile-open',
  );
  if (!btn) return;
  if (btn.dataset.diagnostic) openDiagnostic(store.m, btn.dataset.diagnostic, timeNow());
  else if (btn.dataset.mapLayer) {
    const key = btn.dataset.mapLayer;
    store.mapLayers[key] = !store.mapLayers[key];
    btn.setAttribute('aria-pressed', String(store.mapLayers[key]));
    paint(true);
  } else if (btn.dataset.tab)
    navigate(btn.dataset.tab, btn.dataset.tab === 'live' ? null : store.m?.id);
  else if (btn.dataset.open) navigate('centre', btn.dataset.open);
  else if (btn.dataset.filter) {
    store.filter = btn.dataset.filter;
    libraryGrid();
  } else if (btn.dataset.player) selectPlayer(btn.dataset.player);
  else if (btn.dataset.jump != null) {
    seek(Number(btn.dataset.jump));
  } else {
    store.expanded = !store.expanded;
    paint(true);
  }
});
document.addEventListener('change', (e) => {
  if (e.target.id === 'model-player') {
    if (e.target.value) selectPlayer(e.target.value);
    else {
      store.selected = null;
      store.selectedEvents = [];
      paint(true);
    }
    return;
  }
  if (e.target.matches('[data-recording-tab]')) navigate(e.target.dataset.recordingTab, e.target.value);
});
document.addEventListener('click', (e) => {
  const retry = e.target.closest('[data-study-retry]');
  if (retry) {
    study(retry.parentNode, retry.dataset.studyRetry);
    return;
  }
  const b = e.target.closest('[data-inspect]');
  if (!b) return;
  store.inspect = b.dataset.inspect;
  const researching = store.inspect === 'research',
    dashboard = store.inspect === 'dashboard';
  el('model-research').hidden = !researching;
  el('model-dashboard').hidden = !dashboard;
  el('replay-workspace').hidden = researching || dashboard;
  el('stage-banner')
    .querySelectorAll('[data-inspect]')
    .forEach((x) => x.setAttribute('aria-pressed', x === b));
  if (researching) {
    video.pause();
    study(el('model-research'), store.tab);
  } else if (dashboard) {
    video.pause();
    import('./studio-insights.js').then(({ modelPage }) =>
      modelPage(el('model-dashboard'), store.tab, store.m, store.library),
    );
  } else paint(true);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    el('rail').classList.remove('open');
    el('menu').setAttribute('aria-expanded', 'false');
  }
  const dot = e.target.closest('[data-player]');
  if (dot && ['Enter', ' '].includes(e.key)) {
    e.preventDefault();
    selectPlayer(dot.dataset.player);
    return;
  }
  if (
    el('upload-dialog').open ||
    e.target.closest('input,button,select,a,label') ||
    !store.m ||
    ['library', 'live', 'stats'].includes(store.tab)
  )
    return;
  if (e.key === ' ' || e.key === 'k') {
    e.preventDefault();
    togglePlay();
  }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    seek(timeNow() + (e.key === 'ArrowLeft' ? -5 : 5));
  }
});
new ResizeObserver(() => paint(true)).observe(el('screen'));

function chooseFile(file) {
  store.file = file;
  el('file-name').textContent = file?.name || 'Choose a video';
  el('file-detail').textContent = file
    ? number(file.size / 1048576, 1) + ' MB'
    : 'or drop your file here';
  el('submit-video').disabled = !file || store.uploading;
  el('upload-error').hidden = true;
}
function openUpload(file = null) {
  if (store.uploading) return;
  chooseFile(file);
  el('file').value = '';
  el('upload-dialog').showModal();
}
function dropTarget(node, accept) {
  node.ondragover = (e) => {
    e.preventDefault();
    node.classList.add('over');
  };
  node.ondragleave = () => node.classList.remove('over');
  node.ondrop = (e) => {
    e.preventDefault();
    node.classList.remove('over');
    if (e.dataTransfer.files[0]) accept(e.dataTransfer.files[0]);
  };
}
el('upload').onclick = () => openUpload();
el('file').onchange = (e) => chooseFile(e.target.files[0]);
el('drop').onkeydown = (e) => {
  if (['Enter', ' '].includes(e.key)) {
    e.preventDefault();
    el('file').click();
  }
};
dropTarget(el('drop'), chooseFile);
function jobStatus(text, fraction) {
  el('job').hidden = false;
  el('job-text').textContent = text;
  if (fraction == null) el('job-progress').removeAttribute('value');
  else el('job-progress').value = fraction;
}
function sendFile(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/studio/uploads?filename=' + encodeURIComponent(file.name));
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) =>
      jobStatus('Uploading ' + file.name, e.lengthComputable ? e.loaded / e.total : null);
    xhr.onerror = () => reject(Error('Upload interrupted. Choose the file to try again.'));
    xhr.onload = () =>
      xhr.status === 202
        ? resolve(xhr.response)
        : reject(Error(xhr.response?.detail || 'Upload failed.'));
    xhr.send(file);
  });
}
function busy(flag) {
  store.uploading = flag;
  el('upload').disabled = flag;
  if (el('source-upload')) el('source-upload').disabled = flag;
}
async function watchJob(id) {
  busy(true);
  for (;;) {
    let job;
    try {
      job = await request('/api/jobs/' + encodeURIComponent(id));
    } catch (e) {
      busy(false);
      el('job').hidden = true;
      showError(e.message);
      return;
    }
    jobStatus(job.message, job.progress);
    if (job.status === 'failed' || job.status === 'complete') {
      remember('studio-job', '');
      busy(false);
      el('job').hidden = true;
      if (job.status === 'failed') {
        showError(job.message);
        return;
      }
      store.library = await request('/api/studio/matches');
      // A re-analysis of the match on screen (for example new team choices) must be read again.
      if (store.m?.id === job.result?.dataset_id) resetVideo();
      import('./studio-insights.js').then((x) => x.forget());
      navigate('centre', job.result?.dataset_id);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
}
el('submit-video').onclick = async () => {
  if (!store.file || store.uploading) return;
  busy(true);
  el('upload-dialog').close();
  el('notice').hidden = true;
  jobStatus('Uploading ' + store.file.name, 0);
  try {
    const job = await sendFile(store.file);
    remember('studio-job', job.job_id);
    await watchJob(job.job_id);
  } catch (e) {
    busy(false);
    el('job').hidden = true;
    showError(e.message);
  }
};
async function boot() {
  try {
    store.library = await request('/api/studio/matches');
    el('engine').textContent = '';
    el('engine').innerHTML = '<i></i>Local engine';
    if (!store.library.some((m) => m.scope === 'match')) store.filter = 'all';
    window.addEventListener('hashchange', () => route().catch((e) => showError(e.message)));
    await route();
    const job = recall('studio-job');
    if (job) await watchJob(job);
  } catch (e) {
    el('engine').textContent = 'Engine unavailable';
    el('engine').classList.add('off');
    showError(e.message);
    el('library').hidden = false;
    sourceOptions();
    libraryGrid();
  }
}
boot();
