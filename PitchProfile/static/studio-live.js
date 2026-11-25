import { esc, icon } from './studio-views.js';

const POLL_MS = 500;
let timer = null;

async function call(url, body) {
  const r = await fetch(url, body === undefined
    ? undefined
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join(' ') : data.detail;
    throw Error(detail || 'The local engine did not answer.');
  }
  return data;
}

const STATES = {
  idle: ['Idle', 'idle'], starting: ['Starting', 'busy'], running: ['Live', 'on'],
  ended: ['Ended', 'idle'], stopped: ['Stopped', 'idle'], error: ['Error', 'bad'],
};

export async function livePage(root) {
  clearInterval(timer);
  root.innerHTML = `
    <div class="section-intro">
      <div>
        <p class="kicker">Real time</p>
        <h1>Live</h1>
        <p>Run the detector, the camera-cut rule, the tracker and team colours on a video as it plays. Shirt numbers, names, events and statistics need the whole half, so they come from the analysis afterwards.</p>
      </div>
    </div>
    <div class="live-grid">
      <div class="live-stage">
        <div class="live-screen">
          <img id="live-feed" alt="Live picture with boxes on every person" hidden />
          <div class="live-idle" id="live-idle">${icon('live')}<p id="live-idle-text">Choose a source and press Start.</p></div>
          <span class="live-badge idle" id="live-badge">Idle</span>
        </div>
        <p class="live-message" id="live-message" role="status"></p>
        <p class="live-legend"><i class="a"></i>Team A <i class="b"></i>Team B <i class="k"></i>Goalkeeper <i class="r"></i>Referee <i class="o"></i>Ball · A and B are colour groups found while playing, not yet tied to a club.</p>
      </div>
      <aside class="live-panel">
        <form id="live-form" class="live-form">
          <div class="live-kind" role="radiogroup" aria-label="Source">
            <label><input type="radio" name="live-kind" value="library" checked /> Replay a match</label>
            <label><input type="radio" name="live-kind" value="url" /> Stream or camera</label>
          </div>
          <div id="live-library-row">
            <label>Match<select id="live-match"><option>Loading…</option></select></label>
            <div class="live-two">
              <label>Start at (minutes)<input id="live-start" type="number" min="0" step="1" value="0" /></label>
              <label>Speed<select id="live-speed"><option value="1" selected>Real time</option><option value="0.5">Half speed</option><option value="2">Double speed</option></select></label>
            </div>
          </div>
          <div id="live-url-row" hidden>
            <label>Address or camera number<input id="live-url" type="text" placeholder="rtsp://… or 0" autocomplete="off" spellcheck="false" /></label>
          </div>
          <label class="live-check"><input id="live-pitch" type="checkbox" checked /> Pitch map (needs the pitch lines in view)</label>
          <div class="live-actions">
            <button type="submit" class="upload-btn" id="live-start-btn">Start</button>
            <button type="button" class="secondary" id="live-stop-btn" disabled>Stop</button>
          </div>
          <p class="live-error" id="live-error" role="alert" hidden></p>
        </form>
        <dl class="live-stats" id="live-stats"></dl>
      </aside>
    </div>`;
  const $ = (id) => root.querySelector('#' + id);
  const feed = $('live-feed');
  let attached = null;

  // Sources
  try {
    const sources = await call('/api/live/sources');
    const groups = { match: 'Whole matches', half: 'Halves', upload: 'Uploads' };
    const options = Object.entries(groups).map(([scope, label]) => {
      const rows = sources.library.filter((r) => r.scope === scope);
      return rows.length
        ? `<optgroup label="${label}">${rows.map((r) => `<option value="${esc(r.id)}">${esc(r.title)}</option>`).join('')}</optgroup>`
        : '';
    });
    $('live-match').innerHTML = options.join('') || '<option value="">No analysed matches yet</option>';
    $('live-url').placeholder = sources.stream_hint;
  } catch (e) {
    showError(e.message);
  }

  function showError(message) {
    $('live-error').textContent = message;
    $('live-error').hidden = !message;
  }
  function stat(label, value, cls = '') {
    return `<div class="live-stat ${cls}"><dt>${label}</dt><dd>${value}</dd></div>`;
  }
  function paint(s) {
    const [label, tone] = STATES[s.state] || STATES.idle;
    const badge = $('live-badge');
    badge.textContent = s.state === 'running' && s.kind === 'library' ? 'Replay' : label;
    badge.className = 'live-badge ' + tone;
    $('live-message').textContent = ['ended', 'stopped', 'error', 'starting'].includes(s.state) ? s.message || '' : '';
    const active = s.state === 'starting' || s.state === 'running';
    $('live-start-btn').disabled = false;
    $('live-stop-btn').disabled = !active;
    if (s.state === 'idle') {
      $('live-stats').innerHTML = '';
      return;
    }
    const lagBad = s.lag_ms != null && s.lag_ms > 500;
    const rateBad = s.samples_per_second && s.samples_per_second < s.target_samples_per_second * 0.85;
    const p = s.players || {};
    $('live-stats').innerHTML = [
      stat('Source', esc(s.source || '')),
      stat('Delay', s.lag_ms == null ? '–' : `${s.lag_ms} ms`, lagBad ? 'warn' : ''),
      stat('Work per sample', s.work_ms == null ? '–' : `${s.work_ms} ms of 80`, s.work_ms > 80 ? 'warn' : ''),
      stat('Speed', `${s.samples_per_second ?? 0} of ${s.target_samples_per_second} per second`, rateBad ? 'warn' : ''),
      stat('Skipped to keep up', s.dropped, s.dropped ? 'warn' : ''),
      stat('Camera cuts', `${s.camera_cuts} · this shot ${s.shot_seconds} s`),
      stat('Players seen', `<span class="a">A ${p.A ?? 0}</span> · <span class="b">B ${p.B ?? 0}</span> · ${p.unassigned ?? 0} unsorted`),
      stat('Goalkeepers · referees', `${s.goalkeepers} · ${s.referees}`),
      stat('Ball', s.ball ? 'found' : 'not seen'),
      stat('Pitch fit', s.pitch_fit == null ? 'off' : s.pitch_fit ? 'fitted' : 'not in view'),
      stat('Tracks started', s.tracks_total),
      stat('Detector', `${esc(s.detector || '–')} · ${esc(s.device || '')}`),
    ].join('');
  }
  function attach(s) {
    if (s.has_frame && s.state === 'running' && attached !== 'stream') {
      attached = 'stream';
      feed.src = '/api/live/stream?session=' + Date.now();
      feed.hidden = false;
      $('live-idle').hidden = true;
    } else if (s.has_frame && s.state !== 'running' && s.state !== 'starting' && attached !== 'still') {
      attached = 'still';
      feed.src = '/api/live/frame.jpg?t=' + Date.now();
      feed.hidden = false;
      $('live-idle').hidden = true;
    }
  }
  async function tick() {
    if (!root.isConnected || root.hidden || !feed.isConnected) {
      clearInterval(timer);
      return;
    }
    try {
      const s = await call('/api/live/status');
      paint(s);
      attach(s);
      if (['ended', 'stopped', 'error', 'idle'].includes(s.state)) {
        clearInterval(timer);
        timer = null;
      }
    } catch (e) {
      showError(e.message);
    }
  }
  function poll() {
    clearInterval(timer);
    timer = setInterval(tick, POLL_MS);
    tick();
  }

  root.querySelectorAll('input[name="live-kind"]').forEach((r) =>
    r.addEventListener('change', () => {
      const url = root.querySelector('input[name="live-kind"]:checked').value === 'url';
      $('live-url-row').hidden = !url;
      $('live-library-row').hidden = url;
    }),
  );
  $('live-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    showError('');
    const kind = root.querySelector('input[name="live-kind"]:checked').value;
    const body = kind === 'library'
      ? { kind, id: $('live-match').value, start_s: Math.max(0, Number($('live-start').value) || 0) * 60,
          speed: Number($('live-speed').value), pitch: $('live-pitch').checked }
      : { kind, url: $('live-url').value.trim(), pitch: $('live-pitch').checked };
    $('live-start-btn').disabled = true;
    try {
      attached = null;
      feed.hidden = true;
      feed.removeAttribute('src');
      $('live-idle').hidden = false;
      $('live-idle-text').textContent = 'Loading the models and opening the source…';
      paint(await call('/api/live/start', body));
      poll();
    } catch (error) {
      $('live-start-btn').disabled = false;
      $('live-idle-text').textContent = 'Choose a source and press Start.';
      showError(error.message);
    }
  });
  $('live-stop-btn').addEventListener('click', async () => {
    try {
      paint(await call('/api/live/stop', {}));
      attach(await call('/api/live/status'));
    } catch (error) {
      showError(error.message);
    }
  });

  // A session started earlier (or in another tab) is picked up where it is.
  try {
    const s = await call('/api/live/status');
    if (s.state !== 'idle') {
      paint(s);
      attach(s);
      if (s.state === 'starting' || s.state === 'running') poll();
    }
  } catch (e) {
    showError(e.message);
  }
}
