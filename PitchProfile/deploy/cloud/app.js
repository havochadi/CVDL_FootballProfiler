/* PitchProfile in the browser. The ONNX models are downloaded from this site and run on the visitor's
   own device with ONNX Runtime Web (WebAssembly); nothing is uploaded anywhere.
   Pipeline tab: every stage of the app on a short clip. Image tab: the detector alone on one picture. */
import * as D from './detector.js';
import * as M from './pipeline/models.js';
import { analyse } from './pipeline/run.js';
import { show } from './pipeline/viewer.js';

const $ = (id) => document.getElementById(id);
const state = { image: null, running: false, last: null, clip: null };

ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;   // absolute: relative paths resolve from ort's own script
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
const threads = `${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''}`;

/* ---------- Pipeline on a clip ---------- */
const STAGES = {
  load: 'Download the four models (245 MB, once)',
  track: 'A · Detect, find camera cuts, track (YOLO26x)',
  pitch: 'B · Pitch keypoints and homography, teams, ball path',
  identity: 'C · Shirt numbers and appearance (identity model)',
  events: 'D · Possession and events',
  stats: 'E · Player and team statistics',
};
$('stages').innerHTML = Object.entries(STAGES).map(([k, v]) =>
  `<li id="st-${k}"><span class="name">${v}</span><span class="bar"><i></i></span><span class="note"></span></li>`).join('');
const ui = {
  stage(k, f, note) {
    const li = $('st-' + k);
    li.classList.toggle('done', f >= 1);
    li.classList.toggle('active', f < 1);
    li.querySelector('i').style.width = `${Math.round(100 * f)}%`;
    if (note !== undefined) li.querySelector('.note').textContent = note;
  },
};

function useClip(src, name) {
  state.clip = src;
  const v = $('pipe-video');
  if (!src.startsWith('blob:')) v.crossOrigin = 'anonymous'; else v.removeAttribute('crossorigin');
  v.src = src;
  v.hidden = false;
  $('clip-name').textContent = name;
  $('pipe-run').disabled = false;
  $('pipe-results').hidden = true;
}

$('pipe-example').addEventListener('click', () => useClip('examples/u19_inter_v_ajax_2012.mp4', 'Example: U19 Inter v Ajax, 2012 (16 s, CC BY 2.0)'));
$('pipe-file').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) useClip(URL.createObjectURL(f), f.name); });
$('pipe-run').addEventListener('click', async () => {
  const v = $('pipe-video');
  if (!state.clip || state.running) return;
  state.running = true;
  $('pipe-run').disabled = true;
  $('pipe-error').textContent = '';
  $('stages').querySelectorAll('li').forEach((li) => { li.className = ''; li.querySelector('i').style.width = '0'; li.querySelector('.note').textContent = ''; });
  $('pipe-progress').hidden = false;
  try {
    if (v.readyState < 1) await new Promise((ok) => v.addEventListener('loadedmetadata', ok, { once: true }));
    const result = await analyse(v, { sampleHz: Number($('pipe-hz').value), maxSeconds: Number($('pipe-max').value), calibEvery: 4 }, ui);
    window.pitchprofile = result;          // for inspection in the browser console
    $('pipe-results').hidden = false;
    v.hidden = true;                      // the results canvas shows the clip with every model's output on it
    show(result, {
      video: v, overlay: $('pipe-overlay'), map: $('pipe-map'), layers: $('pipe-layers'), time: $('pipe-time'),
      play: $('pipe-play'), seek: $('pipe-seek'),
      teams: $('pipe-teams'), players: $('pipe-players'), events: $('pipe-events'), summary: $('pipe-summary'), note: $('pipe-note'),
    });
    v.currentTime = 0;
    $('pipe-results').scrollIntoView({ behavior: 'smooth' });
  } catch (e) {
    console.error(e);
    $('pipe-error').textContent = 'The pipeline stopped: ' + e.message;
  } finally {
    state.running = false;
    $('pipe-run').disabled = false;
  }
});

/* ---------- Detector on one image ---------- */
async function detect(source, w, h) {
  const session = await M.session('detector');
  const { data, geometry } = D.letterbox(source, w, h);
  const [th, tw] = D.SIZE;
  const t = performance.now();
  const out = await session.run({ images: new ort.Tensor('float32', data, [1, 3, th, tw]) });
  const ms = performance.now() - t;
  const y = out[session.outputNames[0]];
  return { dets: D.postprocess(y.data, y.dims, geometry, w, h), ms };
}

const showConf = () => Number($('conf').value);

function paint() {
  const img = state.image, { dets, ms } = state.last, canvas = $('out');
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const kit = D.teams(ctx.getImageData(0, 0, canvas.width, canvas.height).data, canvas.width, dets, showConf());
  D.draw(ctx, dets, kit, showConf());
  const s = D.summary(dets, kit, showConf());
  $('summary').innerHTML = [
    ['Players', s.players], ['Team A (larger kit group)', s.teamA], ['Team B', s.teamB],
    ['Goalkeepers', s.goalkeepers], ['Referees', s.referees], ['Ball found', s.ball ? 'yes' : 'no'],
    ['Model time', `${ms.toFixed(0)} ms in this browser`],
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
  const shown = dets.map((d, i) => [d, kit[i]]).filter(([d]) => d.score >= showConf());
  $('json').textContent = JSON.stringify(shown.map(([d, team]) => ({
    box: d.box.map((v) => Math.round(v * 10) / 10), score: Math.round(d.score * 1000) / 1000, class: D.CLASSES[d.cls], team,
  })), null, 1);
  $('results').hidden = false;
}

async function detectImage() {
  if (!state.image || state.running) return;
  state.running = true;
  $('detect').disabled = true;
  try {
    const img = state.image;
    state.last = await detect(img, img.naturalWidth, img.naturalHeight);
    paint();
  } catch (e) {
    $('load-text').textContent = 'Detection failed: ' + e.message;
  } finally {
    state.running = false;
    $('detect').disabled = false;
  }
}

function useImage(src) {
  const img = new Image();
  // Hosted files may be redirected to a CDN on another domain: ask for CORS so the canvas can read them.
  if (!src.startsWith('blob:')) img.crossOrigin = 'anonymous';
  img.onload = () => {
    state.image = img;
    $('preview').crossOrigin = src.startsWith('blob:') ? null : 'anonymous';
    $('preview').src = src;
    $('results').hidden = true;
    detectImage();
  };
  img.src = src;
}

$('file').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) useImage(URL.createObjectURL(f)); });
$('detect').addEventListener('click', detectImage);
$('conf').addEventListener('input', () => {
  $('conf-value').textContent = Number($('conf').value).toFixed(2);
  if (state.last && state.image) paint();
});
document.querySelectorAll('[data-example]').forEach((b) => b.addEventListener('click', () => useImage(b.dataset.example)));

document.querySelectorAll('[data-tab]').forEach((t) => t.addEventListener('click', () => {
  document.querySelectorAll('[data-tab]').forEach((x) => x.setAttribute('aria-selected', x === t));
  document.querySelectorAll('[data-panel]').forEach((p) => (p.hidden = p.dataset.panel !== t.dataset.tab));
}));

// The detector loads straight away (the Image tab needs only it); the other three load when the pipeline runs.
M.session('detector', (f) => {
  $('load-bar').style.width = `${Math.round(100 * f)}%`;
  $('load-text').textContent = `Downloading the detector: ${Math.round(f * 67)} of 67 MB`;
}).then(() => {
  $('load-text').textContent = `Detector ready · ONNX Runtime Web, ${threads}`;
  $('load').classList.add('ready');
  document.querySelectorAll('[data-needs-model]').forEach((b) => (b.disabled = false));
  if (state.image) detectImage();
}).catch((e) => {
  $('load-text').textContent = 'The model could not be loaded: ' + e.message;
  $('load').classList.add('failed');
});
