/* PitchProfile football detector, in the browser: the INT8 ONNX model is downloaded from this
   site and run locally with ONNX Runtime Web (WebAssembly). Nothing is uploaded anywhere. */
import * as D from './detector.js';

const MODEL = './yolo26x_960x544_int8.onnx';
const MODEL_MB = 67;
const $ = (id) => document.getElementById(id);
const state = { session: null, image: null, running: false };

ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;   // absolute: relative paths resolve from ort's own script
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;

async function fetchWithProgress(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the model (${res.status})`);
  const total = Number(res.headers.get('content-length')) || MODEL_MB * 1e6;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    $('load-bar').style.width = `${Math.min(100, (100 * got) / total)}%`;
    $('load-text').textContent = `Downloading the model: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`;
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

async function load() {
  try {
    const bytes = await fetchWithProgress(MODEL);
    $('load-text').textContent = 'Preparing the model…';
    state.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    $('load-text').textContent = `Model ready · ONNX Runtime Web, ${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''}`;
    $('load').classList.add('ready');
    document.querySelectorAll('[data-needs-model]').forEach((b) => (b.disabled = false));
    if (state.image) detectImage();
  } catch (e) {
    $('load-text').textContent = 'The model could not be loaded: ' + e.message;
    $('load').classList.add('failed');
  }
}

async function detect(source, w, h) {
  const { data, geometry } = D.letterbox(source, w, h);
  const [th, tw] = D.SIZE;
  const t = performance.now();
  const out = await state.session.run({ images: new ort.Tensor('float32', data, [1, 3, th, tw]) });
  const ms = performance.now() - t;
  const y = out[state.session.outputNames[0]];
  return { dets: D.postprocess(y.data, y.dims, geometry, w, h), ms };
}

function render(canvas, source, w, h, dets, showConf) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  const pixels = ctx.getImageData(0, 0, w, h).data;
  const kit = D.teams(pixels, w, dets, showConf);
  D.draw(ctx, dets, kit, showConf);
  return kit;
}

const showConf = () => Number($('conf').value);

function paint() {
  const img = state.image, { dets, ms } = state.last;
  const kit = render($('out'), img, img.naturalWidth, img.naturalHeight, dets, showConf());
  const s = D.summary(dets, kit, showConf());
  $('summary').innerHTML = [
    ['Players', s.players], ['Team A (larger kit group)', s.teamA], ['Team B', s.teamB],
    ['Goalkeepers', s.goalkeepers], ['Referees', s.referees], ['Ball found', s.ball ? 'yes' : 'no'],
    ['Model time', `${ms.toFixed(0)} ms in this browser`],
  ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
  const shown = dets.map((d, i) => [d, kit[i]]).filter(([d]) => d.score >= showConf());
  $('json').textContent = JSON.stringify(shown.map(([d, team]) => ({
    box: d.box.map((v) => Math.round(v * 10) / 10), score: Math.round(d.score * 1000) / 1000,
    class: D.CLASSES[d.cls], team,
  })), null, 1);
  $('results').hidden = false;
}

async function detectImage() {
  if (!state.session || !state.image || state.running) return;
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

$('file').addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (f) useImage(URL.createObjectURL(f));
});
$('detect').addEventListener('click', detectImage);
$('conf').addEventListener('input', () => {
  $('conf-value').textContent = Number($('conf').value).toFixed(2);
  if (state.last && state.image) paint();
});
document.querySelectorAll('[data-example]').forEach((b) => b.addEventListener('click', () => useImage(b.dataset.example)));

/* Video: step through the clip a third of a second at a time and annotate each frame. */
$('video-file').addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (f) { $('video').src = URL.createObjectURL(f); $('video-note').textContent = ''; }
});
$('video-run').addEventListener('click', async () => {
  const v = $('video');
  if (!v.src || state.running) return;
  state.running = true;
  $('video-run').disabled = true;
  const times = [];
  const end = Math.min(v.duration || 0, 20);
  try {
    for (let t = 0; t < end; t += 1 / 3) {
      v.currentTime = t;
      await new Promise((ok) => v.addEventListener('seeked', ok, { once: true }));
      const { dets, ms } = await detect(v, v.videoWidth, v.videoHeight);
      times.push(ms);
      render($('video-out'), v, v.videoWidth, v.videoHeight, dets, showConf());
      $('video-note').textContent = `Frame at ${t.toFixed(1)} s · ${ms.toFixed(0)} ms`;
    }
    times.sort((a, b) => a - b);
    $('video-note').textContent = `${times.length} frames of the first ${end.toFixed(0)} s, median ${times[times.length >> 1].toFixed(0)} ms a frame in this browser.`;
  } finally {
    state.running = false;
    $('video-run').disabled = false;
  }
});

document.querySelectorAll('[data-tab]').forEach((t) => t.addEventListener('click', () => {
  document.querySelectorAll('[data-tab]').forEach((x) => x.setAttribute('aria-selected', x === t));
  document.querySelectorAll('[data-panel]').forEach((p) => (p.hidden = p.dataset.panel !== t.dataset.tab));
}));

load();
