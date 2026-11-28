/* Load the pipeline's ONNX models once, with download progress, and share the sessions. */

export const MODELS = {
  detector: { file: 'yolo26x_960x544_int8.onnx', mb: 67, label: 'Detector (our YOLO26x, INT8)' },
  pitch: { file: 'pitch_hrnet_960x540_int8.onnx', mb: 68, label: 'Pitch keypoints (NBJW HRNet, INT8)' },
  identity: { file: 'identity_vitb16_int8.onnx', mb: 89, label: 'Identity (our CLIP ViT-B/16, INT8)' },
  legibility: { file: 'legibility_resnet34_int8.onnx', mb: 21, label: 'Shirt legibility (ResNet-34, INT8)' },
};

const sessions = {};
const pending = {};

async function download(url, mb, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status})`);
  const total = Number(res.headers.get('content-length')) || mb * 1e6;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress?.(got / total, got, total);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

export function session(name, onProgress) {
  if (sessions[name]) return Promise.resolve(sessions[name]);
  if (!pending[name]) {
    const m = MODELS[name];
    pending[name] = download('./' + m.file, m.mb, onProgress)
      .then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }))
      .then((s) => (sessions[name] = s));
  }
  return pending[name];
}

export const loaded = (name) => !!sessions[name];
