/* Homographies: normalised DLT, RANSAC and point mapping (what OpenCV's findHomography does for the pipeline). */

/* Eigenvector of the smallest eigenvalue of a symmetric n x n matrix (cyclic Jacobi). */
function smallestEigenvector(A, n) {
  const a = A.map((r) => r.slice());
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-30) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (a[i][i] < a[best][best]) best = i;
  return v.map((r) => r[best]);
}

function normaliser(pts) {
  let mx = 0, my = 0;
  for (const [x, y] of pts) { mx += x; my += y; }
  mx /= pts.length; my /= pts.length;
  let d = 0;
  for (const [x, y] of pts) d += Math.hypot(x - mx, y - my);
  const s = Math.SQRT2 / Math.max(d / pts.length, 1e-9);
  return [[s, 0, -s * mx], [0, s, -s * my], [0, 0, 1]];
}

export const mul = (A, B) => A.map((r, i) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));

export function invert(M) {
  const [a, b, c] = M[0], [d, e, f] = M[1], [g, h, i] = M[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-15) return null;
  const inv = [[A, -(b * i - c * h), b * f - c * e], [B, a * i - c * g, -(a * f - c * d)], [C, -(a * h - b * g), a * e - b * d]];
  return inv.map((r) => r.map((v) => v / det));
}

export function apply(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}

/* Least-squares homography mapping src -> dst (at least 4 pairs), with Hartley normalisation. */
export function dlt(src, dst) {
  const Ts = normaliser(src), Td = normaliser(dst);
  const ns = src.map(([x, y]) => apply(Ts, x, y)), nd = dst.map(([x, y]) => apply(Td, x, y));
  const AtA = Array.from({ length: 9 }, () => new Array(9).fill(0));
  const add = (row) => { for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) AtA[i][j] += row[i] * row[j]; };
  for (let k = 0; k < ns.length; k++) {
    const [x, y] = ns[k], [u, v] = nd[k];
    add([-x, -y, -1, 0, 0, 0, u * x, u * y, u]);
    add([0, 0, 0, -x, -y, -1, v * x, v * y, v]);
  }
  const h = smallestEigenvector(AtA, 9);
  const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
  const TdInv = invert(Td);
  if (!TdInv) return null;
  const H = mul(mul(TdInv, Hn), Ts);
  return Math.abs(H[2][2]) > 1e-12 ? H.map((r) => r.map((v) => v / H[2][2])) : H;
}

/* RANSAC over 4-point samples, then a refit on the inliers. Returns {H, inliers mask}. */
export function ransac(src, dst, threshold, iterations = 2000) {
  const n = src.length;
  if (n < 4) return null;
  let best = null, bestCount = 0;
  const idx = [...Array(n).keys()];
  for (let it = 0; it < iterations; it++) {
    for (let k = 0; k < 4; k++) { const j = k + Math.floor(Math.random() * (n - k)); [idx[k], idx[j]] = [idx[j], idx[k]]; }
    const H = dlt(idx.slice(0, 4).map((i) => src[i]), idx.slice(0, 4).map((i) => dst[i]));
    if (!H) continue;
    const mask = src.map(([x, y], i) => {
      const [u, v] = apply(H, x, y);
      return Number.isFinite(u) && Math.hypot(u - dst[i][0], v - dst[i][1]) <= threshold;
    });
    const count = mask.filter(Boolean).length;
    if (count > bestCount) { bestCount = count; best = mask; if (count === n) break; }
  }
  if (!best || bestCount < 4) return null;
  const H = dlt(src.filter((_, i) => best[i]), dst.filter((_, i) => best[i]));
  return H ? { H, inliers: best } : null;
}

export const translate = (dx, dy) => [[1, 0, dx], [0, 1, dy], [0, 0, 1]];
