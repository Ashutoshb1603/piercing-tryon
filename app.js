import { FaceLandmarker, HandLandmarker, FilesetResolver } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs';
import { CANON, OCC_TRIS } from './mesh-data.js';
import {
  PRODUCTS, METALS, MIRROR, nostrilGeom, septumGeom, drawPin, drawRing, drawSeptum, renderThumb, ss,
  add, mul, sub, dot, norm, cross,
} from './render.js';
import { initGL, glReady, glSize, glFrame, glPlace, glDrop } from './gl-render.js';

// Overridable for offline / self-hosted use: ?wasm=...&model=...
const QS = new URLSearchParams(location.search);
const WASM_URL = QS.get('wasm') || 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm';
const MODEL_URL = QS.get('model') || 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const $ = (s) => document.querySelector(s);
const canvas = $('#view'), ctx = canvas.getContext('2d');
const glCanvas = $('#gl'), hasGL = glCanvas ? initGL(glCanvas) : false;
const video = $('#video');
const statusEl = $('#status'), hintEl = $('#hint');

// ---------------- state ----------------
const state = {
  tab: 'pin',
  pin: { id: 'solitaire', side: 'L', size: 1, up: 0, front: 0 },
  ring: { id: null, side: 'L', size: 1, up: 0, front: 0 },
  septum: { id: null, size: 1, up: 0 },
  mirror: true, debug: false, compare: false, zoom: false,
};
const prodById = (cat, id) => PRODUCTS[cat].find((p) => p.id === id);

// ---------------- affine fit: canonical (cm) -> live image space (px) ----------------
const FIT = (() => {
  const nose = [1, 2, 4, 5, 6, 19, 94, 195, 197, 168, 48, 49, 64, 98, 102, 129, 115, 131, 166, 75, 79, 20, 60, 97, 99, 141, 125, 44, 45, 59];
  const face = [33, 133, 10, 151, 9, 234, 127, 116, 50];
  const map = new Map();
  for (const i of nose) { map.set(i, 3); map.set(MIRROR[i], 3); }
  for (const i of face) { map.set(i, 1); map.set(MIRROR[i], 1); }
  const idx = [...map.keys()], w = idx.map((i) => map.get(i));
  // G = (Xᵀ W X)^-1 Xᵀ W   (4 x N), X rows = [x y z 1]
  const XtWX = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
  idx.forEach((i, k) => {
    const x = [...CANON[i], 1];
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) XtWX[a][b] += w[k] * x[a] * x[b];
  });
  const inv = invert4(XtWX);
  const G = Array.from({ length: 4 }, () => new Float64Array(idx.length));
  idx.forEach((i, k) => {
    const x = [...CANON[i], 1];
    for (let a = 0; a < 4; a++) { let s = 0; for (let b = 0; b < 4; b++) s += inv[a][b] * x[b]; G[a][k] = s * w[k]; }
  });
  return { idx, G };
})();

function invert4(m) {
  const n = 4, a = m.map((r, i) => [...r, ...[0, 1, 2, 3].map((j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c]; for (let j = 0; j < 2 * n; j++) a[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const f = a[r][c]; for (let j = 0; j < 2 * n; j++) a[r][j] -= f * a[c][j]; }
  }
  return a.map((r) => r.slice(n));
}
function inv3T(L) { // inverse-transpose of 3x3 (rows)
  const [a, b, c] = L[0], [d, e, f] = L[1], [g, h, i] = L[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C || 1e-9;
  const inv = [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
  return { T: [[inv[0][0], inv[1][0], inv[2][0]], [inv[0][1], inv[1][1], inv[2][1]], [inv[0][2], inv[1][2], inv[2][2]]], det };
}

// ---------------- One-Euro smoothing ----------------
class OneEuro {
  constructor(n, minCutoff = 1.6, beta = 0.012, dCutoff = 1.2) { Object.assign(this, { n, minCutoff, beta, dCutoff }); this.reset(); }
  reset() { this.x = null; this.dx = new Float64Array(this.n); this.t = 0; }
  static a(cut, dt) { const r = 2 * Math.PI * cut * dt; return r / (r + 1); }
  filter(v, t) {
    if (!this.x || t - this.t > 0.5) { this.x = Float64Array.from(v); this.dx.fill(0); this.t = t; return this.x; }
    const dt = Math.max(1e-3, t - this.t); this.t = t;
    const ad = OneEuro.a(this.dCutoff, dt);
    for (let i = 0; i < this.n; i++) {
      const dv = (v[i] - this.x[i]) / dt;
      this.dx[i] += ad * (dv - this.dx[i]);
      const cut = this.minCutoff + this.beta * Math.abs(this.dx[i]);
      this.x[i] += OneEuro.a(cut, dt) * (v[i] - this.x[i]);
    }
    return this.x;
  }
}
// Landmarks: calmer at rest (lower cutoff), still responsive on fast turns (beta).
// Speed-adaptive: calm when still (low minCutoff), near-zero lag when the head moves fast (higher beta).
const euro = new OneEuro(478 * 3, 1.0, 0.05, 1.0);
// Head pose (4x3 fitted transform): smoothed as one rigid object so jewelry follows the head.
// Pose values are in px-per-cm scale, so beta must be larger here to track fast turns.
const poseEuro = new OneEuro(12, 1.0, 0.5, 1.0);
// The tracker's head matrix: 16 values. Not smoothed here — the rendered pose is
// a bounded blend between consecutive detections (posePrev/poseCur below), so it
// reaches the detected pose in ~90 ms instead of chasing it asymptotically.

// ---------------- hands: fingers and palms in front of the face hide the jewelry ----------------
const HAND_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
let handLM = null;
let handSegs = []; // capsules in live px: [ax, ay, bx, by, radius]
const HAND_BONES = [[0, 5], [5, 9], [9, 13], [13, 17], [0, 17], [1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12], [13, 14], [14, 15], [15, 16], [17, 18], [18, 19], [19, 20]];
const segDist = (px, py, s) => {
  const vx = s[2] - s[0], vy = s[3] - s[1], wx = px - s[0], wy = py - s[1];
  const L = vx * vx + vy * vy || 1e-9, t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / L));
  return Math.hypot(px - (s[0] + vx * t), py - (s[1] + vy * t));
};
const handHit = (x, y) => { for (const s of handSegs) if (segDist(x, y, s) < s[4]) return true; return false; };
function buildHandSegs(res, W) {
  const segs = [];
  for (const lm of res?.landmarks || []) {
    const P = lm.map((p) => [p.x * W, p.y * W]); // x and y share the same px scale
    for (const [a, b] of HAND_BONES) {
      const palm = a === 0 || b === 0 || (a >= 5 && a <= 17 && a % 4 === 1 && b % 4 === 1);
      segs.push([P[a][0], P[a][1], P[b][0], P[b][1], palm ? 0.06 * W : 0.028 * W]);
    }
  }
  return segs;
}
async function initHands(fileset) {
  try {
    const opts = (delegate) => ({ baseOptions: { modelAssetPath: HAND_URL, delegate }, runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
    try { handLM = await HandLandmarker.createFromOptions(fileset, opts('GPU')); }
    catch { handLM = await HandLandmarker.createFromOptions(fileset, opts('CPU')); }
  } catch (e) { console.warn('Hand model unavailable; fingers will not hide jewelry', e); }
}

// ---------------- per-frame model ----------------
const swing = new Map();
const light = { k: 1, tint: [1, 1, 1] };
const lightCanvas = document.createElement('canvas'); lightCanvas.width = lightCanvas.height = 10;
const lctx = lightCanvas.getContext('2d', { willReadFrequently: true });

function buildFrame(flat, W, H, t, pose, raw) {
  const live = new Array(468);
  for (let i = 0; i < 468; i++) live[i] = [flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]];
  // Stable head pose from MediaPipe's facial transformation matrix (column-major 4x4, cm).
  // The whole face is projected rigidly: no per-landmark jitter, so the jewelry moves as one head.
  const usePose = !!pose && pose.length === 16;
  const PF = 1.02 * W, PCX = W / 2, PCY = H / 2;
  const PM = usePose ? Array.from(pose) : null;
  const pxform = (X) => [
    PM[0] * X[0] + PM[4] * X[1] + PM[8] * X[2] + PM[12],
    PM[1] * X[0] + PM[5] * X[1] + PM[9] * X[2] + PM[13],
    PM[2] * X[0] + PM[6] * X[1] + PM[10] * X[2] + PM[14],
  ];
  const pproj0 = (X) => { const c = pxform(X), d = Math.max(1e-3, -c[2]); return [PCX + (PF * c[0]) / d, PCY - (PF * c[1]) / d, d]; };
  // The pose matrix tracks the head rigidly but its projection disagrees with the
  // detected landmarks in both offset AND scale (the PF focal estimate is only
  // approximate, so the projected face can be much larger than the real one). Correct
  // it with a similarity transform anchored at the detected nose: rescale projected
  // offsets so the projected rigid spans match the detected ones, then land
  // the projected nose on the detected nose.
  const nose3d = usePose ? pproj0(CANON[4]) : [0, 0, 1];
  // Measure the scale error on rigid skull points only: the chin moves with the jaw
  // (opening the mouth would make the overlay breathe), so use eye↔eye and nose↔forehead.
  let corrS = 1;
  if (usePose && raw) {
    const spans = [[33, 263], [4, 10]]; // outer-eye pair + nose→forehead
    let dP = 0, dR = 0;
    for (const [a, b] of spans) {
      const pa = pproj0(CANON[a]), pb = pproj0(CANON[b]);
      dP += Math.hypot(pb[0] - pa[0], pb[1] - pa[1]);
      dR += Math.hypot(raw[b * 3] - raw[a * 3], raw[b * 3 + 1] - raw[a * 3 + 1]);
    }
    if (dP > 1e-3) corrS = dR / dP;
  }
  const pproj = (X) => {
    const q = pproj0(X);
    return [raw[4 * 3] + (q[0] - nose3d[0]) * corrS, raw[4 * 3 + 1] + (q[1] - nose3d[1]) * corrS, q[2]];
  };
  let pppc = 1;
  if (usePose) {
    const dn = pproj(CANON[1])[2];
    pppc = corrS * PF / dn; // px per cm at the nose, at the corrected projection scale
    // Keep live[] as the DETECTED landmarks: the canonical model's proportions don't
    // match a real face, so occlusion and anchoring must test against the real surface.
  }
  const B = [0, 1, 2, 3].map(() => [0, 0, 0]);
  FIT.idx.forEach((li, k) => {
    const p = live[li];
    for (let a = 0; a < 4; a++) { const g = FIT.G[a][k]; B[a][0] += g * p[0]; B[a][1] += g * p[1]; B[a][2] += g * p[2]; }
  });
  if (mode === 'camera') {
    const sm = poseEuro.filter(Float64Array.from(B.flat()), t / 1000);
    for (let a = 0; a < 4; a++) for (let k = 0; k < 3; k++) B[a][k] = sm[a * 3 + k];
  }
  const { T: NT, det } = inv3T([B[0], B[1], B[2]]);
  void det;
  const ppc = usePose ? pppc : (Math.hypot(...B[0]) + Math.hypot(...B[1])) / 2;
  const apply = (X) => [
    X[0] * B[0][0] + X[1] * B[1][0] + X[2] * B[2][0] + B[3][0],
    X[0] * B[0][1] + X[1] * B[1][1] + X[2] * B[2][1] + B[3][1],
    X[0] * B[0][2] + X[1] * B[1][2] + X[2] * B[2][2] + B[3][2],
  ];
  const map = (X, anc) => {
    if (usePose) {
      const q = pproj(X);
      // Anchor each point to its own detected-landmark neighborhood — the projection
      // keeps the rigid rotation/scale, the anchor supplies the true position (and z).
      // Anchors read `raw`, not the euro-smoothed `live`, or the jewelry would trail
      // the smoothing lag during head shakes.
      let ax = raw[4 * 3], ay = raw[4 * 3 + 1], az = raw[4 * 3 + 2], c = nose3d;
      if (anc) {
        ax = 0; ay = 0; az = 0;
        anc.idx.forEach((i, k) => { ax += raw[i * 3] * anc.w[k]; ay += raw[i * 3 + 1] * anc.w[k]; az += raw[i * 3 + 2] * anc.w[k]; });
        c = pproj(anc.c);
      }
      return [q[0] + ax - c[0], q[1] + ay - c[1], q[2] * pppc + az - c[2] * pppc];
    }
    const p = apply(X);
    if (!anc) return p;
    let ax = 0, ay = 0, az = 0;
    anc.idx.forEach((i, k) => { ax += live[i][0] * anc.w[k]; ay += live[i][1] * anc.w[k]; az += live[i][2] * anc.w[k]; });
    const c = apply(anc.c);
    return [p[0] + ax - c[0], p[1] + ay - c[1], p[2] + az - c[2]];
  };
  const facing = (n) => {
    if (usePose) {
      const v = [PM[0] * n[0] + PM[4] * n[1] + PM[8] * n[2], PM[1] * n[0] + PM[5] * n[1] + PM[9] * n[2], PM[2] * n[0] + PM[6] * n[1] + PM[10] * n[2]];
      // Pose space has depth = -z (camera looks along -z, see pproj0), opposite to
      // landmark space (+z toward the camera), so the sign flips between the two paths.
      return v[2] / (Math.hypot(v[0], v[1], v[2]) || 1);
    }
    const v = [
      n[0] * NT[0][0] + n[1] * NT[1][0] + n[2] * NT[2][0],
      n[0] * NT[0][1] + n[1] * NT[1][1] + n[2] * NT[2][1],
      n[0] * NT[0][2] + n[1] * NT[1][2] + n[2] * NT[2][2],
    ];
    return -v[2] / (Math.hypot(v[0], v[1], v[2]) || 1); // camera looks along +z in landmark space
  };
  let tris = null;
  const occ = (q, extra = 0) => {
    if (handHit(q[0], q[1])) return 0; // a finger or palm in front of the point hides it
    if (!tris) {
      tris = [];
      for (const [a, b, c] of OCC_TRIS) {
        const A = live[a], Bv = live[b], C = live[c];
        const d = (Bv[1] - C[1]) * (A[0] - C[0]) + (C[0] - Bv[0]) * (A[1] - C[1]);
        if (Math.abs(d) < 1e-6) continue;
        tris.push({ A, B: Bv, C, d, x0: Math.min(A[0], Bv[0], C[0]), x1: Math.max(A[0], Bv[0], C[0]), y0: Math.min(A[1], Bv[1], C[1]), y1: Math.max(A[1], Bv[1], C[1]) });
      }
    }
    const [x, y, z] = q; let zf = Infinity;
    for (const T of tris) {
      if (x < T.x0 || x > T.x1 || y < T.y0 || y > T.y1) continue;
      const l1 = ((T.B[1] - T.C[1]) * (x - T.C[0]) + (T.C[0] - T.B[0]) * (y - T.C[1])) / T.d;
      const l2 = ((T.C[1] - T.A[1]) * (x - T.C[0]) + (T.A[0] - T.C[0]) * (y - T.C[1])) / T.d;
      const l3 = 1 - l1 - l2;
      if (l1 < -1e-4 || l2 < -1e-4 || l3 < -1e-4) continue;
      const zz = l1 * T.A[2] + l2 * T.B[2] + l3 * T.C[2];
      if (zz < zf) zf = zz;
    }
    if (zf === Infinity) return 1;
    const eps = (0.06 + extra) * ppc, band = 0.08 * ppc;
    return 1 - ss(eps, eps + band, z - zf);
  };
  const dangle = (key, pv, L) => {
    let s = swing.get(key);
    if (!s || Math.hypot(s.x - pv[0], s.y - pv[1]) > L * 4) s = { x: pv[0], y: pv[1] + L, px: pv[0], py: pv[1] + L };
    const nx = s.x + (s.x - s.px) * 0.86, ny = s.y + (s.y - s.py) * 0.86 + L * 0.06;
    s.px = s.x; s.py = s.y;
    const dx = nx - pv[0], dy = ny - pv[1], d = Math.hypot(dx, dy) || 1;
    s.x = pv[0] + (dx / d) * L; s.y = pv[1] + (dy / d) * L;
    swing.set(key, s);
    return [s.x, s.y];
  };
  return { live, B, ppc, map, facing, occ, dangle, light, t, thumb: false, W, H };
}

function sampleLight(src, F) {
  const c = F.live[1], s = 1.6 * F.ppc;
  try {
    lctx.drawImage(src, c[0] - s, c[1] - s * 0.6, 2 * s, 2 * s, 0, 0, 10, 10);
    const d = lctx.getImageData(0, 0, 10, 10).data;
    let r = 0, g = 0, b = 0; for (let i = 0; i < d.length; i += 4) { r += d[i]; g += d[i + 1]; b += d[i + 2]; }
    const n = d.length / 4; r /= n * 255; g /= n * 255; b /= n * 255;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b, m = (r + g + b) / 3 || 1;
    const k = Math.min(1.12, Math.max(0.58, 0.42 + 0.9 * lum));
    const tint = [r / m, g / m, b / m].map((x) => 1 + 0.22 * (x - 1));
    light.k += (k - light.k) * 0.25;
    for (let i = 0; i < 3; i++) light.tint[i] += (tint[i] - light.tint[i]) * 0.25;
  } catch { /* ignore */ }
}

// ---------------- drawing the look ----------------
function sidesOf(s) { return s === 'B' ? ['L', 'R'] : [s]; }

function drawLook(F) {
  const pin = state.pin.id && prodById('pin', state.pin.id);
  const ring = state.ring.id && prodById('ring', state.ring.id);
  const sep = state.septum.id && prodById('septum', state.septum.id);
  const wornKeys = new Set();
  if (sep) {
    const G = septumGeom(state.septum.up);
    if (sep.glb && hasGL) {
      // the 3D occluder handles true depth; the 2D test would hide a piece that
      // legitimately hangs below the columella
      const vis = 1;
      wornKeys.add('septum');
      glPlace(F, 'septum', 'septum', G, sep, state.septum.size, vis);
    } else drawSeptum(ctx, F, G, sep, state.septum.size);
  }
  const pinSides = pin ? sidesOf(state.pin.side) : [];
  if (ring) {
    for (const side of sidesOf(state.ring.side)) {
      const shared = pinSides.includes(side);
      const G = nostrilGeom(side, state.ring.up - (shared ? 0.6 : 0), state.ring.front - (shared ? 1.2 : 0), 'ring');
      if (ring.glb && hasGL) {
        const vis = ss(-0.6, -0.15, F.facing(G.n)) * F.occ(F.map(G.P, G.anchor), 0.1);
        const key = 'ring' + side;
        wornKeys.add(key);
        glPlace(F, key, 'ring', G, ring, state.ring.size, vis);
      } else drawRing(ctx, F, G, ring, state.ring.size);
    }
  }
  if (pin) {
    for (const side of pinSides) {
      const G = nostrilGeom(side, state.pin.up, state.pin.front);
      if (pin.glb && hasGL) {
        const r = pin.size * (pin.r || pin.d / 2 || 0.3);
        const c = add(G.P, mul(G.n, r * 0.35));
        const vis = F.occ(F.map(c, G.anchor), 0.12) * ss(-0.02, 0.22, F.facing(G.n));
        const key = 'pin' + side;
        wornKeys.add(key);
        glPlace(F, key, 'pin', G, pin, state.pin.size, vis);
      } else drawPin(ctx, F, G, pin, state.pin.size);
    }
  }
  for (const k of ['septum', 'ringL', 'ringR', 'pinL', 'pinR']) if (!wornKeys.has(k)) glDrop(k);
  if (hasGL) glFrame(F, septumGeom().anchor);
}

function drawDebug(F) {
  ctx.save();
  ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(0,255,200,0.25)';
  for (const [a, b, c] of OCC_TRIS) {
    const A = F.live[a], B = F.live[b], C = F.live[c];
    ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.lineTo(C[0], C[1]); ctx.closePath(); ctx.stroke();
  }
  ctx.fillStyle = '#ff3b6b';
  for (const i of FIT.idx) { const p = F.map(CANON[i]); ctx.beginPath(); ctx.arc(p[0], p[1], 1.6, 0, 7); ctx.fill(); }
  for (const side of ['L', 'R']) {
    const G = nostrilGeom(side);
    const p = F.map(G.P, G.anchor), q = F.map([G.P[0] + G.n[0] * 0.5, G.P[1] + G.n[1] * 0.5, G.P[2] + G.n[2] * 0.5], G.anchor);
    ctx.strokeStyle = '#ffd400'; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    ctx.fillStyle = '#ffd400'; ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, 7); ctx.fill();
  }
  const S = septumGeom(); const sp = F.map(S.S, S.anchor);
  ctx.fillStyle = '#4da3ff'; ctx.beginPath(); ctx.arc(sp[0], sp[1], 3, 0, 7); ctx.fill();
  ctx.restore();
  // Probe the same visibility terms the jewelry uses, for the selected pieces.
  let probe = '';
  const pinP = state.pin.id && prodById('pin', state.pin.id);
  if (pinP) {
    const G = nostrilGeom(state.pin.side === 'B' ? 'L' : state.pin.side, state.pin.up, state.pin.front);
    const lift = pinP.type === 'ball' || pinP.type === 'pearl' ? pinP.r * 0.85 : pinP.r * 0.35;
    probe += ` · pin: occ ${F.occ(F.map(add(G.P, mul(G.n, lift)), G.anchor), 0.12).toFixed(2)}, face ${F.facing(G.n).toFixed(2)}`;
  }
  const ringP = state.ring.id && prodById('ring', state.ring.id);
  if (ringP) {
    const G = nostrilGeom(state.ring.side === 'B' ? 'L' : state.ring.side, state.ring.up - 0.6, state.ring.front - 1.2, 'ring');
    probe += ` · ring: occ ${F.occ(F.map(G.P, G.anchor), 0.08).toFixed(2)}, face ${F.facing(G.n).toFixed(2)}`;
  }
  dbgText = `ppc ${F.ppc.toFixed(1)} px/cm · L-facing ${F.facing(nostrilGeom('L').n).toFixed(2)} · R-facing ${F.facing(nostrilGeom('R').n).toFixed(2)} · light ${light.k.toFixed(2)}${probe}`;
}
let dbgText = '';

// ---------------- tracking loop ----------------
let landmarker = null, mode = 'idle', source = null, lastVideoTime = -1, lastResult = null, frameNo = 0;
let fpsT = performance.now(), fpsN = 0, fps = 0;
// Frame↔pose alignment: detection is synchronous and blocks the main thread, so
// the video can present newer frames than the one the pose was computed on and
// the jewelry trails the head during fast shakes. Each detection snapshots the
// exact video frame it ran on (`snap`) and that snapshot is what gets drawn.
// detStamp keeps MediaPipe timestamps strictly increasing across camera/photo
// switches, whose media clocks restart near zero.
let detStamp = 0, handTick = 0, lastHandRes = null, hadFace = false, lastDetAt = 0;
// Pose blend: detections land at ~detection-rate, so instead of a laggy catch-up
// filter the rendered pose glides from the previous detection to the newest one
// over one detection interval (capped at 90 ms). The pose can never drift
// further than that from the drawn frame.
let posePrev = null, poseCur = null, poseT0 = 0, poseDur = 90, detTick = 0, lastDetTick = -1;
const snap = document.createElement('canvas'), snapCtx = snap.getContext('2d');

async function initModel() {
  setStatus('Loading face model…', 'busy');
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: false, outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
  catch (e) { console.warn('GPU delegate failed, using CPU', e); landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
  landmarker._mode = 'VIDEO';
  initHands(fileset); // non-blocking: the face model is enough to start
  setStatus('Model ready', 'ok');
  $('#startCam').disabled = false; $('#startCam').textContent = 'Start camera';
}
const modelReady = initModel().catch((e) => { console.error(e); setStatus('Could not load face model', 'err'); });

async function setRunMode(m) {
  if (landmarker && landmarker._mode !== m) { await landmarker.setOptions({ runningMode: m }); landmarker._mode = m; }
}

async function startCamera() {
  await modelReady; if (!landmarker) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = stream; await video.play();
    await setRunMode('VIDEO');
    mode = 'camera'; source = video; euro.reset(); poseEuro.reset(); swing.clear(); lastResult = null; hadFace = false; posePrev = null; poseCur = null;
    state.mirror = true; syncToggles();
    $('#startOverlay').classList.add('hidden'); document.body.classList.add('live');
    $('#backCam').hidden = true;
  } catch (e) {
    console.error(e);
    setStatus('Camera blocked — allow access or upload a photo', 'err');
  }
}

async function usePhoto(file) {
  await modelReady; if (!landmarker) return;
  const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
  await setRunMode('IMAGE');
  const res = landmarker.detect(img);
  mode = 'photo'; source = img; euro.reset(); swing.clear(); handSegs = [];
  lastResult = res; state.mirror = false; syncToggles();
  $('#startOverlay').classList.add('hidden'); document.body.classList.add('live');
  $('#backCam').hidden = false;
  if (!res.faceLandmarks?.length) setStatus('No face found in that photo', 'err');
}

function loop() {
  requestAnimationFrame(loop);
  if (!source) return;
  const W = source.videoWidth || source.naturalWidth, H = source.videoHeight || source.naturalHeight;
  if (!W || !H) return;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; if (hasGL) glSize(W, H); }
  const now = performance.now();
  // Some browsers keep video.currentTime frozen on live camera streams; if the
  // clock has not advanced for a while, run detection anyway rather than never.
  const clockAlive = video.currentTime !== lastVideoTime;
  if (mode === 'camera' && video.readyState >= 2 && (clockAlive || now - lastDetAt > 200)) {
    if (clockAlive) lastVideoTime = video.currentTime;
    const sinceDet = now - lastDetAt;
    lastDetAt = now;
    if (snap.width !== W || snap.height !== H) { snap.width = W; snap.height = H; }
    snapCtx.drawImage(video, 0, 0, W, H); // the same frame detection is about to see
    // Advance the MediaPipe timestamp by the real elapsed interval so its internal
    // landmark smoothing sees honest frame spacing even when the video clock is frozen.
    detStamp = Math.max(detStamp + Math.max(1e-3, Math.min(sinceDet, 1000)), video.currentTime * 1000);
    let detOk = false;
    try { lastResult = landmarker.detectForVideo(video, detStamp); detTick++; detOk = true; }
    catch (e) { console.warn('face detection failed this frame', e); }
    if (handLM && handTick++ % 3 === 0) { // every 3rd frame; capsules and lastHandRes persist between runs
      try { lastHandRes = handLM.detectForVideo(video, detStamp); handSegs = buildHandSegs(lastHandRes, W); } catch { handSegs = []; }
    }
    fpsN++;
    if (rec) logRecFrame(now, detOk ? lastResult : null, lastHandRes);
  }
  if (now - fpsT > 1000) { fps = (fpsN * 1000) / (now - fpsT); fpsN = 0; fpsT = now; }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(mode === 'camera' && snap.width ? snap : source, 0, 0, W, H);
  const lm = lastResult?.faceLandmarks?.[0];
  if (!lm) {
    updateView(null);
    if (glCanvas) glCanvas.style.visibility = 'hidden';
    hintEl.classList.toggle('show', mode === 'camera');
    if (mode === 'camera') setStatus(`Looking for your face… · ${fps.toFixed(0)} fps`, 'busy');
    swing.clear(); hadFace = false; return;
  }
  // Face is back after a miss: the smoothing filters still hold the old pose and
  // would blend it in over several frames, leaving the jewelry floating where the
  // head used to be. Snap them to the fresh detection instead.
  if (!hadFace && mode === 'camera') { euro.reset(); poseEuro.reset(); posePrev = null; poseCur = null; }
  hadFace = true;
  hintEl.classList.remove('show');
  const raw = new Float64Array(478 * 3);
  for (let i = 0; i < lm.length && i < 478; i++) { raw[i * 3] = lm[i].x * W; raw[i * 3 + 1] = lm[i].y * H; raw[i * 3 + 2] = lm[i].z * W; }
  const flat = mode === 'camera' ? euro.filter(raw, now / 1000) : raw;
  const pm = lastResult?.facialTransformationMatrixes?.[0]?.data;
  if (mode === 'camera' && pm && detTick !== lastDetTick) {
    lastDetTick = detTick;
    poseDur = Math.min(90, Math.max(16, now - poseT0)); // interval between detections, capped at 90 ms
    posePrev = poseCur || Float64Array.from(pm);
    poseCur = Float64Array.from(pm);
    poseT0 = now;
  }
  let pose = null;
  if (pm) {
    if (mode === 'camera' && poseCur) {
      const k = Math.min(1, (now - poseT0) / poseDur); // reaches the detected pose right as the next one lands
      pose = poseCur.map((v, i) => posePrev[i] + (v - posePrev[i]) * k);
    } else pose = pm;
  }
  const F = buildFrame(flat, W, H, now, pose, raw);
  if (QS.has('test')) { window.__F = F; window.__dbg = { rawNose: [raw[4 * 3], raw[4 * 3 + 1]], usePose: !!pose }; }
  if (frameNo++ % 6 === 0) sampleLight(source, F);
  updateView(F);
  if (!state.compare && F) drawLook(F);
  // the WebGL layer keeps its last frame: hide it when jewelry isn't being drawn,
  // or Compare / a lost face would leave pieces floating on the raw video
  if (glCanvas) glCanvas.style.visibility = (!state.compare && F) ? 'visible' : 'hidden';
  if (state.debug) drawDebug(F);
  if (mode === 'camera') setStatus(rec ? `● Recording · ${fps.toFixed(0)} fps` : `Tracking · ${fps.toFixed(0)} fps`, rec ? 'err' : 'ok');
  else setStatus('Photo mode', 'ok');
  $('#debugInfo').textContent = state.debug ? dbgText : '';
}
requestAnimationFrame(loop);

// ---------------- view transform (mirror + close-up zoom around the nose) ----------------
const view = { z: 1, nx: null, ny: null };
function updateView(F) {
  const el = canvas.parentElement.getBoundingClientRect(), W = canvas.width, H = canvas.height;
  if (!W || !el.width) return;
  const cover = mode !== 'photo';
  const sc = cover ? Math.max(el.width / W, el.height / H) : Math.min(el.width / W, el.height / H);
  const ox = (el.width - W * sc) / 2, oy = (el.height - H * sc) / 2;
  if (F) {
    const tx = ox + F.live[4][0] * sc, ty = oy + F.live[4][1] * sc;
    view.nx = view.nx == null ? tx : view.nx + (tx - view.nx) * 0.25;
    view.ny = view.ny == null ? ty : view.ny + (ty - view.ny) * 0.25;
  }
  const target = state.zoom && view.nx != null ? (mode === 'photo' ? 3.2 : 2.3) : 1;
  view.z += (target - view.z) * 0.15; if (Math.abs(view.z - target) < 0.002) view.z = target;
  const z = view.z, k = Math.min(1, (z - 1) / 1.3);
  const nx = view.nx ?? el.width / 2, ny = view.ny ?? el.height / 2;
  const cx = nx + (el.width / 2 - nx) * k, cy = ny + (el.height * 0.45 - ny) * k;
  const a = state.mirror ? -z : z, e = state.mirror ? el.width - cx + z * nx : cx - z * nx, f = cy - z * ny;
  canvas.style.transform = `matrix(${a},0,0,${z},${e},${f})`;
  if (glCanvas) glCanvas.style.transform = canvas.style.transform;
}

function setStatus(text, kind) {
  if (statusEl.textContent !== text) statusEl.textContent = text;
  statusEl.dataset.kind = kind;
}

// ---------------- UI ----------------
const TABS = { pin: 'Nose Pin', ring: 'Nose Ring', septum: 'Septum' };

function buildUI() {
  const tabs = $('#tabs');
  tabs.innerHTML = '';
  for (const [k, label] of Object.entries(TABS)) {
    const b = document.createElement('button');
    b.className = 'tab'; b.dataset.tab = k; b.innerHTML = `<span>${label}</span><i class="dot"></i>`;
    b.onclick = () => { state.tab = k; render(); };
    tabs.appendChild(b);
  }
  render();
}

function render() {
  document.querySelectorAll('.tab').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === state.tab);
    b.querySelector('.dot').classList.toggle('on', !!state[b.dataset.tab].id);
  });
  const cat = state.tab, s = state[cat];
  const grid = $('#grid'); grid.innerHTML = '';
  const none = document.createElement('button');
  none.className = 'card none' + (s.id ? '' : ' selected');
  none.innerHTML = '<div class="thumb empty"><svg viewBox="0 0 24 24" width="26" height="26"><circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M6 18 18 6" stroke="currentColor" stroke-width="1.5"/></svg></div><div class="meta"><b>None</b><small>Remove</small></div>';
  none.onclick = () => { s.id = null; render(); };
  grid.appendChild(none);
  for (const p of PRODUCTS[cat]) {
    if (p.glb && !hasGL) continue; // no WebGL: a 3D piece could never render
    const b = document.createElement('button');
    b.className = 'card' + (s.id === p.id ? ' selected' : '');
    const cv = document.createElement('canvas'); cv.width = cv.height = 160; cv.className = 'thumb';
    renderThumb(cv, cat, p);
    b.appendChild(cv);
    const m = document.createElement('div'); m.className = 'meta';
    m.innerHTML = `<b>${p.name}</b><small>${p.note}</small><em>${METALS[p.metal].name}</em>`;
    b.appendChild(m);
    b.onclick = () => { s.id = p.id; render(); };
    grid.appendChild(b);
  }
  renderControls();
  renderWearing();
}

function renderControls() {
  const cat = state.tab, s = state[cat], box = $('#controls');
  const prod = s.id && prodById(cat, s.id);
  const sizeLabel = () => {
    if (!prod) return '';
    const mm = cat === 'pin' ? prod.r * 2 * s.size * 10 : prod.d * s.size * 10;
    return `${mm.toFixed(1)} mm`;
  };
  let html = '';
  if (cat !== 'septum') {
    html += `<div class="row"><label>Nostril</label><div class="seg" id="side">
      ${[['L', 'Left'], ['R', 'Right'], ['B', 'Both']].map(([v, t]) => `<button data-v="${v}" class="${s.side === v ? 'on' : ''}">${t}</button>`).join('')}
    </div></div>`;
  }
  html += slider('size', cat === 'pin' ? 'Stud size' : 'Diameter', 0.7, 1.6, 0.05, s.size, sizeLabel());
  html += slider('up', 'Height', cat === 'septum' ? -1.5 : -2, cat === 'septum' ? 1.5 : 2, 0.1, s.up, `${s.up > 0 ? '+' : ''}${s.up.toFixed(1)} mm`);
  if (cat !== 'septum') html += slider('front', 'Front / back', -2, 2, 0.1, s.front, `${s.front > 0 ? '+' : ''}${s.front.toFixed(1)} mm`);
  html += `<button class="link" id="resetPos">Reset placement</button>`;
  box.innerHTML = html;
  box.classList.toggle('disabled', !prod);
  box.querySelectorAll('#side button').forEach((b) => (b.onclick = () => { s.side = b.dataset.v; renderControls(); }));
  box.querySelectorAll('input[type=range]').forEach((inp) => {
    inp.oninput = () => {
      s[inp.name] = parseFloat(inp.value);
      const out = inp.closest('.row').querySelector('output');
      out.textContent = inp.name === 'size' ? sizeLabel() : `${s[inp.name] > 0 ? '+' : ''}${s[inp.name].toFixed(1)} mm`;
    };
  });
  $('#resetPos').onclick = () => { s.size = 1; s.up = 0; if ('front' in s) s.front = 0; renderControls(); };
}

function slider(name, label, min, max, step, val, out) {
  return `<div class="row"><label>${label}</label><input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${val}"><output>${out}</output></div>`;
}

function renderWearing() {
  const w = $('#wearing'); w.innerHTML = '';
  const sideTxt = { L: 'left', R: 'right', B: 'both sides' };
  for (const cat of ['pin', 'ring', 'septum']) {
    const s = state[cat]; if (!s.id) continue;
    const p = prodById(cat, s.id);
    const chip = document.createElement('span'); chip.className = 'chip';
    chip.innerHTML = `${p.name}${cat !== 'septum' ? ` <i>· ${sideTxt[s.side]}</i>` : ''} <button aria-label="Remove">×</button>`;
    chip.querySelector('button').onclick = () => { s.id = null; render(); };
    w.appendChild(chip);
  }
  if (!w.children.length) w.innerHTML = '<span class="muted">Nothing selected — pick a piece above.</span>';
}

function syncToggles() {
  canvas.classList.toggle('contain', mode === 'photo');
  if (glCanvas) glCanvas.classList.toggle('contain', mode === 'photo');
  $('#mirrorBtn').classList.toggle('on', state.mirror);
  $('#debugBtn').classList.toggle('on', state.debug);
  $('#zoomBtn').classList.toggle('on', state.zoom);
  $('#recBtn').classList.toggle('rec', !!rec);
  $('#recBtn span').textContent = rec ? 'Stop' : 'Record';
}

// ---------------- recording: raw camera clip + per-frame tracking log (for training data) ----------------
let rec = null, recChunks = [], recLog = [], recT0 = 0;
const NOSE_IDS = [1, 4, 5, 6, 19, 94, 168, 195];
function logRecFrame(now, face, hands) {
  const pick = (lm) => lm.map((p) => [+p.x.toFixed(5), +p.y.toFixed(5)]);
  recLog.push({
    t: +((now - recT0) / 1000).toFixed(3),
    face: face?.faceLandmarks?.[0] ? NOSE_IDS.map((i) => { const p = face.faceLandmarks[0][i]; return [+p.x.toFixed(5), +p.y.toFixed(5)]; }) : null,
    hands: (hands?.landmarks || []).map(pick),
    handedness: (hands?.handedness || []).map((h) => h[0]?.categoryName),
  });
}
function download(url, name) {
  const a = document.createElement('a'); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
}
function toggleRecord() {
  if (rec) { rec.stop(); return; }
  const stream = video.srcObject;
  if (!stream || mode !== 'camera') { setStatus('Start the camera to record', 'err'); return; }
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((m) => MediaRecorder.isTypeSupported(m));
  rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  recChunks = []; recLog = []; recT0 = performance.now();
  rec.ondataavailable = (e) => { if (e.data.size) recChunks.push(e.data); };
  rec.onstop = () => {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    download(URL.createObjectURL(new Blob(recChunks, { type: 'video/webm' })), `nose-tryon-clip-${stamp}.webm`);
    const lines = recLog.map((r) => JSON.stringify(r)).join('\n');
    download(URL.createObjectURL(new Blob([lines], { type: 'application/x-ndjson' })), `nose-tryon-clip-${stamp}.tracking.jsonl`);
    rec = null; recChunks = []; recLog = []; syncToggles();
    setStatus('Clip saved', 'ok');
  };
  rec.start(1000);
  syncToggles();
  setStatus('Recording…', 'busy');
}
$('#recBtn').onclick = toggleRecord;

// toolbar
const cmp = $('#compareBtn');
const setCompare = (v) => { state.compare = v; cmp.classList.toggle('on', v); };
cmp.addEventListener('pointerdown', (e) => { e.preventDefault(); setCompare(true); });
['pointerup', 'pointerleave', 'pointercancel'].forEach((ev) => cmp.addEventListener(ev, () => setCompare(false)));
window.addEventListener('keydown', (e) => { if (e.key === 'c' && !e.repeat && document.activeElement.tagName !== 'INPUT') setCompare(true); });
window.addEventListener('keyup', (e) => { if (e.key === 'c') setCompare(false); });
$('#mirrorBtn').onclick = () => { state.mirror = !state.mirror; syncToggles(); };
$('#zoomBtn').onclick = () => { state.zoom = !state.zoom; syncToggles(); };
$('#debugBtn').onclick = () => { state.debug = !state.debug; syncToggles(); };
$('#shotBtn').onclick = () => {
  if (!source) return;
  const out = document.createElement('canvas'); out.width = canvas.width; out.height = canvas.height;
  const o = out.getContext('2d');
  if (state.mirror) { o.translate(out.width, 0); o.scale(-1, 1); }
  o.drawImage(canvas, 0, 0);
  if (hasGL) o.drawImage(glCanvas, 0, 0);
  const a = document.createElement('a'); a.download = `nose-tryon-${Date.now()}.png`; a.href = out.toDataURL('image/png'); a.click();
  const fl = $('#flash'); fl.classList.remove('go'); void fl.offsetWidth; fl.classList.add('go');
};
const file = $('#file');
file.onchange = () => { if (file.files[0]) usePhoto(file.files[0]); file.value = ''; };
$('#uploadBtn').onclick = () => file.click();
$('#uploadBtn2').onclick = () => file.click();
$('#startCam').onclick = startCamera;
$('#backCam').onclick = startCamera;

buildUI();
syncToggles();
window.__tryon = { state, render };
if (QS.has('test')) window.__usePhoto = usePhoto;
