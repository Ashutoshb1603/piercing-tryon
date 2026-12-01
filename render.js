// Nose jewelry geometry + rendering.
// Everything is modelled in MediaPipe canonical-face space (centimetres, y up, z toward camera)
// and mapped to the live image through a per-frame affine fit (see app.js).
import { CANON, TRIS } from './mesh-data.js';
import { glThumb } from './gl-render.js';

// ---------- vector helpers ----------
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = (a) => Math.hypot(a[0], a[1], a[2]);
export const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const ss = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
const TAU = Math.PI * 2;
let STAR_SCALE = 1;

// ---------- canonical mesh normals + left/right mirror map ----------
export const NORMALS = (() => {
  const N = CANON.map(() => [0, 0, 0]);
  for (const [a, b, c] of TRIS) {
    const n = cross(sub(CANON[b], CANON[a]), sub(CANON[c], CANON[a]));
    for (const i of [a, b, c]) { N[i][0] += n[0]; N[i][1] += n[1]; N[i][2] += n[2]; }
  }
  return N.map(norm);
})();

export const MIRROR = (() => CANON.map((v) => {
  let best = 0, bd = Infinity;
  for (let j = 0; j < CANON.length; j++) {
    const w = CANON[j], d = (w[0] + v[0]) ** 2 + (w[1] - v[1]) ** 2 + (w[2] - v[2]) ** 2;
    if (d < bd) { bd = d; best = j; }
  }
  return best;
}))();

// Base indices are on the subject's RIGHT side (canonical x < 0). 'L' mirrors them.
const sideIdx = (i, side) => (side === 'L' ? MIRROR[i] : i);

// ---------- light (canonical frame: from above / front) ----------
const LIGHT = norm([-0.25, 0.8, 0.55]);
const HALF = norm(add(LIGHT, [0, 0, 1]));

// ---------- palettes ----------
export const METALS = {
  gold:   { name: 'Yellow gold', dark: [92, 58, 12],  base: [204, 152, 46],  light: [255, 228, 142], spec: [255, 251, 232] },
  rose:   { name: 'Rose gold',   dark: [104, 54, 42], base: [206, 138, 110], light: [255, 208, 188], spec: [255, 242, 236] },
  silver: { name: 'Silver',      dark: [66, 72, 82],  base: [172, 180, 191], light: [240, 244, 249], spec: [255, 255, 255] },
  oxide:  { name: 'Oxidised silver', dark: [30, 30, 32], base: [98, 96, 94], light: [190, 186, 178], spec: [236, 232, 224] },
};

const lit = (F, c, s = 1) => {
  const k = F.light.k * s, t = F.light.tint;
  return [Math.min(255, c[0] * k * t[0]), Math.min(255, c[1] * k * t[1]), Math.min(255, c[2] * k * t[2])];
};
const rgba = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const palAt = (M, b) => (b < 0.5 ? mix(M.dark, M.base, b * 2) : mix(M.base, M.light, (b - 0.5) * 2));

// ---------- catalogue ----------
// Each product renders from a real asset: a GLB model (3D path, gl-render.js) or a
// transparent product image (sprite path). `size`/`r`/`d` are in canonical cm.
export const PRODUCTS = {
  pin: [
    { id: 'solitaire', name: 'Solitaire Diamond', note: 'Prong set · white gold', metal: 'silver', img: 'assets/jewelry/pin-solitaire.png', r: 0.21, lift: 0.35 },
    { id: 'spike', name: 'Spike Stud', note: 'Cone · steel', metal: 'silver', img: 'assets/jewelry/pin-spike.png', r: 0.27, lift: 0.35 },
    { id: 'jharokha', name: 'Jharokha Stud', note: 'Ornate gold · temple work', metal: 'gold', img: 'assets/jewelry/pin-jharokha.png', r: 0.45, lift: 0.2 },
    { id: 'laung', name: 'Kundan Laung', note: 'Flower · ruby centre', metal: 'gold', img: 'assets/jewelry/pin-laung.png', r: 0.34, lift: 0.25 },
    { id: 'pearl', name: 'Pearl Stud', note: 'Freshwater pearl', metal: 'gold', img: 'assets/jewelry/pin-pearl.png', r: 0.2, lift: 0.5 },
  ],
  ring: [
    { id: 'pointy', name: 'Pointy Nose Ring', note: 'Spiked ends · 3D', metal: 'silver', glb: 'assets/glb/pointy_nose_ring.glb', d: 1.0, size: 1.0, sizeAxis: 1, anchorPt: [0.5, 1.0, 0.5] },
    { id: 'hoop-gold', name: 'Classic Gold Hoop', note: '8 mm · 20G', metal: 'gold', img: 'assets/jewelry/ring-gold.png', d: 1.05, hollow: true },
    { id: 'hoop-bezel', name: 'Bezel Diamond Hoop', note: 'Single stone · 7 mm', metal: 'gold', img: 'assets/jewelry/ring-bezel.png', d: 0.95, hollow: true },
    { id: 'hoop-studded', name: 'Studded Hoop', note: 'Gem arc · 8 mm', metal: 'silver', img: 'assets/jewelry/ring-studded.png', d: 1.05, hollow: true },
    { id: 'nath', name: 'Bridal Nath', note: 'Ornate · beaded arc', metal: 'gold', img: 'assets/jewelry/ring-nath.png', d: 2.9, hollow: true },
  ],
  septum: [
    { id: 'butterfly', name: 'Butterfly Septum', note: 'Charm drop · 3D', metal: 'silver', glb: 'assets/glb/butterfly_septum_piercing.glb', d: 1.0, size: 1.15, sizeAxis: 1, anchorPt: [0.5, 0.95, 0.5] },
    { id: 'horseshoe', name: 'Ball Horseshoe', note: 'Circular barbell · 3D', metal: 'silver', glb: 'assets/glb/nose_piercing.glb', d: 1.0, size: 0.9, sizeAxis: 1, anchorPt: [0.5, 0.95, 0.5] },
    { id: 'clicker-gold', name: 'Gold Clicker', note: '10 mm · 16G', metal: 'gold', img: 'assets/jewelry/septum-clicker.png', d: 1.2, hollow: true },
    { id: 'clicker-gem', name: 'Crystal Clicker', note: 'Gem-set front', metal: 'gold', img: 'assets/jewelry/septum-gem.png', d: 1.2, hollow: true },
    { id: 'oxide-drops', name: 'Oxidised Drops', note: 'Tribal · swinging beads', metal: 'oxide', img: 'assets/jewelry/septum-oxide.png', d: 1.3, hollow: true },
  ],
};

// ---------- anatomy (canonical) ----------
// Nostril piercing site sits on the ala between landmarks 48 and 166 (right side).
export function nostrilGeom(side, upMm = 0, frontMm = 0, kind = 'pin') {
  // Nose-pin site: top-front of the alar bulge, just under the alar crease (calibrated on a
  // reference photo of a real nostril piercing). Defined on the subject's LEFT (440 / 344 / 363).
  const idsL = [440, 344, 363], w = [0.55, 0.25, 0.2];
  const ids = side === 'L' ? idsL : idsL.map((i) => MIRROR[i]);
  const i75 = sideIdx(75, side), i98 = sideIdx(98, side);
  let P0 = [0, 0, 0], nn = [0, 0, 0];
  ids.forEach((i, k) => { P0 = add(P0, mul(CANON[i], w[k])); nn = add(nn, mul(NORMALS[i], w[k])); });
  const n = norm(nn);
  const R = add(mul(CANON[i75], 0.8), mul(CANON[i98], 0.2));       // nostril rim below the site
  const RP = sub(R, P0);
  const t = norm(sub(RP, mul(n, dot(RP, n))));          // along the ala, down toward the rim
  let f = norm(cross(n, t)); if (f[2] < 0) f = mul(f, -1); // forward, toward the nose tip
  let rim = dot(RP, t);
  // Real nostril jewelry sits right on the alar edge: studs most of the way down toward
  // the rim, hoops lower still so they wrap the edge snugly (see reference photos).
  const drop = Math.max(0, rim * (kind === 'ring' ? 0.8 : 0.72));
  // Lower the hole along the skin between P0 and the rim point, not along the tangent —
  // the nose curves away from a tangent drop and the jewelry would float off the skin.
  const frac = Math.min(0.9, Math.max(0, drop / (rim || 1)));
  const up = upMm / 10, fr = frontMm / 10;
  const P = add(add(mix(P0, R, frac), mul(t, -up)), mul(f, fr));
  rim = Math.max(0.15, rim - drop + up);
  return {
    side, P, n, t, f, rim,
    anchor: { idx: ids, w, c: P0 },
    ear: sideIdx(127, side), cheekN: NORMALS[sideIdx(234, side)],
  };
}

// Septum "sweet spot": just inside the columella, between landmarks 94 / 19 / 2.
export function septumGeom(upMm = 0) {
  const up = upMm / 10;
  const c = add(add(mul(CANON[94], 0.6), mul(CANON[19], 0.2)), mul(CANON[2], 0.2));
  return {
    S: [0, -1.4 + up, 6.36], lat: [1, 0, 0], d: norm([0, -1, 0.12]),
    U0: [0, -1.74 + up * 0.3, 6.5], nU: norm([0, 1, -0.08]),
    anchor: { idx: [94, 19, 2], w: [0.6, 0.2, 0.2], c },
  };
}

// ---------- primitive drawing ----------
function line(ctx, a, b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }

// Disc-frame drawing: local units are cm, +x = u, +y = v on the skin plane.
function withDisc(ctx, F, anc, origin, u, v, fn) {
  const o = F.map(origin, anc), a = sub(F.map(add(origin, u), anc), o), b = sub(F.map(add(origin, v), anc), o);
  ctx.save(); ctx.setTransform(a[0], a[1], b[0], b[1], o[0], o[1]);
  fn(); ctx.restore();
}

function contactShadow(ctx, F, G, r, strength = 0.38) {
  withDisc(ctx, F, G.anchor, G.P, G.f, mul(G.t, -1), () => {
    const g = ctx.createRadialGradient(0.02 * r, -0.18 * r, 0, 0, -0.12 * r, r * 1.55);
    g.addColorStop(0, `rgba(30,14,4,${strength})`); g.addColorStop(1, 'rgba(30,14,4,0)');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0, -0.12 * r, r * 1.55, 0, TAU); ctx.fill();
  });
}

// ---------- product-image sprites ----------
// Product photos arrive on a white background; the white is flood-keyed out from the
// borders (a global luminance key would erase white pearls and crystals).
const spriteCache = new Map(); // url -> canvas | 'loading' | null
export function spriteOf(prod) {
  let s = spriteCache.get(prod.img);
  if (s === undefined) {
    spriteCache.set(prod.img, 'loading');
    const im = new Image();
    im.onload = () => spriteCache.set(prod.img, cutout(im, prod.hollow));
    im.onerror = () => spriteCache.set(prod.img, null);
    im.src = prod.img;
    return null;
  }
  return s === 'loading' ? null : s;
}

function cutout(im, hollow) {
  const w = im.naturalWidth, h = im.naturalHeight;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const x = c.getContext('2d'); x.drawImage(im, 0, 0);
  const d = x.getImageData(0, 0, w, h), px = d.data;
  const bg = [px[0], px[1], px[2]];
  const isBg = (p) => {
    const i = p * 4;
    return Math.hypot(px[i] - bg[0], px[i + 1] - bg[1], px[i + 2] - bg[2]) < 42;
  };
  const seen = new Uint8Array(w * h), st = [];
  for (let i = 0; i < w; i++) { st.push(i, i + (h - 1) * w); }
  for (let j = 0; j < h; j++) { st.push(j * w, j * w + w - 1); }
  while (st.length) {
    const p = st.pop();
    if (seen[p] || !isBg(p)) continue;
    seen[p] = 1;
    const X = p % w, Y = (p / w) | 0;
    if (X > 0) st.push(p - 1); if (X < w - 1) st.push(p + 1);
    if (Y > 0) st.push(p - w); if (Y < h - 1) st.push(p + w);
  }
  // hoops: the white enclosed by the ring is background too — flood fill can't
  // reach it, so for hollow pieces key out matching pixels anywhere on the sheet
  if (hollow) for (let p = 0; p < w * h; p++) if (!seen[p] && isBg(p)) seen[p] = 1;
  // soften the keyed edge by one pixel so it doesn't halo
  for (let p = 0; p < w * h; p++) {
    if (seen[p]) { px[p * 4 + 3] = 0; continue; }
    const X = p % w, Y = (p / w) | 0;
    let edge = false;
    for (const q of [p - 1, p + 1, p - w, p + w]) if (q >= 0 && q < w * h && seen[q]) { edge = true; break; }
    void X; void Y;
    if (edge) px[p * 4 + 3] = Math.min(px[p * 4 + 3], 160);
  }
  x.putImageData(d, 0, 0);
  // trim to the content bounding box
  let x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (let p = 0; p < w * h; p++) {
    if (px[p * 4 + 3] > 8) { const X = p % w, Y = (p / w) | 0; if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y; }
  }
  if (x1 <= x0 || y1 <= y0) return c;
  const t = document.createElement('canvas'); t.width = x1 - x0 + 1; t.height = y1 - y0 + 1;
  t.getContext('2d').drawImage(c, -x0, -y0);
  return t;
}

// Draw a sprite in the skin-tangent frame at the hole.
// u/v: canonical axes the image's +x/+y align with. anch: [x, y] fraction of the image
// that sits at the piercing hole. wcm/hcm: image extent in canonical cm.
function spriteAt(ctx, F, G, prod, origin, u, v, wcm, anch, vis) {
  const img = spriteOf(prod);
  if (!img || vis < 0.02) return;
  const asp = img.height / img.width, hcm = wcm * asp;
  ctx.save(); ctx.globalAlpha = vis;
  withDisc(ctx, F, G.anchor, origin, u, v, () => {
    ctx.drawImage(img, -anch[0] * wcm, -anch[1] * hcm, wcm, hcm);
  });
  ctx.restore();
}

// ---------- studs ----------
export function drawPin(ctx, F, G, prod, scale) {
  const r = prod.r * scale;
  const center = add(G.P, mul(G.n, r * (prod.lift ?? 0.35)));
  const vis = F.occ(F.map(center, G.anchor), 0.12) * ss(-0.02, 0.22, F.facing(G.n));
  if (vis < 0.02) return;
  if (!F.thumb) contactShadow(ctx, F, G, r, 0.34);
  // image +x -> f (toward tip), +y -> t (down toward the rim); hole at image centre
  spriteAt(ctx, F, G, prod, center, G.f, G.t, r * 2, [0.5, 0.5], vis);
}

// ---------- nostril rings (sprite fallback; GLB rings go through gl-render) ----------
export function drawRing(ctx, F, G, prod, scale) {
  if (prod.glb) return; // rendered on the WebGL overlay
  const r = (prod.d / 2) * scale;
  const fade = ss(-0.6, -0.15, F.facing(G.n));
  const hole = F.map(G.P, G.anchor);
  const vis = fade * F.occ(hole, 0.1);
  if (vis < 0.02) return;
  if (!F.thumb) {
    ctx.save(); ctx.globalAlpha = vis * 0.5;
    const sg = ctx.createRadialGradient(hole[0], hole[1], 0, hole[0], hole[1], Math.max(1.5, r * 0.25 * F.ppc));
    sg.addColorStop(0, 'rgba(25,10,4,0.6)'); sg.addColorStop(1, 'rgba(25,10,4,0)');
    ctx.fillStyle = sg; ctx.beginPath(); ctx.arc(hole[0], hole[1], Math.max(1.5, r * 0.25 * F.ppc), 0, TAU); ctx.fill();
    ctx.restore();
  }
  // frontal hoop photo laid on the nostril: hole at the circle's top edge
  const anchor = prod.id === 'nath' ? [0.5, 0.1] : [0.5, 0.18];
  spriteAt(ctx, F, G, prod, G.P, G.f, G.t, r * 2, anchor, vis);
}

// ---------- septum (sprite fallback; GLB pieces go through gl-render) ----------
export function drawSeptum(ctx, F, G, prod, scale) {
  if (prod.glb) return;
  const r = (prod.d / 2) * scale;
  const c = F.map(G.S, G.anchor);
  // S sits inside the nose volume (behind the columella surface) so a depth test
  // there always reads occluded — test coverage at the anchor landmark instead,
  // which still catches a hand covering the septum area.
  const vis = F.occ(F.map(G.anchor.c, G.anchor), 0.08) * ss(-0.5, -0.1, F.facing([0, 0, 1]));
  if (vis < 0.02) return;
  spriteAt(ctx, F, G, prod, G.S, G.lat, G.d, r * 2, [0.5, 0.08], vis);
}


export function renderThumb(canvas, cat, prod) {
  const ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const bg = ctx.createRadialGradient(W * 0.45, H * 0.4, 0, W / 2, H / 2, W * 0.75);
  bg.addColorStop(0, '#f3e3d3'); bg.addColorStop(1, '#d9bba0');
  ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
  if (prod.glb) { glThumb(canvas, prod, cat); return; }
  const img = spriteOf(prod);
  if (!img) { setTimeout(() => renderThumb(canvas, cat, prod), 400); return; }
  const asp = img.height / img.width, w = W * 0.62;
  ctx.drawImage(img, (W - w) / 2, (H - w * asp) / 2, w, w * asp);
}
