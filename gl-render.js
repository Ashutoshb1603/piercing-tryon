// Real 3D jewelry on a WebGL overlay: each GLB is placed on the face with the same
// per-frame affine fit as the 2D layer, and the detected face mesh is rendered as a
// depth-only occluder so pieces tuck behind the nose where they should.
import * as THREE from './vendor/three.module.min.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { RoomEnvironment } from './vendor/RoomEnvironment.js';
import { CANON, OCC_TRIS } from './mesh-data.js';
import { add, mul, norm, cross } from './render.js';

let R = null;                 // { renderer, scene, cam, occPos, ready }
const cache = new Map();      // url -> Promise<THREE.Group>
const loader = new GLTFLoader();

export function initGL(canvas) {
  try {
    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, premultipliedAlpha: false });
    renderer.setClearColor(0x000000, 0);
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xfff4e8, 0x241c16, 1.25));
    const sun = new THREE.DirectionalLight(0xffffff, 1.8);
    sun.position.set(0.4, 1.2, 2.2);
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0xd8e4ff, 0.5);
    fill.position.set(-1.5, -0.5, 1.5);
    scene.add(fill);
    // image-based lighting so metals reflect a believable room instead of going black
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;
    const cam = new THREE.OrthographicCamera(0, 1, 0, 1, -8000, 8000);
    cam.position.z = 100;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(CANON.length * 3), 3));
    const idx = []; for (const [a, b, c] of OCC_TRIS) idx.push(a, b, c);
    geo.setIndex(idx);
    const occ = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide }));
    occ.renderOrder = -1;
    occ.frustumCulled = false;
    scene.add(occ);
    R = { renderer, scene, cam, occPos: geo.attributes.position };
    return true;
  } catch (e) { console.warn('WebGL unavailable:', e); return false; }
}

export const glReady = () => !!R;

// Load a GLB, normalized so `sizeAxis` spans `size` canonical cm and centred at the
// piercing point the caller anchors on.
export function loadGLB(prod) {
  if (!cache.has(prod.glb)) {
    cache.set(prod.glb, new Promise((res) => {
      loader.load(prod.glb, (g) => {
        const o = g.scene;
        const bb = new THREE.Box3().setFromObject(o);
        const s = bb.getSize(new THREE.Vector3());
        const axisLen = prod.sizeAxis === 0 ? s.x : prod.sizeAxis === 1 ? s.y : prod.sizeAxis === 2 ? s.z : Math.max(s.x, s.y, s.z);
        const k = prod.size / (axisLen || 1);
        o.scale.setScalar(k);
        const bb2 = new THREE.Box3().setFromObject(o);
        // anchor: fraction of the bbox where the piercing hole should sit
        const a = prod.anchorPt || [0.5, 0.5, 0.5];
        const off = new THREE.Vector3(-(bb2.min.x + (bb2.max.x - bb2.min.x) * a[0]), -(bb2.min.y + (bb2.max.y - bb2.min.y) * a[1]), -(bb2.min.z + (bb2.max.z - bb2.min.z) * a[2]));
        o.position.copy(off);
        const wrap = new THREE.Group();
        wrap.add(o);
        wrap.matrixAutoUpdate = false;
        o.traverse((n) => { if (n.isMesh) { n.frustumCulled = false; } });
        res(wrap);
      }, undefined, () => res(null));
    }));
  }
  return cache.get(prod.glb);
}

// Map a canonical-space basis to screen space: columns of the returned matrix are
// the screen vectors of the canonical x/y/z unit axes, origin = map(P, anc).
// Scene z = -mapz so larger map depth = farther from the camera.
const _m = new THREE.Matrix4();
function basisMatrix(F, P, anc, ax, ay, az) {
  const o = F.map(P, anc);
  const v = (u) => { const q = F.map(add(P, u), anc); return [q[0] - o[0], q[1] - o[1], o[2] - q[2]]; };
  const x = v(ax), y = v(ay), z = v(az);
  // Matrix4.set is row-major: each row is (axisX, axisY, axisZ, origin)
  _m.set(
    x[0], y[0], z[0], o[0],
    x[1], y[1], z[1], o[1],
    x[2], y[2], z[2], -o[2],
    0, 0, 0, 1,
  );
  return _m;
}

// Canonical orientation frames per piece kind.
// Model convention (as authored): ring/hoop plane = XY, hanging ends toward -Y, face +Z.
function frameFor(kind, G) {
  if (kind === 'pin') {
    // studs stick out along the skin normal; model +Z = out, +Y = up the ala
    return { P: G.P, ax: G.f, ay: mul(G.t, -1), az: G.n };
  }
  if (kind === 'ring') {
    // nostril hoop wraps the alar rim: its plane is roughly the face (coronal) plane —
    // lateral + up/down — circling the nostril edge with the ends through the hole.
    const lat = norm(cross(G.n, G.t));
    // ring hugging the ala: sink the hole slightly under the rim; +lat is toward
    // the midline, so pull the centre a little toward the nose
    return { P: add(add(G.P, mul(G.n, -0.12)), mul(lat, 0.35)), ax: lat, ay: mul(G.t, -1), az: G.n };
  }
  // septum: hanging ends (-Y) point down (G.d), lateral X; anchor the ring top at
  // the columella and pop forward just enough that the occluder doesn't swallow it
  const az = norm(cross(G.lat, mul(G.d, -1)));
  return { P: add(add(G.S, mul(G.d, -0.2)), mul(az, 0.15)), ax: G.lat, ay: mul(G.d, -1), az };
}

const worn = new Map();
if (typeof window !== 'undefined') window.__worn = worn; // key -> { obj, prod }
let order = 0;

export function glFrame(F, anchor) {
  if (!R) return;
  const { renderer, scene, cam, occPos } = R;
  // face occluder, depth-only — anchored like the jewelry so mask and pieces align
  for (let i = 0; i < CANON.length; i++) {
    const p = F.map(CANON[i], anchor);
    occPos.setXYZ(i, p[0], p[1], -p[2]);
  }
  occPos.needsUpdate = true;
  renderer.render(scene, cam);
}

export function glSize(W, H) {
  if (!R) return;
  R.renderer.setSize(W, H, false);
  R.cam.right = W; R.cam.bottom = H;
  R.cam.updateProjectionMatrix();
}

// Place a GLB product on the face for this frame.
// kind: 'pin' | 'ring' | 'septum'; G: nostrilGeom or septumGeom result; alpha: 0..1
export function glPlace(F, key, kind, G, prod, scale, alpha) {
  if (!R) return;
  const fr = frameFor(kind, G);
  loadGLB(prod).then((obj) => {
    if (!obj) return;
    let w = worn.get(key);
    if (w && w.prod !== prod) { R.scene.remove(w.obj); worn.delete(key); w = null; }
    if (!w) {
      w = { obj: obj.clone(true), prod };
      // clones share materials — give each worn piece its own so per-side alpha
      // fades don't leak into the other copy
      w.obj.traverse((n) => { if (n.material) n.material = n.material.clone(); });
      worn.set(key, w); R.scene.add(w.obj); w.obj.renderOrder = order++;
    }
    // orient model axes to the face basis; scale multiplier on top of the GLB's
    // own normalization (calibrated to canonical cm)
    const rot = prod.rot || [0, 0, 0];
    const cal = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(rot[0], rot[1], rot[2]));
    const m = basisMatrix(F, fr.P, G.anchor, fr.ax, fr.ay, fr.az).multiply(cal);
    m.multiply(new THREE.Matrix4().makeScale(scale, scale, scale));
    w.obj.matrix.copy(m);
    w.obj.visible = alpha > 0.02;
    w.obj.traverse((n) => { if (n.material) { n.material.transparent = alpha < 0.98; n.material.opacity = alpha; } });
  });
}

export function glDrop(key) {
  if (!R) return;
  const w = worn.get(key);
  if (w) { R.scene.remove(w.obj); worn.delete(key); }
}

// one-off thumbnail render of a product's GLB into a 2D canvas
let thumb = null;
export async function glThumb(canvas, prod, kind) {
  const obj = await loadGLB(prod);
  if (!obj) return false;
  if (!thumb) {
    const c = document.createElement('canvas');
    const renderer = new THREE.WebGLRenderer({ canvas: c, alpha: true, antialias: true });
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xfff4e8, 0x241c16, 1.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(0.5, 1.3, 2); scene.add(sun);
    const cam = new THREE.PerspectiveCamera(30, 1, 0.1, 100); cam.position.set(0, 0, 3.2);
    thumb = { c, renderer, scene, cam };
  }
  const { c, renderer, scene, cam } = thumb;
  c.width = c.height = 160;
  renderer.setSize(160, 160, false);
  const o = obj.clone(true);
  o.matrixAutoUpdate = true;
  o.matrix.identity();
  const bb = new THREE.Box3().setFromObject(o), s = bb.getSize(new THREE.Vector3());
  const k = 1.15 / Math.max(s.x, s.y, s.z);
  o.scale.setScalar(k);
  const cc = bb.getCenter(new THREE.Vector3()).multiplyScalar(k);
  o.position.set(-cc.x, -cc.y - 0.06, -cc.z);
  o.rotation.y = kind === 'pin' ? -0.5 : 0.55;
  scene.add(o);
  renderer.render(scene, cam);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(c, 0, 0, canvas.width, canvas.height);
  scene.remove(o);
  return true;
}
