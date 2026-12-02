// Prayer Wheel web AR.
// Default (world mode): 8th Wall engine world tracking. The shrine stands on the floor and stays
//   fixed in the room while you walk around it. Tap "Move shrine", then tap the floor to move it.
// ?mode=image : MindAR image tracking, shrine stands on a printed image lying flat.
// ?demo=1     : no camera, for testing the shrine and spin physics on a computer.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { WheelPhysics } from './physics.js';

// ---- tunables -------------------------------------------------------------------------
const MODEL_URL = 'assets/prayer_wheel_shrine.glb';
const MARKER_URL = 'assets/marker.mind';
const XR_ENGINE_URL = 'https://cdn.jsdelivr.net/npm/@8thwall/engine-binary@1.0.0/dist/xr.js';
// World mode: shrine size (1 = model size, 56 cm tall; 2.8 = about 155 cm / 5 ft 1 in), camera height
// and first placement distance (m, far enough to see the whole shrine).
const SHRINE_SCALE = 2.8;
const CAMERA_HEIGHT = 1.35;
const FIRST_PLACE_DISTANCE = 2.6;
// Image mode: shrine height measured in marker widths (1 = as tall as the printed image is wide).
const SHRINE_HEIGHT_IN_MARKER_WIDTHS = 1.2;
const HAND_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const HAND_WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const HAND_LIB_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

const params = new URLSearchParams(location.search);
const MODE = params.has('demo') ? 'demo' : ('world');
const $ = (id) => document.getElementById(id);
const stage = $('stage');
const statusEl = $('status');
const spinEl = $('spin');

let renderer, scene, camera, shrine, wheel, physics;
let handTracker = null;
let frameSource = null;          // () => ImageData | HTMLVideoElement, for hand tracking

// ---- model ----------------------------------------------------------------------------
async function loadShrine() {
  const gltf = await new GLTFLoader().loadAsync(MODEL_URL);
  const root = gltf.scene;
  const w = root.getObjectByName('PrayerWheel');
  if (!w) throw new Error('Model is missing the PrayerWheel drum');
  const box = new THREE.Box3().setFromObject(root);
  return { root, wheel: w, height: box.max.y - box.min.y };
}

function addLights(target) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  target.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(0.5, 1, 0.8);
  target.add(sun, new THREE.HemisphereLight(0xfff4e6, 0x3a2a1e, 0.5));
}

function prepRenderer(r) {
  r.outputEncoding = THREE.sRGBEncoding;
  r.toneMapping = THREE.ACESFilmicToneMapping;
}

// A soft round shadow so the shrine reads as standing on the floor.
function contactShadow(radius) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), grd = g.createRadialGradient(64, 64, 8, 64, 64, 64);
  grd.addColorStop(0, 'rgba(0,0,0,0.45)'); grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(radius * 2, radius * 2),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  m.rotation.x = -Math.PI / 2; m.position.y = 0.002;
  return m;
}

// ---- input: finger swipes and taps ----------------------------------------------------
function screenPoint(evt) {
  const r = stage.getBoundingClientRect();
  return { x: (evt.clientX - r.left) / r.width, y: (evt.clientY - r.top) / r.height };
}
function wirePointer(onTap) {
  const contact = physics.contact('finger');
  let down = null;
  stage.addEventListener('pointerdown', (e) => {
    const p = screenPoint(e);
    down = { p, t: performance.now() };
    contact.set(p);
    stage.setPointerCapture?.(e.pointerId);
  });
  stage.addEventListener('pointermove', (e) => { if (e.buttons || e.pointerType === 'touch') contact.set(screenPoint(e)); });
  const end = (e) => {
    contact.clear();
    if (down && onTap && e.type === 'pointerup') {
      const p = screenPoint(e);
      if (Math.hypot(p.x - down.p.x, p.y - down.p.y) < 0.03 && performance.now() - down.t < 400) onTap(p);
    }
    down = null;
  };
  stage.addEventListener('pointerup', end);
  stage.addEventListener('pointercancel', end);
}

// ---- input: hand in the camera (MediaPipe Hand Landmarker, on by default) -------------------
// frameSource() returns { image, width, height, flipKnown } or null:
//   image  : ImageData or a <video>; width/height: its pixel size.
//   The image shows the same view as the screen, possibly wider or taller (cropped to fill it).
//   flipKnown: false when the row order is unknown (raw camera pixels); then both orientations
//   are tried until a hand is found, and the one that works is kept.
const HAND_RATE_MS = 50;                       // at most ~20 detections per second
const PALM = [0, 4, 8, 12, 16, 20];            // wrist and fingertips: palm centre drives the speed

function flipRows(img) {
  const { width: w, height: h, data } = img, out = new Uint8ClampedArray(data.length), row = w * 4;
  for (let y = 0; y < h; y++) out.set(data.subarray(y * row, (y + 1) * row), (h - 1 - y) * row);
  return new ImageData(out, w, h);
}

// Image-normalized point -> stage-normalized point, for an image scaled to cover the stage.
function coverMap(iw, ih) {
  const r = stage.getBoundingClientRect(), s = Math.max(r.width / iw, r.height / ih);
  const ox = (iw * s - r.width) / 2, oy = (ih * s - r.height) / 2;
  return (x, y) => ({ x: (x * iw * s - ox) / r.width, y: (y * ih * s - oy) / r.height });
}

let handLoading = null;
async function startHand(btn) {
  if (handTracker || handLoading) return;
  btn.disabled = true; btn.textContent = 'Loading hand tracking…';
  handLoading = (async () => {
    const { FilesetResolver, HandLandmarker } = await import(HAND_LIB_URL);
    const fileset = await FilesetResolver.forVisionTasks(HAND_WASM_URL);
    const landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO', numHands: 1,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    const contact = physics.contact('hand');
    let running = true, last = 0, flip = null, tryFlip = false, misses = 0;
    const loop = () => {
      if (!running) return;
      requestAnimationFrame(loop);
      const now = performance.now();
      if (now - last < HAND_RATE_MS) return;
      const src = frameSource && frameSource();
      if (!src) return;
      last = now;
      const useFlip = src.flipKnown ? false : (flip ?? tryFlip);
      const img = useFlip ? flipRows(src.image) : src.image;
      const res = landmarker.detectForVideo(img, now);
      const lm = res.landmarks && res.landmarks[0];
      if (!lm) {
        if (!src.flipKnown && flip === null) tryFlip = !tryFlip;   // still learning the orientation
        if (++misses > 2) contact.clear();                        // brief dropouts don't end a swipe
        return;
      }
      misses = 0;
      if (!src.flipKnown && flip === null) flip = useFlip;        // orientation learned
      const map = coverMap(src.width, src.height);
      const pts = lm.map((p) => map(p.x, p.y));
      const cx = PALM.reduce((s, i) => s + pts[i].x, 0) / PALM.length;
      const cy = PALM.reduce((s, i) => s + pts[i].y, 0) / PALM.length;
      const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
      contact.set({ x: cx, y: cy }, { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) });
      window.__handSeen = (window.__handSeen || 0) + 1;            // for testing
    };
    loop();
    handTracker = { stop: () => { running = false; contact.clear(); landmarker.close(); } };
  })();
  try {
    await handLoading;
    btn.setAttribute('aria-pressed', 'true'); btn.textContent = 'Hand: on';
  } catch (e) {
    console.error(e);
    btn.setAttribute('aria-pressed', 'false'); btn.textContent = 'Hand tracking unavailable';
  } finally {
    handLoading = null; btn.disabled = false;
  }
}

function stopHand(btn) {
  if (handTracker) { handTracker.stop(); handTracker = null; }
  btn.setAttribute('aria-pressed', 'false'); btn.textContent = 'Hand: off';
}

function showSpin() {
  const tps = Math.abs(physics.omega) / (2 * Math.PI);
  spinEl.textContent = tps > 0.02 ? `${physics.omega < 0 ? '↻' : '↺'} ${tps.toFixed(2)} turns/s` : '';
}

// Hand tracking starts by itself; the button turns it off and on.
function showHandButton() {
  const btn = $('handBtn');
  btn.hidden = false;
  btn.addEventListener('click', () => (handTracker ? stopHand(btn) : startHand(btn)));
  startHand(btn);
}

// ---- world mode: 8th Wall engine, shrine on the floor ------------------------------------
function loadXrEngine() {
  if (window.XR8) return Promise.resolve(window.XR8);
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = XR_ENGINE_URL; s.async = true; s.crossOrigin = 'anonymous';
    s.dataset.preloadChunks = 'slam';
    s.onerror = () => reject(new Error('Could not load the AR engine'));
    window.addEventListener('xrloaded', () => resolve(window.XR8), { once: true });
    document.head.appendChild(s);
  });
}

async function requestMotionPermission() {
  // iPhone: world tracking needs motion sensors; this must be asked from the button tap.
  for (const E of [window.DeviceMotionEvent, window.DeviceOrientationEvent]) {
    if (E && typeof E.requestPermission === 'function') {
      const r = await E.requestPermission();
      if (r !== 'granted') throw new Error('Motion & orientation access is needed for the shrine to stay on the floor.');
    }
  }
}

async function startWorld() {
  await requestMotionPermission();
  window.THREE = THREE;                                 // the engine's three.js module uses the global
  const [XR8, s] = await Promise.all([loadXrEngine(), loadShrine()]);

  const canvas = document.createElement('canvas');
  canvas.id = 'camerafeed';
  stage.appendChild(canvas);
  const fit = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(stage.clientWidth * dpr);
    canvas.height = Math.round(stage.clientHeight * dpr);
  };
  fit(); window.addEventListener('resize', fit);

  const holder = new THREE.Group();                     // world-fixed spot on the floor
  holder.visible = false;
  holder.scale.setScalar(SHRINE_SCALE);
  shrine = s.root; wheel = s.wheel;
  holder.add(shrine, contactShadow(0.32));
  const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);  // floor is y = 0
  const ray = new THREE.Raycaster();
  let moving = false;

  const placeAt = (pt) => {
    holder.position.set(pt.x, 0, pt.z);
    const cam = camera.position;
    holder.rotation.set(0, Math.atan2(cam.x - pt.x, cam.z - pt.z), 0);   // face the viewer
    holder.visible = true;
  };
  const floorPointUnder = (p) => {
    ray.setFromCamera(new THREE.Vector2(p.x * 2 - 1, 1 - p.y * 2), camera);
    const hit = new THREE.Vector3();
    return ray.ray.intersectPlane(ground, hit) ? hit : null;
  };

  const sceneModule = {
    name: 'prayerwheel',
    onStart: () => {
      ({ scene, camera, renderer } = XR8.Threejs.xrScene());
      prepRenderer(renderer);
      addLights(scene);
      scene.add(holder);
      camera.position.set(0, CAMERA_HEIGHT, 0);
      XR8.XrController.updateCameraProjectionMatrix({ origin: camera.position, facing: camera.quaternion });
      physics = new WheelPhysics(wheel, camera, () => stage.getBoundingClientRect());
      wirePointer((p) => {
        if (!moving) return;
        const pt = floorPointUnder(p);
        if (pt) { placeAt(pt); moving = false; moveBtn.textContent = 'Move shrine'; moveBtn.setAttribute('aria-pressed', 'false'); statusEl.textContent = 'Swipe across the drum to spin it'; }
      });
      clock.start();
    },
    onUpdate: () => {
      if (!physics) return;
      if (!holder.visible) {                                    // first placement: on the floor ahead of you
        camera.updateMatrixWorld();
        const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
        fwd.y = 0;
        if (fwd.lengthSq() > 1e-6) {
          fwd.normalize();
          placeAt(camera.position.clone().addScaledVector(fwd, FIRST_PLACE_DISTANCE));
          statusEl.textContent = 'Swipe across the drum to spin it';
        }
      }
      physics.step(Math.min(clock.getDelta(), 0.05), holder.visible);
      showSpin();
    },
    // Camera pixels for optional hand tracking (enabled with the hand button).
    onProcessCpu: ({ processGpuResult }) => {
      const px = processGpuResult && processGpuResult.camerapixelarray;
      if (px && px.pixels) latestPixels = px;             // copied only when hand tracking reads it
    },
  };
  const clock = new THREE.Clock(false);
  let latestPixels = null;
  frameSource = () => {
    const px = latestPixels; latestPixels = null;
    if (!px) return null;
    const w = px.cols, h = px.rows, rowBytes = px.rowBytes || w * 4;
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) data.set(px.pixels.subarray(y * rowBytes, y * rowBytes + w * 4), y * w * 4);
    // Row order of the engine's camera pixels isn't documented, so let hand tracking learn it.
    return { image: new ImageData(data, w, h), width: w, height: h, flipKnown: false };
  };

  XR8.XrController.configure({ scale: 'responsive', disableWorldTracking: false });
  XR8.addCameraPipelineModules([
    XR8.GlTextureRenderer.pipelineModule(),
    XR8.Threejs.pipelineModule(),
    XR8.XrController.pipelineModule(),
    XR8.CameraPixelArray.pipelineModule({ luminance: false, maxDimension: 320 }),
    sceneModule,
  ]);
  XR8.addCameraPipelineModule({
    name: 'prayerwheel-errors',
    onCameraStatusChange: ({ status }) => {
      if (status === 'failed') statusEl.textContent = 'Camera access failed. Allow the camera and reload.';
    },
  });
  XR8.run({ canvas, allowedDevices: XR8.XrConfig.device().MOBILE_AND_HEADSETS });

  statusEl.textContent = 'Move your phone slowly to scan the floor…';
  const moveBtn = $('moveBtn');
  moveBtn.hidden = false;
  moveBtn.addEventListener('click', () => {
    moving = !moving;
    moveBtn.setAttribute('aria-pressed', String(moving));
    moveBtn.textContent = moving ? 'Tap the floor to place it' : 'Move shrine';
    statusEl.textContent = moving ? 'Tap a spot on the floor' : 'Swipe across the drum to spin it';
  });
  $('credit').hidden = false;
  showHandButton();
}

// ---- image mode: MindAR, shrine on a printed image lying flat ----------------------------
async function startImage() {
  const { MindARThree } = await import('mindar-image-three');
  const mindar = new MindARThree({
    container: stage, imageTargetSrc: MARKER_URL,
    uiLoading: 'no', uiScanning: 'no', uiError: 'no',
    filterMinCF: 0.0005, filterBeta: 0.001,
  });
  ({ renderer, scene, camera } = mindar);
  prepRenderer(renderer);
  addLights(scene);
  const s = await loadShrine();
  shrine = s.root; wheel = s.wheel;
  // Marker space: image in the XY plane, 1 unit = marker width, +Z out of the print.
  const holder = new THREE.Group();
  holder.rotation.x = Math.PI / 2;
  holder.scale.setScalar(SHRINE_HEIGHT_IN_MARKER_WIDTHS / s.height);
  holder.add(shrine);
  const anchor = mindar.addAnchor(0);
  anchor.group.add(holder);
  anchor.onTargetFound = () => { statusEl.textContent = 'Swipe across the drum to spin it'; };
  anchor.onTargetLost = () => { statusEl.textContent = 'Looking for the printed image…'; };
  statusEl.textContent = 'Looking for the printed image…';
  physics = new WheelPhysics(wheel, camera, () => stage.getBoundingClientRect());
  wirePointer();
  await mindar.start();
  const video = mindar.video;
  frameSource = () => (video.readyState < 2 ? null
    : { image: video, width: video.videoWidth, height: video.videoHeight, flipKnown: true });
  showHandButton();
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    physics.step(Math.min(clock.getDelta(), 0.05), anchor.visible);
    showSpin();
    renderer.render(scene, camera);
  });
}

// ---- demo mode (no camera) -----------------------------------------------------------------
async function startDemo() {
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  prepRenderer(renderer);
  stage.appendChild(renderer.domElement);
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1e1610);
  camera = new THREE.PerspectiveCamera(40, 1, 0.01, 50);
  addLights(scene);
  const s = await loadShrine();
  shrine = s.root; wheel = s.wheel;
  scene.add(shrine, contactShadow(0.32));
  const floor = new THREE.Mesh(new THREE.CircleGeometry(0.6, 48), new THREE.MeshStandardMaterial({ color: 0x2a1f17, roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);
  let orbit = 0;
  const aim = new THREE.Vector3(0, s.height * 0.45, 0);
  const resize = () => {
    const r = stage.getBoundingClientRect();
    renderer.setSize(r.width, r.height);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  };
  window.addEventListener('resize', resize); resize();
  physics = new WheelPhysics(wheel, camera, () => stage.getBoundingClientRect());
  wirePointer();
  statusEl.textContent = 'Demo: swipe across the drum to spin it';
  window.__wheel = physics;                              // for automated testing
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = Math.min(clock.getDelta(), 0.05);
    orbit += dt * 0.12;
    const dist = s.height * 2.1;
    camera.position.set(Math.sin(orbit) * dist * 0.35, s.height * 0.75, Math.cos(orbit * 0.35) * dist);
    camera.lookAt(aim);
    physics.step(dt, true);
    showSpin();
    renderer.render(scene, camera);
  });
}

// ---- local test only: a hand photo sliding across the screen feeds hand tracking --------------
// ?demo=1&handtest=1 (or handtest=flipped to feed upside-down rows, like raw camera pixels can be).
// window.__handSweep(fromX, toX, seconds) moves the hand; tools/test/hand.jpg is not published.
async function startHandTest(mode) {
  const photo = new Image(); photo.src = 'tools/test/hand.jpg'; await photo.decode();
  const r = stage.getBoundingClientRect();
  const W = 360, H = Math.round(360 * r.height / r.width);
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  Object.assign(cv.style, { position: 'absolute', right: '8px', bottom: '8px', width: '120px', border: '1px solid #c8902e', zIndex: 5 });
  document.body.appendChild(cv);
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  let x = -1, sweep = null;                                  // hand centre in screen widths
  window.__handSweep = (a, b, s) => new Promise((done) => { sweep = { a, b, s, t0: performance.now(), done }; });
  const crop = { sx: 330, sy: 370, sw: 380, sh: 560 }, hh = H * 0.42, hw = hh * crop.sw / crop.sh;
  frameSource = () => {
    if (sweep) {
      const k = Math.min(1, (performance.now() - sweep.t0) / (sweep.s * 1000));
      x = sweep.a + (sweep.b - sweep.a) * k;
      if (k >= 1) { sweep.done(); sweep = null; }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#9aa0a8'; ctx.fillRect(0, 0, W, H);
    if (mode === 'flipped') ctx.setTransform(1, 0, 0, -1, 0, H);
    ctx.drawImage(photo, crop.sx, crop.sy, crop.sw, crop.sh, x * W - hw / 2, H * 0.52 - hh / 2, hw, hh);
    return { image: ctx.getImageData(0, 0, W, H), width: W, height: H, flipKnown: false };
  };
  showHandButton();
}

// ---- boot ----------------------------------------------------------------------------------
function begin(fn) {
  $('intro').hidden = true;
  $('hud').hidden = false;
  fn().catch((e) => {
    console.error(e);
    $('intro').hidden = false;
    $('hud').hidden = true;
    const err = $('introError');
    err.hidden = false;
    err.textContent = /Permission|NotAllowed/i.test(String(e))
      ? 'Camera or motion permission was blocked. Allow it for this page and try again.'
      : `Could not start: ${e.message || e}`;
  });
}
if (MODE === 'demo') {
  $('demoLink').hidden = true;
  begin(startDemo);
} else {
  if (MODE === 'image') $('introText').textContent = 'Point your camera at the printed prayer wheel image lying flat on a table. The shrine stands on it.';
  $('start').addEventListener('click', () => begin(MODE === 'image' ? startImage : startWorld));
}
