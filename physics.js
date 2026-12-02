// Prayer wheel spin physics, ported from the Lens Studio script PrayerWheelSpin.ts.
//   drum inertia        I = ½·m·r²
//   contact force       F = c · (swipe surface speed − drum surface speed)   (sliding friction)
//   bearing friction    τ = τ_coulomb·sign(ω) + b·ω
//   α = (F·r − τ) / I,  ω += α·dt,  θ += ω·dt
// Swipes are measured in screen space (0..1, y down), so fingers and tracked hands work the same way.
import * as THREE from 'three';

export const DEFAULTS = {
  // Sized for the 5 ft shrine: the drum is about 44 cm across and 75 cm tall.
  drumRadius: 0.22,        // m, real drum radius (for inertia)
  drumMass: 10,            // kg
  handFriction: 45,        // N·s/m, how firmly a swipe grips the drum surface
  bearingTorque: 0.08,     // N·m, constant bearing friction
  bearingDrag: 0.04,       // N·m·s, speed-dependent bearing drag
  maxTurnsPerSecond: 1.2,
  deadZone: 0.08,          // screen widths per second; slower movement counts as resting
};

// One finger or hand. Each set() is a timestamped sample; hand detections arrive slower than
// frames (about 15–20 per second), so physics uses each sample's own time step.
class Contact {
  constructor(label) { this.label = label; this.clear(); this.touching = false; }
  set(p, reach = null) { this.pos = p; this.reach = reach; this.t = performance.now(); }
  clear() { this.pos = null; this.prev = null; this.vx = 0; this.reach = null; this.t = 0; this.prevT = 0; this.usedT = -1; this.lastTorque = 0; }
}

export class WheelPhysics {
  constructor(wheel, camera, stageRect, opts = {}) {
    this.wheel = wheel;
    this.camera = camera;
    this.stageRect = stageRect;
    this.p = { ...DEFAULTS, ...opts };
    this.omega = 0;
    this.angle = 0;
    this.baseQuat = wheel.quaternion.clone();
    this.contacts = [];
    this.onSwipe = null;
    this.onRelease = null;
    wheel.geometry ? wheel.geometry.computeBoundingBox() : null;
    this.localBox = new THREE.Box3();
    wheel.traverse((o) => { if (o.geometry) { o.geometry.computeBoundingBox(); this.localBox.union(o.geometry.boundingBox); } });
    this._v = new THREE.Vector3();
  }

  contact(label) { const c = new Contact(label); this.contacts.push(c); return c; }

  get inertia() { const r = this.p.drumRadius; return 0.5 * this.p.drumMass * r * r; }

  // Screen footprint of the drum, from its mesh bounds (works at any scale).
  drumOnScreen() {
    const lo = this.localBox.min, hi = this.localBox.max;
    const m = this.wheel.matrixWorld;
    const cx = (lo.x + hi.x) / 2, cz = (lo.z + hi.z) / 2;
    const bottom = new THREE.Vector3(cx, lo.y, cz).applyMatrix4(m);
    const top = new THREE.Vector3(cx, hi.y, cz).applyMatrix4(m);
    const mid = bottom.clone().add(top).multiplyScalar(0.5);
    const radius = new THREE.Vector3(hi.x, (lo.y + hi.y) / 2, cz).applyMatrix4(m).distanceTo(mid);
    const up = top.clone().sub(bottom).normalize();
    const camPos = new THREE.Vector3().setFromMatrixPosition(this.camera.matrixWorld);
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).normalize();
    const toScreen = (v) => { const p = v.clone().project(this.camera); return { x: (p.x + 1) / 2, y: (1 - p.y) / 2 }; };
    const c = toScreen(mid), r = toScreen(mid.clone().addScaledVector(right, radius));
    const t = toScreen(top), b = toScreen(bottom);
    return { cx: c.x, half: Math.max(Math.abs(r.x - c.x), 1e-4), top: Math.min(t.y, b.y), bottom: Math.max(t.y, b.y), axis: mid, up, right, radius, camPos };
  }

  // Angular speed at which the drum's front surface would move exactly with the swipe.
  // (r × v)·up gives the sign, so the front of the drum always follows the hand.
  matchingOmega(vx, d) {
    const surfaceSpeed = vx * (d.radius / d.half);
    const toCam = d.camPos.clone().sub(d.axis);
    toCam.addScaledVector(d.up, -toCam.dot(d.up));
    if (toCam.length() < 1e-6) return 0;
    const r = toCam.normalize().multiplyScalar(d.radius);
    const v = d.right.clone().multiplyScalar(surfaceSpeed);
    return r.cross(v).dot(d.up) / (d.radius * d.radius);
  }

  // Torque (N·m) for this frame. Called every frame; does work only when a new sample arrived,
  // then applies the impulse that sample's interval deserves (τ · Δt_sample spread over this frame).
  contactTorque(c, dt, d) {
    if (!c.pos) { this.release(c); return 0; }
    if (c.t === c.usedT) return 0;                         // no new sample since last frame
    c.usedT = c.t;
    if (!c.prev) { c.prev = c.pos; c.prevT = c.t; c.vx = 0; return 0; }
    const dtS = Math.min(Math.max((c.t - c.prevT) / 1000, 0.004), 0.15);
    const raw = (c.pos.x - c.prev.x) / dtS;
    c.vx += (raw - c.vx) * (1 - Math.exp(-dtS / 0.04));    // light smoothing of tracking jitter
    // Swept test: share of the path since the last sample that lies over the drum, so fast swipes
    // can't skip it. The hand's outline (fingers to wrist) widens the zone; any part of it can push.
    const lo = Math.min(c.prev.x, c.pos.x), hi = Math.max(c.prev.x, c.pos.x);
    const halfHand = c.reach ? (c.reach.x1 - c.reach.x0) / 2 : 0;
    const yLo = c.reach ? c.reach.y0 : (c.prev.y + c.pos.y) / 2;
    const yHi = c.reach ? c.reach.y1 : yLo;
    c.prev = c.pos; c.prevT = c.t;
    const zl = d.cx - d.half * 1.3 - halfHand, zr = d.cx + d.half * 1.3 + halfHand;
    let share = hi - lo < 1e-6 ? (lo >= zl && lo <= zr ? 1 : 0) : Math.max(0, Math.min(hi, zr) - Math.max(lo, zl)) / (hi - lo);
    if (yHi < d.top - 0.03 || yLo > d.bottom + 0.03) share = 0;  // hand wholly above or below the drum
    if (share <= 0) { this.release(c); return 0; }
    if (Math.abs(c.vx) < this.p.deadZone) return 0;        // hand resting on the drum, not swiping
    if (!c.touching && this.onSwipe) this.onSwipe(c.label, c.vx < 0 ? 'left' : 'right');
    c.touching = true;
    const r = this.p.drumRadius;
    // Limit the impulse so one slow sample can't overshoot the hand's own speed.
    const k = Math.min(1, (2 * this.p.handFriction / this.p.drumMass) * dtS * share);
    const dOmega = (this.matchingOmega(c.vx, d) - this.omega) * k;
    return (dOmega * this.inertia) / dt;                   // τ = I·Δω / Δt_frame
  }

  release(c) {
    if (!c.touching) return;
    c.touching = false;
    if (this.onRelease) this.onRelease(c.label, this.omega, this.coastTurns());
  }

  coastTurns() {
    const I = this.inertia, a = this.p.bearingTorque / I, k = this.p.bearingDrag / I, w = Math.abs(this.omega);
    return k > 0 ? (w / k - (a / (k * k)) * Math.log(1 + (k * w) / a)) / (2 * Math.PI) : 0;
  }

  step(dt, visible) {
    if (dt <= 0) return;
    let torque = 0;
    if (visible) {
      this.wheel.updateWorldMatrix(true, false);
      this.camera.updateMatrixWorld();
      const d = this.drumOnScreen();
      for (const c of this.contacts) torque += this.contactTorque(c, dt, d);
    } else {
      for (const c of this.contacts) { this.release(c); c.prev = null; }
    }
    const I = this.inertia;
    this.omega += (torque / I) * dt;
    const decel = ((this.p.bearingTorque + this.p.bearingDrag * Math.abs(this.omega)) / I) * dt;
    this.omega = Math.abs(this.omega) <= decel ? 0 : this.omega - Math.sign(this.omega) * decel;
    const maxW = this.p.maxTurnsPerSecond * 2 * Math.PI;
    this.omega = Math.max(-maxW, Math.min(maxW, this.omega));
    if (this.omega !== 0) {
      this.angle = (this.angle + this.omega * dt) % (2 * Math.PI);
      this.wheel.quaternion.copy(this.baseQuat).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), this.angle));
    }
  }
}
