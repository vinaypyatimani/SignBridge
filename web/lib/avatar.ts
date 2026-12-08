// The signing avatar: a filled, shaded 2D figure driven by the 104 landmark points
// of the sign library (hands, upper-body pose, lips, brows). Frames are normalized:
// shoulder midpoint at (0, 0), shoulder width 1, y pointing down.
//
// The library builder mirrors left-handed signers, so the signing (dominant) hand is
// always the `right_hand` group, which appears on the image left. A hand the library
// does not have is written as zeros; complete() puts a relaxed hand at that wrist.
import { handshapeFor, placeHandshape } from "./handshapes";
import { SPEC } from "./preprocess";

/** Points are [x, y] from the library, or [x, y, depth] for generated hands (depth: towards the viewer). */
export type Frame = number[][];
type V = readonly number[];
type P = [number, number];

const G = SPEC.groups;
// Pose group order is pose points 11..22: 0 L shoulder, 1 R shoulder, 2 L elbow, 3 R elbow, 4 L wrist,
// 5 R wrist, then pinky (6, 7), index (8, 9) and thumb (10, 11) knuckles.
const ARMS = [
  { hand: G.left_hand, shoulder: G.pose[0], elbow: G.pose[2], wrist: G.pose[4], knuckles: [G.pose[6], G.pose[8], G.pose[10]] },
  { hand: G.right_hand, shoulder: G.pose[1], elbow: G.pose[3], wrist: G.pose[5], knuckles: [G.pose[7], G.pose[9], G.pose[11]] },
];
// Medians measured in the ASL library, in shoulder widths.
const UPPER_ARM = 0.62, FOREARM = 0.56, HAND = 0.26;

// Outer lip contour as a closed loop over the spec's lip order: upper lip 0..10 (corner to corner), lower lip 19..11.
const LIP_OUTER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 19, 18, 17, 16, 15, 14, 13, 12, 11];
// Inner contour: upper 20..29 from one corner, lower 39..30 back from the other.
const LIP_INNER = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30];
// Drawn back to front; radius as a fraction of hand size (wrist to middle knuckle).
const FINGERS: [number[], number][] = [
  [[17, 18, 19, 20], 0.085], [[13, 14, 15, 16], 0.095], [[9, 10, 11, 12], 0.1], [[5, 6, 7, 8], 0.098], [[1, 2, 3, 4], 0.115],
];
const PALM = [0, 1, 5, 9, 13, 17];
// A relaxed open hand as (along the hand, towards the thumb), in hand sizes, for the 21 MediaPipe points.
const HAND_SHAPE: number[][] = [
  [0, 0],
  [0.25, 0.28], [0.5, 0.42], [0.72, 0.5], [0.9, 0.52],
  [1.0, 0.3], [1.36, 0.33], [1.58, 0.33], [1.73, 0.32],
  [1.0, 0.08], [1.42, 0.08], [1.67, 0.07], [1.84, 0.06],
  [0.96, -0.13], [1.34, -0.15], [1.57, -0.16], [1.72, -0.16],
  [0.88, -0.32], [1.14, -0.36], [1.31, -0.38], [1.43, -0.39],
];

const add = (a: V, b: V, k = 1): P => [a[0] + b[0] * k, a[1] + b[1] * k];
const sub = (a: V, b: V): P => [a[0] - b[0], a[1] - b[1]];
const len = (a: V) => Math.hypot(a[0], a[1]);
const unit = (a: V, fallback: P = [0, 1]): P => { const l = len(a); return l > 1e-6 ? [a[0] / l, a[1] / l] : fallback; };
const mix = (a: V, b: V, w: number): P => [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w];
const valid = (p: V | undefined) => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && (p[0] !== 0 || p[1] !== 0);
const centre = (f: Frame, idx: number[]): P => {
  let x = 0, y = 0;
  for (const i of idx) { x += f[i][0]; y += f[i][1]; }
  return [x / idx.length, y / idx.length];
};
// The perpendicular of dir that points the same way as `towards`.
const perpTowards = (dir: V, towards: V): P => {
  const p: P = [-dir[1], dir[0]];
  return p[0] * towards[0] + p[1] * towards[1] >= 0 ? p : [-p[0], -p[1]];
};

function relaxedHand(wrist: V, dir: V, thumb: V, size = HAND): Frame {
  return HAND_SHAPE.map(([a, c]) => add(add(wrist, dir, a * size), thumb, c * size));
}

function setArm(f: Frame, arm: (typeof ARMS)[number], elbow: V, wrist: V, dir: V, thumb: V) {
  f[arm.elbow] = [...elbow];
  f[arm.wrist] = [...wrist];
  relaxedHand(wrist, dir, thumb).forEach((p, i) => (f[arm.hand[i]] = p));
  arm.knuckles.forEach((k, i) => (f[k] = f[arm.hand[[17, 5, 2][i]]]));
}

// Neutral face, shoulders and hands loosely together at the waist.
const REST: Frame = (() => {
  const f: Frame = SPEC.indices.map(() => [0, 0]);
  G.left_brow.forEach((k, i) => { const t = i / 4; f[k] = [-0.25 + 0.19 * t, -0.555 - 0.025 * Math.sin(Math.PI * (0.25 + 0.75 * t))]; });
  G.right_brow.forEach((k, i) => { const t = i / 4; f[k] = [0.06 + 0.19 * t, -0.555 - 0.025 * Math.sin(Math.PI * (1 - 0.75 * t))]; });
  const lip = (t: number, curve: number): P => [-0.09 + 0.18 * t, -0.31 + curve * Math.sin(Math.PI * t)];
  for (let j = 0; j <= 10; j++) f[G.lips[j]] = add(lip(j / 10, -0.026), [0, 0.008 * Math.exp(-(((j / 10 - 0.5) / 0.08) ** 2))]);
  for (let j = 0; j < 9; j++) f[G.lips[11 + j]] = lip((j + 1) / 10, 0.032);
  for (let j = 0; j < 10; j++) f[G.lips[20 + j]] = mix(lip(j / 10, -0.004), [0, -0.31], 0.15);
  for (let j = 0; j < 10; j++) f[G.lips[30 + j]] = mix(lip((j + 1) / 10, 0.004), [0, -0.31], 0.15);
  f[ARMS[0].shoulder] = [0.5, 0];
  f[ARMS[1].shoulder] = [-0.5, 0];
  for (const [arm, x] of [[ARMS[0], 1], [ARMS[1], -1]] as const) {
    const dir = unit([-0.85 * x, 0.5]);
    setArm(f, arm, [0.62 * x, 0.6], [0.27 * x, 0.97], dir, perpTowards(dir, [0, -1]));
  }
  return f;
})();

/** Resting pose; breathes gently when motion is allowed. */
export function restFrame(now: number, motion: boolean): Frame {
  const dy = motion ? 0.006 * Math.sin((now / 4200) * 2 * Math.PI) : 0;
  return REST.map((p) => [p[0], p[1] + dy]);
}

// Fingerspelling: the dominant hand beside the chin, palm to the viewer, hand a little larger
// than the library's median so the handshape reads clearly.
const SPELL_WRIST: P = [-0.47, 0.04], SPELL_ELBOW: P = [-0.82, 0.52], SPELL_HAND = 0.3;

/**
 * Dominant hand forming a fingerspelled letter or digit. `t` in [0, 1] runs through the letter
 * (J and Z move); `shift` slides the hand sideways, used for a repeated letter.
 * Characters without a handshape get a relaxed raised hand.
 */
export function spellFrame(ch: string, t = 0.5, shift = 0): Frame {
  const f = REST.map((p) => [...p]);
  const shape = handshapeFor(ch);
  const wrist: P = [SPELL_WRIST[0] + shift, SPELL_WRIST[1]];
  if (!shape) {
    const dir = unit([0.12, -1]);
    setArm(f, ARMS[1], SPELL_ELBOW, wrist, dir, perpTowards(dir, [1, 0]));
    return f;
  }
  const arm = ARMS[1];
  const hand = placeHandshape(shape, wrist, SPELL_HAND, 1, t);
  hand.forEach((p, i) => (f[arm.hand[i]] = p));
  f[arm.elbow] = [SPELL_ELBOW[0] + shift * 0.5, SPELL_ELBOW[1]];
  f[arm.wrist] = [...hand[0]];
  arm.knuckles.forEach((k, i) => (f[k] = [...hand[[17, 5, 2][i]]]));
  return f;
}

/** Fill in what the library lacks: a hand it dropped gets a relaxed hand at that arm's wrist. */
export function complete(frame: Frame): Frame {
  const f = frame.map((p) => [p[0], p[1]]);
  for (const arm of ARMS) {
    if (arm.hand.every((k) => valid(f[k]))) continue;
    const elbow = valid(f[arm.elbow]) ? f[arm.elbow] : REST[arm.elbow];
    const wrist = valid(f[arm.wrist]) ? f[arm.wrist] : REST[arm.wrist];
    const dir = unit(sub(wrist, elbow));
    setArm(f, arm, elbow, wrist, dir, perpTowards(dir, [-wrist[0], 0]));
  }
  return f.map((p, k) => (valid(p) ? p : [...REST[k]]));
}

/** Light temporal smoothing: the library is a median of signers and still jitters a little. */
export function smooth(frames: Frame[], passes = 2): Frame[] {
  let out = frames;
  for (let n = 0; n < passes; n++) {
    const src = out;
    out = src.map((f, i) => f.map((p, k) => {
      const a = src[Math.max(0, i - 1)][k], b = src[Math.min(src.length - 1, i + 1)][k];
      return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4];
    }));
  }
  return out;
}

export function blend(a: Frame, b: Frame, w: number): Frame {
  if (w >= 1) return b;
  return a.map((p, k) => {
    const q = b[k], r: number[] = mix(p, q, w);
    if (p.length > 2 || q.length > 2) r.push((p[2] ?? 0) + ((q[2] ?? 0) - (p[2] ?? 0)) * w);
    return r;
  });
}

/** Frame at a fractional index, interpolated so playback is smooth at any frame rate. */
export function sample(frames: Frame[], k: number): Frame {
  const i = Math.min(frames.length - 1, Math.max(0, Math.floor(k)));
  return blend(frames[i], frames[Math.min(frames.length - 1, i + 1)], Math.min(1, Math.max(0, k - i)));
}

// The recorded elbow, moved only as far as needed so neither segment is longer than a real arm.
// Pose and hand landmarks disagree in the library; the forearm always ends at the hand's wrist.
// Arms pointing at the camera look short in 2D, so only the maximum lengths are enforced.
function elbowFor(shoulder: V, wrist: V, hint: V, scale: number): P {
  const u = UPPER_ARM * scale, l = FOREARM * scale;
  const to = sub(wrist, shoulder), d = len(to);
  if (d >= u + l) return add(shoulder, unit(to), (d * u) / (u + l));
  let e: P = [hint[0], hint[1]];
  for (let n = 0; n < 8; n++) { // alternating projections onto the two reachable discs
    if (len(sub(e, shoulder)) > u) e = add(shoulder, unit(sub(e, shoulder)), u);
    if (len(sub(e, wrist)) > l) e = add(wrist, unit(sub(e, wrist)), l);
  }
  return e;
}

export type Palette = Record<"skin" | "skinLight" | "skinShade" | "skinEdge" | "hair" | "shirt" | "shirtShade" | "shirtEdge"
  | "lip" | "mouth" | "eye" | "iris" | "accent" | "surface", string>;

export function readPalette(el: Element): Palette {
  const css = getComputedStyle(el);
  const v = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback;
  return {
    skin: v("--avatar-skin", "#d9a07c"), skinLight: v("--avatar-skin-light", "#ecc1a2"),
    skinShade: v("--avatar-skin-shade", "#b57a58"), skinEdge: v("--avatar-skin-edge", "#8c5a3e"),
    hair: v("--avatar-hair", "#2b1d16"), shirt: v("--avatar-shirt", "#2f3c4b"),
    shirtShade: v("--avatar-shirt-shade", "#212b37"), shirtEdge: v("--avatar-shirt-edge", "#18202a"),
    lip: v("--avatar-lip", "#b2625a"), mouth: v("--avatar-mouth", "#4f2020"),
    eye: v("--avatar-eye", "#f7f3ef"), iris: v("--avatar-iris", "#4b3527"),
    accent: v("--speaker", "#3d3fa6"), surface: v("--surface", "#ffffff"),
  };
}

// A limb segment: circles at both ends joined by tangents, radii in pixels.
function capsule(ctx: CanvasRenderingContext2D, a: V, b: V, ra: number, rb: number) {
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  ctx.moveTo(a[0] + Math.cos(ang + Math.PI / 2) * ra, a[1] + Math.sin(ang + Math.PI / 2) * ra);
  ctx.arc(a[0], a[1], ra, ang + Math.PI / 2, ang + (3 * Math.PI) / 2);
  ctx.arc(b[0], b[1], rb, ang - Math.PI / 2, ang + Math.PI / 2);
  ctx.closePath();
}

/** A #rrggbb colour lightened (k > 0) or darkened (k < 0); other colour forms pass through. */
function shadeHex(c: string, k: number): string {
  const m = /^#([0-9a-f]{6})$/i.exec(c.trim());
  if (!m) return c;
  const n = parseInt(m[1], 16);
  const ch = (v: number) => Math.round(k > 0 ? v + (255 - v) * k : v * (1 + k));
  return `rgb(${ch(n >> 16)}, ${ch((n >> 8) & 255)}, ${ch(n & 255)})`;
}

function polygon(ctx: CanvasRenderingContext2D, pts: V[]) {
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
}

export function drawAvatar(ctx: CanvasRenderingContext2D, f: Frame, width: number, height: number, pal: Palette, blink: boolean) {
  // Head to waist: about 25% larger than a full upper body, so handshapes read clearly.
  const s = height / 1.95, ox = width / 2, oy = height * 0.44;
  const X = (p: V): P => [ox + p[0] * s, oy + p[1] * s];
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const shA = f[ARMS[1].shoulder], shB = f[ARMS[0].shoulder]; // image left, image right
  const sw = Math.min(1.3, Math.max(0.7, len(sub(shB, shA))));
  const mid = mix(shA, shB, 0.5);

  // Head geometry from brows and lips: the brow-to-mouth line sets size and tilt.
  const browA = centre(f, G.left_brow), browB = centre(f, G.right_brow), brow = mix(browA, browB, 0.5);
  const lips = centre(f, LIP_OUTER.map((i) => G.lips[i]));
  const down = unit(sub(lips, brow), [0, 1]), side = [down[1], -down[0]];
  const d = Math.min(0.34, Math.max(0.18, len(sub(lips, brow))));
  // Brows sit 36% down the head and the chin about half a brow-to-mouth distance below the lips.
  const H = d / 0.42, W = H * 0.78, hh = (H / 2) * s, hw = (W / 2) * s;
  const head = add(brow, down, 0.14 * H);
  const tilt = Math.atan2(-down[0], down[1]);

  // Neck, then the top over it with a scooped neckline.
  ctx.fillStyle = pal.skin;
  const neckTop = add(head, down, 0.25 * H), neckBottom = add(mid, [0, 0.14 * sw]);
  polygon(ctx, [X(add(neckTop, side, -0.11)), X(add(neckTop, side, 0.11)), X(add(neckBottom, [0.14, 0])), X(add(neckBottom, [-0.14, 0]))]);
  ctx.fill();
  ctx.save();
  ctx.clip();
  ctx.fillStyle = pal.skinShade;
  ctx.globalAlpha = 0.45;
  ctx.beginPath();
  ctx.ellipse(...X(add(head, down, 0.44 * H)), hw * 0.75, hh * 0.22, tilt, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const k = sw;
  // Shoulder landmarks are joint centres: the shoulder line slopes down from the neck to just above them.
  const neckA = add(mid, [-0.15 * k, -0.1 * k]), neckB = add(mid, [0.15 * k, -0.1 * k]);
  const top = ctx.createLinearGradient(0, X(mid)[1], 0, height);
  top.addColorStop(0, pal.shirt);
  top.addColorStop(1, pal.shirtShade);
  ctx.beginPath();
  ctx.moveTo(...X(neckA));
  ctx.lineTo(...X(add(shA, [0.05 * k, -0.085 * k])));
  ctx.quadraticCurveTo(...X(add(shA, [-0.1 * k, -0.09 * k])), ...X(add(shA, [-0.135 * k, 0.06 * k])));
  ctx.lineTo(...X(add(shA, [-0.12 * k, 0.9 * k])));
  ctx.lineTo(...X(add(shA, [-0.05 * k, 3 * k])));
  ctx.lineTo(...X(add(shB, [0.05 * k, 3 * k])));
  ctx.lineTo(...X(add(shB, [0.12 * k, 0.9 * k])));
  ctx.lineTo(...X(add(shB, [0.135 * k, 0.06 * k])));
  ctx.quadraticCurveTo(...X(add(shB, [0.1 * k, -0.09 * k])), ...X(add(shB, [-0.05 * k, -0.085 * k])));
  ctx.lineTo(...X(neckB));
  ctx.quadraticCurveTo(...X(add(mid, [0, 0.1 * k])), ...X(neckA));
  ctx.closePath();
  ctx.fillStyle = top;
  ctx.fill();
  ctx.save();
  ctx.clip();
  // Body turns away at the sides; a soft light falls on the chest.
  const [lx] = X(add(shA, [-0.14 * k, 0])), [rx] = X(add(shB, [0.14 * k, 0]));
  const sides = ctx.createLinearGradient(lx, 0, rx, 0);
  sides.addColorStop(0, "rgba(0,0,0,0.28)");
  sides.addColorStop(0.22, "rgba(0,0,0,0)");
  sides.addColorStop(0.45, "rgba(255,255,255,0.06)");
  sides.addColorStop(0.78, "rgba(0,0,0,0)");
  sides.addColorStop(1, "rgba(0,0,0,0.32)");
  ctx.fillStyle = sides;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();
  ctx.strokeStyle = pal.shirtEdge;
  ctx.lineWidth = 2;
  ctx.stroke();
  // Ribbed crew collar.
  ctx.beginPath();
  ctx.moveTo(...X(neckA));
  ctx.quadraticCurveTo(...X(add(mid, [0, 0.1 * k])), ...X(neckB));
  ctx.strokeStyle = pal.shirtShade;
  ctx.lineWidth = Math.max(3, 0.03 * s);
  ctx.stroke();
  ctx.strokeStyle = pal.shirtEdge;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Head in its own tilted frame: hair behind, ears, face, hair in front.
  ctx.save();
  ctx.translate(...X(head));
  ctx.rotate(tilt);
  const facePath = (g: number) => {
    const w = hw * g, h = hh * g;
    ctx.beginPath();
    ctx.moveTo(0, -h);
    ctx.bezierCurveTo(w * 0.62, -h, w, -h * 0.55, w, -h * 0.05);
    ctx.bezierCurveTo(w, h * 0.45, w * 0.55, h * 0.92, 0, h);
    ctx.bezierCurveTo(-w * 0.55, h * 0.92, -w, h * 0.45, -w, -h * 0.05);
    ctx.bezierCurveTo(-w, -h * 0.55, -w * 0.62, -h, 0, -h);
    ctx.closePath();
  };
  ctx.save();
  ctx.beginPath();
  ctx.rect(-hw * 2, -hh * 2, hw * 4, hh * 2.1);
  ctx.clip();
  const hairBack = ctx.createRadialGradient(-hw * 0.3, -hh * 0.9, hh * 0.1, 0, -hh * 0.2, hh * 1.3);
  hairBack.addColorStop(0, shadeHex(pal.hair, 0.35));
  hairBack.addColorStop(0.6, pal.hair);
  hairBack.addColorStop(1, shadeHex(pal.hair, -0.4));
  ctx.fillStyle = hairBack;
  ctx.beginPath();
  ctx.ellipse(0, -hh * 0.16, hw * 1.16, hh * 1.1, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  ctx.fillStyle = pal.skin;
  ctx.strokeStyle = pal.skinEdge;
  ctx.lineWidth = 1.5;
  for (const x of [-1, 1]) {
    ctx.beginPath();
    ctx.ellipse(x * hw * 0.97, hh * 0.04, hw * 0.15, hh * 0.2, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  const skin = ctx.createRadialGradient(-hw * 0.2, -hh * 0.25, hh * 0.1, 0, 0, hh * 1.15);
  skin.addColorStop(0, pal.skinLight);
  skin.addColorStop(0.55, pal.skin);
  skin.addColorStop(1, pal.skinShade);
  facePath(1);
  ctx.fillStyle = skin;
  ctx.fill();
  ctx.stroke();
  // Cheeks and the jaw in soft shade, then the hairline with a side part and a sheen.
  ctx.save();
  facePath(1);
  ctx.clip();
  for (const x of [-1, 1]) {
    const blush = ctx.createRadialGradient(x * hw * 0.52, hh * 0.28, 0, x * hw * 0.52, hh * 0.28, hw * 0.34);
    blush.addColorStop(0, "rgba(214,110,96,0.22)");
    blush.addColorStop(1, "rgba(214,110,96,0)");
    ctx.fillStyle = blush;
    ctx.fillRect(-hw, -hh, hw * 2, hh * 2);
  }
  const jaw = ctx.createLinearGradient(0, hh * 0.5, 0, hh);
  jaw.addColorStop(0, "rgba(0,0,0,0)");
  jaw.addColorStop(1, "rgba(80,40,20,0.16)");
  ctx.fillStyle = jaw;
  ctx.fillRect(-hw, -hh, hw * 2, hh * 2);
  ctx.restore();
  ctx.save();
  facePath(1.05);
  ctx.clip();
  const fringe = () => {
    ctx.beginPath();
    ctx.moveTo(-hw * 1.1, -hh * 0.05);
    ctx.quadraticCurveTo(-hw * 0.95, -hh * 0.5, -hw * 0.45, -hh * 0.62);
    ctx.quadraticCurveTo(-hw * 0.3, -hh * 0.5, -hw * 0.28, -hh * 0.6);
    ctx.quadraticCurveTo(hw * 0.35, -hh * 0.72, hw * 0.85, -hh * 0.42);
    ctx.quadraticCurveTo(hw * 1.02, -hh * 0.3, hw * 1.1, -hh * 0.02);
    ctx.lineTo(hw * 1.1, -hh * 1.2);
    ctx.lineTo(-hw * 1.1, -hh * 1.2);
    ctx.closePath();
  };
  const hairFront = ctx.createLinearGradient(-hw, -hh, hw, -hh * 0.4);
  hairFront.addColorStop(0, shadeHex(pal.hair, 0.2));
  hairFront.addColorStop(1, shadeHex(pal.hair, -0.25));
  // Shadow of the hairline on the forehead, then the hair over it.
  ctx.save();
  facePath(1);
  ctx.clip();
  ctx.translate(0, hh * 0.05);
  fringe();
  ctx.fillStyle = "rgba(60,30,15,0.18)";
  ctx.fill();
  ctx.restore();
  fringe();
  ctx.fillStyle = hairFront;
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.lineWidth = Math.max(1.5, hw * 0.05);
  ctx.beginPath();
  ctx.moveTo(-hw * 0.2, -hh * 0.92);
  ctx.quadraticCurveTo(hw * 0.4, -hh * 0.95, hw * 0.75, -hh * 0.62);
  ctx.stroke();
  ctx.strokeStyle = "rgba(0,0,0,0.25)";
  ctx.lineWidth = Math.max(1, hw * 0.025);
  ctx.beginPath();
  ctx.moveTo(-hw * 0.3, -hh * 0.62);
  ctx.quadraticCurveTo(-hw * 0.32, -hh * 0.85, -hw * 0.2, -hh * 1.05);
  ctx.stroke();
  ctx.restore();
  ctx.restore();

  // Eyes under the brows, nose, brows, mouth: all from the recorded face points.
  const ds = d * s;
  for (const b of [browA, browB]) {
    const eye = add(add(b, down, 0.24 * d), sub(brow, b), 0.1);
    ctx.save();
    ctx.translate(...X(eye));
    ctx.rotate(tilt);
    const ew = 0.19 * ds, eh = 0.075 * ds;
    ctx.beginPath();
    ctx.moveTo(-ew, 0);
    ctx.quadraticCurveTo(0, blink ? eh * 0.2 : -eh * 1.6, ew, 0);
    ctx.quadraticCurveTo(0, eh * 1.2, -ew, 0);
    ctx.closePath();
    if (blink) {
      ctx.fillStyle = pal.skinShade;
      ctx.fill();
    } else {
      ctx.fillStyle = pal.eye;
      ctx.fill();
      ctx.save();
      ctx.clip();
      ctx.fillStyle = pal.iris;
      ctx.beginPath();
      ctx.arc(0, eh * 0.1, 0.085 * ds, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#120c0a";
      ctx.beginPath();
      ctx.arc(0, eh * 0.1, 0.038 * ds, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.beginPath();
      ctx.arc(0.03 * ds, -0.02 * ds, 0.017 * ds, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    ctx.strokeStyle = pal.hair;
    ctx.lineWidth = Math.max(1.5, 0.028 * ds);
    ctx.beginPath();
    ctx.moveTo(-ew * 1.05, eh * 0.1);
    ctx.quadraticCurveTo(0, blink ? eh * 0.5 : -eh * 1.65, ew * 1.05, eh * 0.1);
    ctx.stroke();
    if (!blink) { // upper-lid crease
      ctx.strokeStyle = pal.skinShade;
      ctx.lineWidth = Math.max(1, 0.014 * ds);
      ctx.beginPath();
      ctx.moveTo(-ew * 0.8, -eh * 1.1);
      ctx.quadraticCurveTo(0, -eh * 2.5, ew * 0.9, -eh * 0.9);
      ctx.stroke();
    }
    ctx.restore();
  }

  ctx.strokeStyle = pal.skinShade;
  ctx.lineWidth = Math.max(1.2, 0.022 * ds);
  const tip = add(brow, down, 0.66 * d);
  ctx.beginPath();
  ctx.moveTo(...X(add(tip, side, -0.12 * d)));
  ctx.quadraticCurveTo(...X(add(tip, down, 0.08 * d)), ...X(add(tip, side, 0.12 * d)));
  ctx.moveTo(...X(add(add(brow, down, 0.28 * d), side, 0.07 * d)));
  ctx.quadraticCurveTo(...X(add(add(tip, down, -0.12 * d), side, 0.1 * d)), ...X(add(add(tip, down, -0.02 * d), side, 0.08 * d)));
  ctx.stroke();

  ctx.strokeStyle = pal.hair;
  ctx.lineWidth = Math.max(2, 0.075 * ds);
  for (const g of [G.left_brow, G.right_brow]) {
    ctx.beginPath();
    g.forEach((i, j) => (j ? ctx.lineTo(...X(f[i])) : ctx.moveTo(...X(f[i]))));
    ctx.stroke();
  }

  const outer = LIP_OUTER.map((i) => X(f[G.lips[i]])), inner = LIP_INNER.map((i) => X(f[G.lips[i]]));
  polygon(ctx, outer);
  ctx.fillStyle = pal.lip;
  ctx.fill();
  ctx.strokeStyle = pal.skinEdge;
  ctx.lineWidth = 1;
  ctx.stroke();
  let area = 0;
  inner.forEach((p, i) => { const q = inner[(i + 1) % inner.length]; area += p[0] * q[1] - q[0] * p[1]; });
  ctx.fillStyle = pal.mouth;
  ctx.strokeStyle = pal.mouth;
  if (Math.abs(area) / 2 > 6) { polygon(ctx, inner); ctx.fill(); }
  else { ctx.lineWidth = 1.5; ctx.beginPath(); inner.slice(0, 10).forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke(); }

  // Arms and hands, the non-dominant side first so the signing hand is in front.
  for (const arm of ARMS) {
    const sh = f[arm.shoulder], wr = f[arm.hand[0]];
    const el = elbowFor(sh, wr, f[arm.elbow], sw);
    const cuff = mix(el, wr, 0.86);
    const hand = arm.hand.map((i) => X(f[i]));
    const hs = Math.min(0.4, Math.max(0.12, len(sub(f[arm.hand[9]], wr)))) * s;

    ctx.beginPath();
    capsule(ctx, X(mix(el, wr, 0.78)), X(wr), 0.045 * s + 1.5, 0.04 * s + 1.5);
    ctx.fillStyle = pal.skinEdge;
    ctx.fill();
    ctx.beginPath();
    capsule(ctx, X(mix(el, wr, 0.78)), X(wr), 0.045 * s, 0.04 * s);
    ctx.fillStyle = pal.skin;
    ctx.fill();

    for (const [pad, colour] of [[2, pal.shirtEdge], [0, pal.shirt]] as const) {
      ctx.beginPath();
      capsule(ctx, X(add(sh, [0, 0.03 * sw])), X(el), 0.09 * s * sw + pad, 0.075 * s * sw + pad);
      capsule(ctx, X(el), X(cuff), 0.078 * s * sw + pad, 0.06 * s * sw + pad);
      ctx.fillStyle = colour;
      ctx.fill();
    }
    // Sleeve volume: each segment shaded across its width like a cylinder.
    for (const [a, b, ra, rb] of [[add(sh, [0, 0.03 * sw]), el, 0.09, 0.075], [el, cuff, 0.078, 0.06]] as const) {
      const pa = X(a), pb = X(b), u = unit(sub(pb, pa)), n: P = [-u[1], u[0]];
      const r = Math.max(ra, rb) * s * sw, m = mix(pa, pb, 0.5);
      const g = ctx.createLinearGradient(m[0] + n[0] * r, m[1] + n[1] * r, m[0] - n[0] * r, m[1] - n[1] * r);
      g.addColorStop(0, "rgba(0,0,0,0.26)");
      g.addColorStop(0.45, "rgba(255,255,255,0.05)");
      g.addColorStop(0.7, "rgba(255,255,255,0.02)");
      g.addColorStop(1, "rgba(0,0,0,0.2)");
      ctx.beginPath();
      capsule(ctx, pa, pb, ra * s * sw, rb * s * sw);
      ctx.fillStyle = g;
      ctx.fill();
    }

    drawHand(ctx, hand, arm.hand.map((i) => f[i][2] ?? 0), hs, pal);
  }
  ctx.restore();
}

/**
 * One hand: palm and five fingers drawn back to front. Depth (towards the viewer) comes with
 * generated handshapes; library hands have none and keep a fixed order (palm, pinky .. thumb).
 */
function drawHand(ctx: CanvasRenderingContext2D, hand: P[], depth: number[], hs: number, pal: Palette) {
  const edge = Math.max(1.2, hs * 0.022);
  const avg = (idx: number[]) => idx.reduce((a, i) => a + depth[i], 0) / idx.length;
  const parts: { z: number; order: number; draw: () => void }[] = [];

  parts.push({ z: avg(PALM), order: 0, draw: () => {
    polygon(ctx, PALM.map((i) => hand[i]));
    for (const [pad, colour] of [[2 * edge, pal.skinEdge], [0, pal.skin]] as const) {
      ctx.lineWidth = hs * 0.22 + pad;
      ctx.strokeStyle = colour;
      ctx.fillStyle = colour;
      ctx.stroke();
      ctx.fill();
    }
    // Soft shading towards the little-finger side and the heel of the hand.
    const g = ctx.createLinearGradient(...hand[5], ...hand[17]);
    g.addColorStop(0, "rgba(255,255,255,0)");
    g.addColorStop(1, "rgba(0,0,0,0.10)");
    polygon(ctx, PALM.map((i) => hand[i]));
    ctx.fillStyle = g;
    ctx.fill();
  } });

  FINGERS.forEach(([chain, r], order) => {
    const full = chain;
    parts.push({ z: avg(full), order: order + 1, draw: () => {
      const radius = (j: number) => r * hs * (1 - 0.08 * j);
      for (const [pad, colour] of [[edge, pal.skinEdge], [0, pal.skin]] as const) {
        ctx.beginPath();
        for (let j = 0; j < full.length - 1; j++) capsule(ctx, hand[full[j]], hand[full[j + 1]], radius(j) + pad, radius(j + 1) + pad);
        ctx.fillStyle = colour;
        ctx.fill();
      }
      // Highlight along the finger and creases at the two joints give it volume.
      ctx.save();
      ctx.lineCap = "round";
      ctx.strokeStyle = pal.skinLight;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = r * hs * 0.55;
      ctx.beginPath();
      full.forEach((k, j) => (j ? ctx.lineTo(...hand[k]) : ctx.moveTo(...hand[k])));
      ctx.stroke();
      ctx.globalAlpha = 0.5;
      ctx.strokeStyle = pal.skinShade;
      ctx.lineWidth = Math.max(1, hs * 0.012);
      for (const j of [1, 2]) {
        const a = hand[full[j]], dir = unit(sub(hand[full[j + 1]], hand[full[j - 1]]));
        const n: P = [-dir[1], dir[0]], w = radius(j) * 0.7;
        ctx.beginPath();
        ctx.moveTo(a[0] + n[0] * w, a[1] + n[1] * w);
        ctx.lineTo(a[0] - n[0] * w, a[1] - n[1] * w);
        ctx.stroke();
      }
      ctx.restore();
    } });
  });

  parts.sort((a, b) => a.z - b.z || a.order - b.order).forEach((p) => p.draw());
}

/** A letter (fingerspelling without a recording) beside the raised hand, or a short text at the bottom. */
export function drawBadge(ctx: CanvasRenderingContext2D, item: { letter?: string; text?: string }, width: number, height: number, pal: Palette) {
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  if (item.letter) {
    const size = height * 0.17, x = width * 0.05, y = height * 0.06;
    ctx.fillStyle = pal.surface;
    ctx.beginPath();
    ctx.roundRect(x, y, size, size, size * 0.18);
    ctx.fill();
    ctx.fillStyle = pal.accent;
    ctx.font = `700 ${size * 0.72}px "Atkinson Hyperlegible", sans-serif`;
    ctx.fillText(item.letter, x + size / 2, y + size / 2 + size * 0.04);
  } else if (item.text) {
    const h = height * 0.11;
    ctx.fillStyle = pal.surface;
    ctx.beginPath();
    ctx.roundRect(width * 0.05, height - h - 12, width * 0.9, h, h / 2);
    ctx.fill();
    ctx.fillStyle = pal.accent;
    ctx.font = `700 ${h * 0.5}px "Atkinson Hyperlegible", sans-serif`;
    ctx.fillText(item.text, width / 2, height - h / 2 - 12, width * 0.84);
  }
  ctx.restore();
}
