// ASL fingerspelling handshapes (A-Z, 0-9) for the avatar, built from a small 3D hand model:
// each finger is a chain of three bones bent by joint angles, the thumb runs from its base to a
// target, and the whole hand can be turned before it is projected to the image.
//
// Local hand frame, in hand lengths (wrist to middle knuckle = 1):
//   u  across the palm, towards the thumb
//   v  along the fingers
//   w  out of the palm (the palm faces the viewer when w points at them)
// Output points use MediaPipe's 21-point hand order and carry depth as a third value,
// so the renderer can draw curled fingers in front of or behind the palm.

type V3 = [number, number, number];

type Finger = readonly [mcp: number, pip: number, dip: number, spread?: number]; // degrees
type Thumb = { tip: V3; bulge?: V3 } | { touch: number; bulge?: V3 }; // touch: finger 1..4 (index..pinky)
export type Handshape = {
  f: readonly [Finger, Finger, Finger, Finger]; // index, middle, ring, pinky
  t: Thumb;
  roll?: number; // turn in the image plane, degrees, positive = fingers towards the body's midline
  yaw?: number; // turn about the fingers' axis, degrees, positive = palm towards the midline
  pitch?: number; // tip the fingers towards the viewer, degrees
  motion?: "J" | "Z";
};

const MCP: V3[] = [[0.3, 1.0, 0], [0.08, 1.0, 0], [-0.13, 0.96, 0], [-0.32, 0.88, 0]];
const BONES = [[0.36, 0.22, 0.15], [0.42, 0.25, 0.17], [0.38, 0.23, 0.15], [0.27, 0.17, 0.13]];
const CMC: V3 = [0.24, 0.22, 0.06];
const THUMB_LEN = [0.32, 0.24, 0.2];

const rad = (d: number) => (d * Math.PI) / 180;
const add3 = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const lerp3 = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Finger poses.
const STRAIGHT: Finger = [0, 0, 0];
const FIST: Finger = [88, 100, 55];
const CURL: Finger = [35, 62, 38]; // C and O
const BENT: Finger = [12, 108, 78]; // E: fingertips down onto the thumb
const HOOK: Finger = [8, 98, 55]; // X
const spread = (f: Finger, s: number): Finger => [f[0], f[1], f[2], s];

// Thumb tip targets.
const ACROSS_PALM: V3 = [-0.06, 0.52, 0.2]; // B, 4
const OVER_FIST: V3 = [-0.02, 0.83, 0.47]; // S, I, X, 1: across the curled fingers
const HOLD_RING: V3 = [-0.12, 0.8, 0.42]; // U, V, K-family: holding ring and pinky down

export const HANDSHAPES: Record<string, Handshape> = {
  A: { f: [FIST, FIST, FIST, FIST], t: { tip: [0.47, 0.98, 0.16], bulge: [0.15, 0, 0] } },
  B: { f: [spread(STRAIGHT, 2), STRAIGHT, spread(STRAIGHT, -2), spread(STRAIGHT, -4)], t: { tip: ACROSS_PALM, bulge: [0, 0, 1] } },
  C: { f: [CURL, CURL, CURL, CURL], t: { tip: [0.3, 0.68, 0.62], bulge: [0.6, -0.4, 0.4] }, yaw: 48 },
  D: { f: [STRAIGHT, [42, 78, 42], [44, 78, 40], [46, 76, 38]], t: { touch: 2, bulge: [0.4, -0.3, 0.6] } },
  E: { f: [BENT, BENT, BENT, BENT], t: { tip: [-0.04, 0.66, 0.24], bulge: [0.2, -0.3, 1] } },
  F: { f: [[44, 70, 40], spread(STRAIGHT, 2), spread(STRAIGHT, -8), spread(STRAIGHT, -16)], t: { touch: 1, bulge: [0.5, -0.3, 0.5] } },
  G: { f: [STRAIGHT, FIST, FIST, FIST], t: { tip: [0.4, 1.02, 0.1], bulge: [0.3, 0, 0] }, roll: 80, yaw: 160 },
  H: { f: [spread(STRAIGHT, 2), spread(STRAIGHT, -2), FIST, FIST], t: { tip: [0.02, 0.88, 0.4], bulge: [0.3, -0.2, 0.6] }, roll: 80, yaw: 160 },
  I: { f: [FIST, FIST, FIST, spread(STRAIGHT, -4)], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] } },
  J: { f: [FIST, FIST, FIST, spread(STRAIGHT, -4)], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] }, motion: "J" },
  K: { f: [spread(STRAIGHT, 8), [32, 0, 0, -12], FIST, FIST], t: { tip: [0.1, 1.22, 0.24], bulge: [0.4, -0.2, 0.4] } },
  L: { f: [STRAIGHT, FIST, FIST, FIST], t: { tip: [0.98, 0.42, 0.04], bulge: [0.1, 0.2, 0] } },
  M: { f: [[80, 85, 35], [80, 85, 35], [78, 85, 35], FIST], t: { tip: [-0.24, 0.8, 0.14], bulge: [0.2, -0.4, 0.4] } },
  N: { f: [[80, 85, 35], [80, 85, 35], FIST, FIST], t: { tip: [-0.04, 0.8, 0.14], bulge: [0.2, -0.4, 0.4] } },
  O: { f: [[38, 64, 40], [40, 62, 38], [42, 60, 36], [44, 58, 34]], t: { touch: 1, bulge: [0.5, -0.4, 0.4] }, yaw: 45 },
  P: { f: [spread(STRAIGHT, 8), [32, 0, 0, -12], FIST, FIST], t: { tip: [0.1, 1.22, 0.24], bulge: [0.4, -0.2, 0.4] }, roll: 165, yaw: 25 },
  Q: { f: [STRAIGHT, FIST, FIST, FIST], t: { tip: [0.4, 1.02, 0.1], bulge: [0.3, 0, 0] }, roll: 170, yaw: 25 },
  R: { f: [[0, 0, 0, -6], [12, 0, 0, 14], FIST, FIST], t: { tip: HOLD_RING, bulge: [0.3, -0.3, 0.6] } },
  S: { f: [FIST, FIST, FIST, FIST], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] } },
  T: { f: [[70, 95, 40], FIST, FIST, FIST], t: { tip: [0.2, 0.96, 0.26], bulge: [0.4, -0.3, 0.5] } },
  U: { f: [spread(STRAIGHT, 3), spread(STRAIGHT, -3), FIST, FIST], t: { tip: HOLD_RING, bulge: [0.3, -0.3, 0.6] } },
  V: { f: [spread(STRAIGHT, 12), spread(STRAIGHT, -10), FIST, FIST], t: { tip: HOLD_RING, bulge: [0.3, -0.3, 0.6] } },
  W: { f: [spread(STRAIGHT, 14), spread(STRAIGHT, 0), spread(STRAIGHT, -14), FIST], t: { touch: 4, bulge: [0.3, -0.4, 0.6] } },
  X: { f: [HOOK, FIST, FIST, FIST], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] } },
  Y: { f: [FIST, FIST, FIST, spread(STRAIGHT, -22)], t: { tip: [0.9, 0.66, 0.04], bulge: [0.1, 0.2, 0] } },
  Z: { f: [STRAIGHT, FIST, FIST, FIST], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] }, motion: "Z" },
  "0": { f: [[38, 64, 40], [40, 62, 38], [42, 60, 36], [44, 58, 34]], t: { touch: 1, bulge: [0.5, -0.4, 0.4] }, yaw: 45 },
  "1": { f: [STRAIGHT, FIST, FIST, FIST], t: { tip: OVER_FIST, bulge: [0.3, -0.3, 0.6] } },
  "2": { f: [spread(STRAIGHT, 12), spread(STRAIGHT, -10), FIST, FIST], t: { tip: HOLD_RING, bulge: [0.3, -0.3, 0.6] } },
  "3": { f: [spread(STRAIGHT, 12), spread(STRAIGHT, -8), FIST, FIST], t: { tip: [0.86, 0.72, 0.06], bulge: [0.1, 0.2, 0] } },
  "4": { f: [spread(STRAIGHT, 12), spread(STRAIGHT, 2), spread(STRAIGHT, -9), spread(STRAIGHT, -20)], t: { tip: ACROSS_PALM, bulge: [0, 0, 1] } },
  "5": { f: [spread(STRAIGHT, 14), spread(STRAIGHT, 2), spread(STRAIGHT, -10), spread(STRAIGHT, -22)], t: { tip: [0.86, 0.72, 0.06], bulge: [0.1, 0.2, 0] } },
  "6": { f: [spread(STRAIGHT, 14), spread(STRAIGHT, 0), spread(STRAIGHT, -14), [50, 70, 40, -6]], t: { touch: 4, bulge: [0.3, -0.4, 0.6] } },
  "7": { f: [spread(STRAIGHT, 14), spread(STRAIGHT, 0), [50, 70, 40], spread(STRAIGHT, -20)], t: { touch: 3, bulge: [0.3, -0.4, 0.6] } },
  "8": { f: [spread(STRAIGHT, 14), [50, 70, 40], spread(STRAIGHT, -10), spread(STRAIGHT, -20)], t: { touch: 2, bulge: [0.3, -0.4, 0.6] } },
  "9": { f: [[44, 70, 40], spread(STRAIGHT, 2), spread(STRAIGHT, -8), spread(STRAIGHT, -16)], t: { touch: 1, bulge: [0.5, -0.3, 0.5] } },
};

/** Letters and digits the avatar can fingerspell; accents fall back to the base letter. */
export function handshapeFor(ch: string): Handshape | null {
  const c = ch.toUpperCase();
  return HANDSHAPES[c] ?? HANDSHAPES[c.normalize("NFD")[0]] ?? null;
}

/** The 21 hand points in the local frame (before turning and projection). */
export function handPoints(h: Handshape): V3[] {
  const pts: V3[] = new Array(21);
  pts[0] = [0, 0, 0];
  h.f.forEach(([mcp, pip, dip, s = 0], i) => {
    const dir: V3 = [Math.sin(rad(s)), Math.cos(rad(s)), 0];
    let p = MCP[i], phi = 0;
    pts[5 + 4 * i] = p;
    [mcp, pip, dip].forEach((a, j) => {
      phi += rad(a);
      p = add3(p, [dir[0] * Math.cos(phi), dir[1] * Math.cos(phi), Math.sin(phi)], BONES[i][j]);
      pts[6 + 4 * i + j] = p;
    });
  });
  // Thumb: from its base to the target, bowed outwards so it keeps a natural knuckle.
  const tip: V3 = "touch" in h.t ? add3(pts[4 + 4 * h.t.touch], [0.03, -0.02, 0.04]) : h.t.tip;
  const reach = len3(sub3(tip, CMC));
  const bulge = h.t.bulge ?? [0.3, 0, 0.3];
  const bl = len3(bulge) || 1;
  const bow = (k: number): V3 => [(bulge[0] / bl) * k, (bulge[1] / bl) * k, (bulge[2] / bl) * k];
  const slack = Math.max(0, THUMB_LEN.reduce((a, b) => a + b) - reach); // shorter reach: more bend
  pts[1] = CMC;
  pts[2] = add3(lerp3(CMC, tip, 0.42), bow(0.28 * slack + 0.03));
  pts[3] = add3(lerp3(CMC, tip, 0.74), bow(0.2 * slack + 0.02));
  pts[4] = tip;
  return pts;
}

/** Turn the local hand (yaw, pitch), then map to image axes: x towards the thumb side, y down. */
function orient(p: V3, h: Handshape): V3 {
  const y = rad(h.yaw ?? 0), x = rad(h.pitch ?? 0);
  let [u, v, w] = p;
  [u, w] = [u * Math.cos(y) + w * Math.sin(y), -u * Math.sin(y) + w * Math.cos(y)];
  [v, w] = [v * Math.cos(x) - w * Math.sin(x), v * Math.sin(x) + w * Math.cos(x)];
  return [u, -v, w];
}

/** Wrist path for letters with movement (J, Z), as offsets in hand lengths over t in [0, 1]. */
function motion(kind: Handshape["motion"], t: number): { dx: number; dy: number; roll: number } {
  if (kind === "J") { // pinky scoops down and turns: the hand rotates while dipping
    const a = Math.min(1, t * 1.25);
    return { dx: 0.2 * Math.sin(a * Math.PI * 0.9), dy: 0.3 * Math.sin(a * Math.PI * 0.6), roll: 80 * a };
  }
  if (kind === "Z") { // index traces Z: across, diagonal back, across
    const a = Math.min(1, t * 1.15), path: [number, number][] = [[-0.25, -0.15], [0.3, -0.15], [-0.25, 0.3], [0.3, 0.3]];
    const seg = Math.min(2, Math.floor(a * 3)), k = a * 3 - seg;
    const [p, q] = [path[seg], path[seg + 1]];
    return { dx: p[0] + (q[0] - p[0]) * k, dy: p[1] + (q[1] - p[1]) * k, roll: 0 };
  }
  return { dx: 0, dy: 0, roll: 0 };
}

/**
 * The handshape placed in the image: 21 points [x, y, depth] around `wrist`, `size` pixels or units
 * per hand length. `thumbSide` is +1 when the thumb should be on the image right (right hand, palm
 * to the viewer), -1 for the mirror image. `t` in [0, 1] drives J and Z.
 */
export function placeHandshape(h: Handshape, wrist: readonly number[], size: number, thumbSide: 1 | -1, t = 0): number[][] {
  const m = motion(h.motion, t);
  const roll = rad((h.roll ?? 0) + m.roll) * thumbSide;
  const c = Math.cos(roll), s = Math.sin(roll);
  const ox = wrist[0] + m.dx * size * thumbSide, oy = wrist[1] + m.dy * size;
  // Turn about the middle of the palm, not the wrist, so a sideways or downward letter stays
  // where an upright one would be (beside the face) and the forearm follows the wrist.
  const PIVOT = 0.55;
  return handPoints(h).map((p) => {
    const [x0, y0, z] = orient(p, h);
    const x = x0 * thumbSide, y = y0 + PIVOT;
    return [ox + (x * c - y * s) * size, oy + (x * s + y * c - PIVOT) * size, z * size];
  });
}
