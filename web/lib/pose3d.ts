// Pure geometry between the sign library's frames and a 3D body (see lib/avatar3d.ts).
//
// Library frames are 2D (x right, y down, shoulder width 1). Here points move to a world
// orientation, X right, Y up, Z towards the viewer, still in shoulder widths, and the depth
// the library lacks is estimated: wrists sit in front of the body, and a hand's own depth
// comes from how much shorter its palm and finger bones look than they really are.
// Fingerspelled hands from lib/handshapes.ts already carry depth and keep it.
import { SPEC } from "./preprocess";

export type V3 = [number, number, number];
type Pt = readonly number[];

const G = SPEC.groups;

export const add = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: V3) => Math.hypot(a[0], a[1], a[2]);
export const unit = (a: V3, fallback: V3 = [0, 1, 0]): V3 => { const l = norm(a); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : fallback; };
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const smoothstep = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** A library point in world orientation (depth 0 unless the point has one). */
export const world = (p: Pt): V3 => [p[0], -p[1], p[2] ?? 0];

// Hand model in hand lengths (wrist to middle knuckle = 1), as in lib/handshapes.ts.
const ACROSS = 0.62; // index knuckle to little-finger knuckle
const SEGMENTS: Record<number, number> = { // bone length ending at this point
  2: 0.32, 3: 0.24, 4: 0.2,
  6: 0.36, 7: 0.22, 8: 0.15,
  10: 0.42, 11: 0.25, 12: 0.17,
  14: 0.38, 15: 0.23, 16: 0.15,
  18: 0.27, 19: 0.17, 20: 0.13,
};
const PALM_POINTS = [1, 5, 9, 13, 17];
export const MEDIAN_HAND = 0.267; // wrist to middle knuckle in the ASL library, shoulder widths

const hasDepth = (hand: Pt[]) => hand.some((p, i) => i > 0 && Math.abs(p[2] ?? 0) > 1e-9);

/**
 * The 21 hand points relative to the wrist, in world orientation and shoulder widths.
 * `side` is +1 for the body's right hand, -1 for the left.
 */
export function liftHand(hand: Pt[], side: 1 | -1): V3[] {
  const w0 = world(hand[0]);
  const rel = hand.map((p) => sub(world(p), w0));
  if (hasDepth(hand)) return rel;

  // Palm: the knuckle line and the hand's length look shorter when the palm turns or tips.
  const along2 = rel[9], across2 = sub(rel[5], rel[17]);
  const H = Math.max(MEDIAN_HAND * 0.9, norm(along2), norm(across2) / ACROSS);
  const along: V3 = [along2[0], along2[1], Math.sqrt(Math.max(0, H * H - dot(along2, along2)))]; // fingers tip towards the viewer
  const acrossZ = Math.sqrt(Math.max(0, (ACROSS * H) ** 2 - dot(across2, across2)));
  const across: V3 = [across2[0], across2[1], acrossZ]; // the thumb side turns towards the viewer

  // Palm points: solve each 2D offset in the (along, across) basis, then lift it with them.
  const det = along2[0] * across2[1] - along2[1] * across2[0];
  const out: V3[] = rel.map((p) => [p[0], p[1], 0]);
  if (Math.abs(det) > 1e-9) {
    for (const i of PALM_POINTS) {
      const a = (rel[i][0] * across2[1] - rel[i][1] * across2[0]) / det;
      const b = (along2[0] * rel[i][1] - along2[1] * rel[i][0]) / det;
      out[i] = [rel[i][0], rel[i][1], a * along[2] + b * across[2]];
    }
  }

  // Fingers curl towards the palm side, so a bone that looks short gains depth on that side.
  const palm = unit(cross(across, along), [0, 0, 1]);
  const toPalm = side * palm[2] >= 0 ? 1 : -1;
  const slope = norm(along2) > 1e-9 ? along[2] / norm(along2) : 0; // depth a straight finger gains per unit
  for (const chain of [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]) {
    for (let j = 1; j < chain.length; j++) {
      const k = chain[j], prev = out[chain[j - 1]];
      const d2 = Math.hypot(rel[k][0] - rel[chain[j - 1]][0], rel[k][1] - rel[chain[j - 1]][1]);
      const straight = slope * d2;
      const L = SEGMENTS[k] * H;
      const curl = Math.sqrt(Math.max(0, L * L - d2 * d2 - straight * straight));
      out[k] = [rel[k][0], rel[k][1], prev[2] + straight + toPalm * curl];
    }
  }
  return out;
}

/**
 * How far in front of the chest a wrist sits, in shoulder widths, from its height
 * (library y, down from the shoulder line): close to the body at rest, further out in the
 * signing space, and just clear of the face beside the head.
 */
export function wristDepth(y: number): number {
  return 0.3 + 0.14 * smoothstep(1.0, 0.55, y) - 0.04 * smoothstep(0.1, -0.3, y);
}

/** Two-bone reach: where the elbow goes so shoulder→elbow = upper and elbow→wrist = fore. */
export function solveElbow(shoulder: V3, wrist: V3, upper: number, fore: number, pole: V3): { elbow: V3; wrist: V3 } {
  let to = sub(wrist, shoulder);
  let d = norm(to);
  const axis = unit(to, [0, -1, 0]);
  const max = (upper + fore) * 0.999, min = Math.abs(upper - fore) + 1e-4;
  if (d > max || d < min) { d = clamp(d, min, max); wrist = add(shoulder, axis, d); to = sub(wrist, shoulder); }
  const a = (upper * upper - fore * fore + d * d) / (2 * d);
  const h = Math.sqrt(Math.max(0, upper * upper - a * a));
  // The pole direction, made perpendicular to the shoulder-wrist axis.
  let p = sub(pole, shoulder);
  p = sub(p, axis.map((v) => v * dot(p, axis)) as V3);
  const bend = unit(p, unit(cross(axis, [0, 0, 1]), [1, 0, 0]));
  return { elbow: add(add(shoulder, axis, a), bend, h), wrist };
}

/** Face measurements that drive expression: head roll, brow raise and mouth opening. */
export type Face = { roll: number; brows: number; mouth: number };

const BROW_LIP = 0.255; // median brow-to-lips height in the library, shoulder widths

export function faceOf(f: Pt[]): Face {
  const avg = (idx: number[]) => {
    let x = 0, y = 0;
    for (const i of idx) { x += f[i][0]; y += f[i][1]; }
    return [x / idx.length, y / idx.length];
  };
  const bl = avg(G.left_brow), br = avg(G.right_brow);
  const brow = [(bl[0] + br[0]) / 2, (bl[1] + br[1]) / 2];
  const lips = avg(G.lips.slice(0, 20));
  const d = Math.hypot(lips[0] - brow[0], lips[1] - brow[1]);
  // Roll, clockwise on screen: the brow line's slope and the brow-to-mouth line's lean agree.
  const roll = clamp(Math.atan2(br[1] - bl[1], br[0] - bl[0]) * 0.5 - Math.atan2(lips[0] - brow[0], lips[1] - brow[1]) * 0.5, -0.35, 0.35);
  // +1 raised, -1 lowered (furrowed); the library's middle 90% spans about ±9% around the median.
  const r = d / BROW_LIP - 1, dead = 0.035;
  const brows = clamp(Math.sign(r) * Math.max(0, Math.abs(r) - dead) / 0.06, -1, 1);
  const up = f[G.lips[25]], lo = f[G.lips[35]];
  const mouth = clamp(((lo[1] - up[1]) / Math.max(d, 1e-3) - 0.04) / 0.3, 0, 1);
  return { roll: Number.isFinite(roll) ? roll : 0, brows: Number.isFinite(brows) ? brows : 0, mouth: Number.isFinite(mouth) ? mouth : 0 };
}
