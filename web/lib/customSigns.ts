// "My signs": a personal dictionary kept in this browser.
//
// An entry is a gloss with the words it means. A recorded entry also holds a few takes of the
// sign, which are matched against new signing by dynamic time warping (no retraining needed:
// the model's 250 signs stay as they are), and a reference movement in the sign library
// layout, so the avatar can sign it back. A words-only entry links words to a sign the
// library already has (e.g. OWIE = hurt, ache) for the language model.
import type { SignLang } from "./api";
import { dropHandless, mirror, normalize, select, SPEC, type HolisticFrame } from "./preprocess";
import type { Candidate } from "./recognizer";

/** [frame][point][x, y] in the sign library layout; 0, 0 where a point was never seen. */
export type Movement = number[][][];

export type CustomSign = {
  gloss: string;
  words: string;
  /** Hand points of each take, for matching. Empty for words-only entries. */
  takes: Movement[];
  /** Median of the takes, all 104 points, for the avatar. */
  reference: Movement | null;
  /** Typical distance between this signer's own takes: sets how close a match must be. */
  spread: number;
};

export const TAKES_NEEDED = 3;
const FRAMES = 32; // as in the sign library
const LEFT: number[] = SPEC.groups.left_hand;
const RIGHT: number[] = SPEC.groups.right_hand;
const HAND_POINTS = [...LEFT, ...RIGHT];
const MISSING = 0.6;     // cost when a hand is present in one movement and absent in the other
const MIN_SPREAD = 0.12; // a floor, so three near-identical takes do not make matching too strict
const BAND = 6;          // DTW window, in frames
const MATCH_Z = 2;       // how many "spreads" from the nearest take still count as the sign
const MATCH_MAX = 0.3;   // absolute cap (shoulder widths), so loose takes cannot match everything

export function cleanGloss(s: string) {
  return s.toUpperCase().trim().replace(/\s+/g, "-").replace(/[^A-Z0-9ÄÖÜÑÁÉÍÓÚ_-]/g, "").slice(0, 40);
}

// ------------------------------------------------------------------ movement from frames

type XY = Float64Array;
const seen = (xy: XY[], hand: number[]) => xy.filter((f) => hand.some((p) => !Number.isNaN(f[2 * p]))).length;

/** Same steps as ml/trisign_ml/build_sign_library.py: normalize, dominant hand on the right,
 *  fill gaps in time, resample to 32 frames. Null when no hand was seen. */
export function toMovement(frames: HolisticFrame[]): Movement | null {
  let xy = normalize(dropHandless(select(frames)));
  const l = seen(xy, LEFT), r = seen(xy, RIGHT);
  if (!l && !r) return null;
  if (l > r) xy = mirror(xy);
  const T = xy.length, P = xy[0].length / 2;
  // Forward then backward fill of each point.
  const filled = xy.map((f) => Float64Array.from(f));
  for (let p = 0; p < P; p++) {
    let last = -1;
    for (let t = 0; t < T; t++) {
      if (!Number.isNaN(filled[t][2 * p])) last = t;
      else if (last >= 0) { filled[t][2 * p] = filled[last][2 * p]; filled[t][2 * p + 1] = filled[last][2 * p + 1]; }
    }
    const first = filled.findIndex((f) => !Number.isNaN(f[2 * p]));
    for (let t = 0; t < first; t++) { filled[t][2 * p] = filled[first][2 * p]; filled[t][2 * p + 1] = filled[first][2 * p + 1]; }
  }
  const out: Movement = [];
  for (let i = 0; i < FRAMES; i++) {
    const v = T === 1 ? 0 : (i * (T - 1)) / (FRAMES - 1);
    const lo = Math.floor(v), hi = Math.min(lo + 1, T - 1), w = v - lo;
    const frame: number[][] = [];
    for (let p = 0; p < P; p++) {
      const x = filled[lo][2 * p] * (1 - w) + filled[hi][2 * p] * w;
      const y = filled[lo][2 * p + 1] * (1 - w) + filled[hi][2 * p + 1] * w;
      frame.push(Number.isFinite(x) && Number.isFinite(y) ? [round(x), round(y)] : [0, 0]);
    }
    out.push(frame);
  }
  return out;
}

const round = (v: number) => Math.round(v * 1000) / 1000;
const present = ([x, y]: number[]) => x !== 0 || y !== 0;

/** Only the hand points, which is what matching compares (keeps storage small). */
export const handsOnly = (m: Movement): Movement => m.map((f) => HAND_POINTS.map((p) => f[p]));

// ------------------------------------------------------------------ matching

function frameCost(a: number[][], b: number[][]) {
  let s = 0, n = 0;
  for (let k = 0; k < a.length; k++) {
    const pa = present(a[k]), pb = present(b[k]);
    if (pa && pb) { s += Math.hypot(a[k][0] - b[k][0], a[k][1] - b[k][1]); n++; }
    else if (pa !== pb) { s += MISSING; n++; }
  }
  return n ? s / n : 0;
}

/** Dynamic time warping distance between two hands-only movements, per step of the path. */
export function dtw(a: Movement, b: Movement): number {
  const n = a.length, m = b.length;
  const D = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(Infinity));
  const L = Array.from({ length: n + 1 }, () => new Float64Array(m + 1));
  D[0][0] = 0;
  for (let i = 1; i <= n; i++) {
    const c = Math.round((i * m) / n);
    for (let j = Math.max(1, c - BAND); j <= Math.min(m, c + BAND); j++) {
      const cost = frameCost(a[i - 1], b[j - 1]);
      let best = D[i - 1][j - 1], len = L[i - 1][j - 1];
      if (D[i - 1][j] < best) { best = D[i - 1][j]; len = L[i - 1][j]; }
      if (D[i][j - 1] < best) { best = D[i][j - 1]; len = L[i][j - 1]; }
      D[i][j] = best + cost;
      L[i][j] = len + 1;
    }
  }
  return D[n][m] / Math.max(1, L[n][m]);
}

/** How spread out the signer's own takes are (mean pairwise distance). */
export function spreadOf(takes: Movement[]) {
  let s = 0, n = 0;
  for (let i = 0; i < takes.length; i++) for (let j = i + 1; j < takes.length; j++) { s += dtw(takes[i], takes[j]); n++; }
  return Math.max(MIN_SPREAD, n ? s / n : MIN_SPREAD);
}

/** Point-wise median of the takes: one clean reference for the avatar. */
export function medianMovement(takes: Movement[]): Movement {
  return takes[0].map((f, t) => f.map((_, p) => [0, 1].map((d) => {
    const vals = takes.map((m) => m[t][p]).filter(present).map((pt) => pt[d]).sort((x, y) => x - y);
    return vals.length ? vals[Math.floor(vals.length / 2)] : 0;
  })));
}

/** Personal signs that match a sign window, with a score in 0..1. A match must be within
 *  MATCH_Z times the spread of the signer's own takes, and never further than MATCH_MAX. */
export function matchCustom(frames: HolisticFrame[], signs: CustomSign[]): Candidate[] {
  const recorded = signs.filter((s) => s.takes.length);
  if (!recorded.length) return [];
  const m = toMovement(frames);
  if (!m) return [];
  const q = handsOnly(m);
  const out: Candidate[] = [];
  for (const s of recorded) {
    const d = Math.min(...s.takes.map((t) => dtw(q, t)));
    const z = d / s.spread;
    if (z < MATCH_Z && d < MATCH_MAX) out.push([s.gloss, Math.exp(-0.5 * z * z)]);
  }
  return out.sort((a, b) => b[1] - a[1]);
}

/** Model candidates and personal matches in one list: the model's share shrinks by the best
 *  personal score, so a clear personal match comes first. */
export function mergeCandidates(model: Candidate[], mine: Candidate[], k = 5): Candidate[] {
  if (!mine.length) return model.slice(0, k);
  const best = mine[0][1];
  const own = new Set(mine.map(([g]) => g));
  const scaled = model.filter(([g]) => !own.has(g)).map(([g, p]) => [g, p * (1 - best)] as Candidate);
  return [...mine, ...scaled].sort((a, b) => b[1] - a[1]).slice(0, k);
}

// ------------------------------------------------------------------ storage

const key = (lang: SignLang) => `signbridge.mySigns.v1.${lang}`;

export function loadSigns(lang: SignLang): CustomSign[] {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(key(lang)) : null;
    return raw ? (JSON.parse(raw) as CustomSign[]) : [];
  } catch {
    return [];
  }
}

/** Throws when the browser's storage is full. */
export function saveSigns(lang: SignLang, signs: CustomSign[]) {
  localStorage.setItem(key(lang), JSON.stringify(signs));
}

/** What the server needs: gloss, words and the reference movement. */
export const toServer = (signs: CustomSign[]) =>
  signs.map((s) => ({ gloss: s.gloss, words: s.words, frames: s.reference }));
