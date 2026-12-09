import { describe, expect, it } from "vitest";
import { placeHandshape, handshapeFor } from "./handshapes";
import { faceOf, liftHand, MEDIAN_HAND, norm, solveElbow, sub, wristDepth, type V3 } from "./pose3d";
import { restFrame, spellFrame } from "./avatar";
import { SPEC } from "./preprocess";

// A flat open right hand, palm to the viewer, fingers up, in library coordinates (y down).
const H = MEDIAN_HAND;
const flat = (): number[][] => {
  const pts: number[][] = [[0, 0], [0.24 * H, -0.22 * H]];
  let t = pts[1];
  for (const l of [0.32, 0.24, 0.2]) pts.push((t = [t[0] + 0.45 * l * H, t[1] - 0.893 * l * H]));
  for (const [x, lens] of [[0.3, [0.36, 0.22, 0.15]], [0.08, [0.42, 0.25, 0.17]], [-0.13, [0.38, 0.23, 0.15]], [-0.32, [0.27, 0.17, 0.13]]] as const) {
    let y = -H * (x === 0.08 ? 1 : 0.95);
    pts.push([x * H, y]);
    for (const l of lens) { y -= l * H; pts.push([x * H, y]); }
  }
  return pts;
};

describe("liftHand", () => {
  it("keeps a flat hand flat, in world orientation", () => {
    const pts = liftHand(flat(), 1);
    expect(pts[12][1]).toBeGreaterThan(0); // fingertips up
    for (const p of pts) expect(Math.abs(p[2])).toBeLessThan(0.1 * H);
  });

  it("gives a finger that looks short its real length, curled towards the palm", () => {
    const f = flat();
    // Index finger pulled down to half its length on screen.
    for (const k of [6, 7, 8]) f[k] = [f[k][0], f[5][1] + (f[k][1] - f[5][1]) * 0.4];
    const pts = liftHand(f, 1);
    const bone = norm(sub(pts[6], pts[5]));
    expect(bone).toBeCloseTo(0.36 * H, 2);
    expect(pts[8][2]).toBeGreaterThan(0.1 * H); // palm faces the viewer, so the curl comes forward
  });

  it("passes fingerspelled hands through with their own depth", () => {
    const hand = placeHandshape(handshapeFor("C")!, [0, 0], 0.3, 1, 0.5);
    const pts = liftHand(hand, 1);
    hand.forEach((p, i) => [p[0] - hand[0][0], hand[0][1] - p[1], p[2] ?? 0].forEach((v, k) => expect(pts[i][k]).toBeCloseTo(v, 9)));
  });
});

describe("solveElbow", () => {
  it("keeps both bone lengths and bends towards the pole", () => {
    const s: V3 = [0, 0, 0], w: V3 = [10, -30, 25];
    const { elbow, wrist } = solveElbow(s, w, 28, 27, [-20, -40, 0]);
    expect(norm(sub(elbow, s))).toBeCloseTo(28, 5);
    expect(norm(sub(wrist, elbow))).toBeCloseTo(27, 5);
    expect(elbow[0]).toBeLessThan(5);
  });

  it("pulls an out-of-reach wrist back along the same line", () => {
    const { wrist } = solveElbow([0, 0, 0], [100, 0, 0], 28, 27, [0, -1, 0]);
    expect(wrist[0]).toBeCloseTo(55 * 0.999, 3);
  });
});

describe("face and depth", () => {
  it("reads a neutral face as neutral", () => {
    const f = faceOf(restFrame(0, false));
    expect(Math.abs(f.roll)).toBeLessThan(0.05);
    expect(Math.abs(f.brows)).toBeLessThan(0.3);
    expect(f.mouth).toBe(0);
  });

  it("raises the brows when they move up", () => {
    const fr = restFrame(0, false);
    for (const i of [...SPEC.groups.left_brow, ...SPEC.groups.right_brow]) fr[i] = [fr[i][0], fr[i][1] - 0.04];
    expect(faceOf(fr).brows).toBeGreaterThan(0.9);
  });

  it("keeps wrists in front of the body everywhere", () => {
    for (const y of [-0.6, -0.2, 0, 0.5, 1, 1.4]) expect(wristDepth(y)).toBeGreaterThan(0.25);
    expect(wristDepth(0.3)).toBeGreaterThan(wristDepth(1.2));
  });

  it("fingerspelling frames carry a hand with depth", () => {
    const f = spellFrame("A");
    expect(SPEC.groups.right_hand.some((i) => Math.abs(f[i][2] ?? 0) > 0)).toBe(true);
  });
});
