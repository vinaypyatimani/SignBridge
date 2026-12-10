import { describe, expect, it } from "vitest";
import { cleanGloss, dtw, handsOnly, matchCustom, medianMovement, mergeCandidates, spreadOf, toMovement,
  type CustomSign } from "./customSigns";
import { N_HOLISTIC, N_POINTS, SPEC, type HolisticFrame } from "./preprocess";

/** A synthetic signer: shoulders fixed, the right hand traced along `path(t)`. */
function clip(path: (t: number) => [number, number], n = 40, jitter = 0): HolisticFrame[] {
  return Array.from({ length: n }, (_, i) => {
    const f = new Float32Array(N_HOLISTIC * 3).fill(NaN);
    const set = (k: number, x: number, y: number) => { f[k * 3] = x; f[k * 3 + 1] = y; f[k * 3 + 2] = 0; };
    set(SPEC.layout.pose + 11, 0.6, 0.6); // left shoulder (image right)
    set(SPEC.layout.pose + 12, 0.4, 0.6);
    const [x, y] = path(i / (n - 1));
    const j = jitter * Math.sin(i * 1.7);
    for (let p = 0; p < 21; p++) set(SPEC.layout.right_hand + p, x + j + 0.01 * (p % 5), y + 0.01 * Math.floor(p / 5));
    return f;
  });
}

const circle = (t: number): [number, number] => [0.45 + 0.08 * Math.cos(6.28 * t), 0.45 + 0.08 * Math.sin(6.28 * t)];
const swipe = (t: number): [number, number] => [0.3 + 0.3 * t, 0.7 - 0.1 * t];

function teach(gloss: string, path: (t: number) => [number, number]): CustomSign {
  const takes = [0, 0.004, 0.008].map((j, i) => toMovement(clip(path, 36 + 4 * i, j))!);
  const hands = takes.map(handsOnly);
  return { gloss, words: gloss.toLowerCase(), takes: hands, reference: medianMovement(takes), spread: spreadOf(hands) };
}

describe("my signs", () => {
  it("turns a clip into a 32-frame movement in the sign library layout", () => {
    const m = toMovement(clip(circle))!;
    expect(m).toHaveLength(32);
    expect(m[0]).toHaveLength(N_POINTS);
    expect(m.flat(2).every(Number.isFinite)).toBe(true);
    expect(toMovement(clip(circle).map((f) => f.fill(NaN)))).toBeNull();
  });

  it("measures the same movement as close and a different one as far", () => {
    const a = handsOnly(toMovement(clip(circle))!);
    expect(dtw(a, a)).toBe(0);
    expect(dtw(a, handsOnly(toMovement(clip(circle, 50, 0.005))!))).toBeLessThan(0.1);
    expect(dtw(a, handsOnly(toMovement(clip(swipe))!))).toBeGreaterThan(0.3);
  });

  it("recognizes a recorded sign and not an unrelated movement", () => {
    const signs = [teach("CIRCLE", circle), teach("SWIPE", swipe)];
    const got = matchCustom(clip(circle, 44, 0.006), signs);
    expect(got[0][0]).toBe("CIRCLE");
    expect(got.find(([g]) => g === "SWIPE")).toBeUndefined();
    const wave = (t: number): [number, number] => [0.5 + 0.1 * Math.sin(18 * t), 0.3];
    expect(matchCustom(clip(wave), signs)).toEqual([]);
  });

  it("puts a clear personal match ahead of the model", () => {
    const merged = mergeCandidates([["HOT", 0.8], ["SICK", 0.2]], [["PAIN", 0.9]]);
    expect(merged[0]).toEqual(["PAIN", 0.9]);
    expect(merged[1][0]).toBe("HOT");
    expect(merged[1][1]).toBeCloseTo(0.08);
    expect(mergeCandidates([["HOT", 1]], [])).toEqual([["HOT", 1]]);
  });

  it("cleans sign names into glosses", () => {
    expect(cleanGloss(" blood pressure! ")).toBe("BLOOD-PRESSURE");
    expect(cleanGloss("schmerz")).toBe("SCHMERZ");
  });
});
