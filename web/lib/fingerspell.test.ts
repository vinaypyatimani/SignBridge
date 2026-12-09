import { describe, expect, it } from "vitest";
import { SpellDetector } from "./fingerspell";
import { N_HOLISTIC, SPEC } from "./preprocess";

const POSE = SPEC.layout.pose, HAND = SPEC.layout.right_hand;

/** A frame with shoulders 0.25 apart and the right hand at `wrist`, fingers curled by `curl` (0..1). */
function frame(wrist: [number, number] | null, curl = 0): Float32Array {
  const f = new Float32Array(N_HOLISTIC * 3).fill(NaN);
  const set = (i: number, x: number, y: number) => { f[i * 3] = x; f[i * 3 + 1] = y; f[i * 3 + 2] = 0; };
  set(POSE + 11, 0.625, 0.6);
  set(POSE + 12, 0.375, 0.6);
  if (!wrist) return f;
  const [wx, wy] = wrist, size = 0.06;
  for (let k = 0; k < 21; k++) set(HAND + k, wx, wy - size * 0.5); // everything near the palm
  set(HAND, wx, wy);
  set(HAND + 9, wx, wy - size);
  [4, 8, 12, 16, 20].forEach((tip, j) => set(HAND + tip, wx + (j - 2) * 0.012, wy - size * (1.8 - 1.2 * curl * ((j + 1) % 2 ? 1 : 0.4))));
  return f;
}

function feed(d: SpellDetector, frames: Float32Array[]) {
  const runs = [];
  for (const f of frames) {
    const raised = Number.isFinite(f[HAND * 3]);
    const r = d.push(f, raised);
    if (r.ended) runs.push(r.spelled);
  }
  return runs;
}

describe("fingerspelling detector", () => {
  it("reads a still hand with changing handshapes as fingerspelling", () => {
    const d = new SpellDetector();
    const word = Array.from({ length: 40 }, (_, i) => frame([0.35 + 0.002 * Math.sin(i), 0.45], Math.floor(i / 6) % 2));
    const runs = feed(d, [...word, ...Array.from({ length: 10 }, () => frame(null))]);
    expect(runs.length).toBe(1);
    expect(runs[0]).not.toBeNull();
    expect(runs[0]!.frames.length).toBe(40);
  });

  it("does not take a moving sign for fingerspelling", () => {
    const d = new SpellDetector();
    const sign = Array.from({ length: 40 }, (_, i) => frame([0.3 + 0.03 * i, 0.5 - 0.004 * i], i % 2));
    const runs = feed(d, [...sign, ...Array.from({ length: 10 }, () => frame(null))]);
    expect(runs.every((r) => r === null)).toBe(true);
  });

  it("does not take a held handshape without finger changes for fingerspelling", () => {
    const d = new SpellDetector();
    const hold = Array.from({ length: 40 }, () => frame([0.35, 0.45], 1));
    const runs = feed(d, [...hold, ...Array.from({ length: 10 }, () => frame(null))]);
    expect(runs.length).toBe(1);
    expect(runs[0]).toBeNull();
  });

  it("bridges a brief tracking loss inside a word", () => {
    const d = new SpellDetector();
    const part = (n: number, o: number) => Array.from({ length: n }, (_, i) => frame([0.35, 0.45], Math.floor((i + o) / 5) % 2));
    const runs = feed(d, [...part(20, 0), frame(null), frame(null), ...part(20, 3), ...Array.from({ length: 10 }, () => frame(null))]);
    expect(runs.length).toBe(1);
    expect(runs[0]!.frames.length).toBe(42);
  });
});
