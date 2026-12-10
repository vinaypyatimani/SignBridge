import { describe, expect, it } from "vitest";
import { N_HOLISTIC, SPEC, type HolisticFrame } from "./preprocess";
import { Segmenter } from "./segmenter";

/** Shoulders in view, hips out of frame (sitting at a desk); right hand at (x, y). */
function frame(x: number, y: number): HolisticFrame {
  const f = new Float32Array(N_HOLISTIC * 3).fill(NaN);
  const set = (k: number, px: number, py: number) => { f[k * 3] = px; f[k * 3 + 1] = py; f[k * 3 + 2] = 0; };
  const P = SPEC.layout.pose;
  set(P + 11, 0.6, 0.5);
  set(P + 12, 0.4, 0.5);
  set(P + 16, x, y); // right wrist
  for (let i = 0; i < 21; i++) set(SPEC.layout.right_hand + i, x, y - 0.01 * i);
  return f;
}

const signs = (seg: Segmenter, frames: HolisticFrame[]) =>
  frames.flatMap((f) => seg.push(f)).filter((e) => e.kind === "sign");

describe("segmenter", () => {
  it("ignores hands that only rest in view", () => {
    const still = Array.from({ length: 200 }, () => frame(0.5, 0.75));
    expect(signs(new Segmenter(), still)).toHaveLength(0);
  });

  it("still cuts a sign that moves", () => {
    const moving = Array.from({ length: 40 }, (_, i) => frame(0.4 + 0.2 * Math.sin(i / 4), 0.55 + 0.05 * Math.cos(i / 3)));
    const rest = Array.from({ length: 20 }, () => frame(0.5, 0.99)); // hand drops out of signing space
    expect(signs(new Segmenter(), [...moving, ...rest]).length).toBeGreaterThan(0);
  });
});
