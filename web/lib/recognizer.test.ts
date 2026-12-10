import { describe, expect, it } from "vitest";
import { restrict, type Candidate } from "./recognizer";

const all: Candidate[] = [["AIRPLANE", 0.5], ["SICK", 0.3], ["WATER", 0.1], ["ALLIGATOR", 0.1]];

describe("restrict to a setting's vocabulary", () => {
  it("keeps only the setting's signs and rescales them", () => {
    const out = restrict(all, new Set(["SICK", "WATER", "DOCTOR"]));
    expect(out.map(([g]) => g)).toEqual(["SICK", "WATER"]);
    expect(out[0][1]).toBeCloseTo(0.75);
    expect(out[1][1]).toBeCloseTo(0.25);
  });

  it("matches regardless of case", () => {
    expect(restrict([["sick", 1]], new Set(["SICK"]))).toEqual([["sick", 1]]);
  });

  it("keeps everything without a vocabulary or when nothing overlaps", () => {
    expect(restrict(all, null)).toBe(all);
    expect(restrict(all, new Set())).toBe(all);
    expect(restrict(all, new Set(["DOCTOR"]))).toBe(all);
  });
});
