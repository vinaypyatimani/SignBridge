// Tells fingerspelling apart from signs in the live stream, so one camera mode handles both.
//
// While fingerspelling, the hand stays in one place beside the shoulder and only the fingers
// change shape; signs move the whole hand. A "run" collects frames while a raised hand keeps
// its wrist nearly still. When the hand moves away or drops, the run counts as fingerspelling
// if it lasted long enough and the fingers kept changing shape. Thresholds are in shoulder
// widths (wrist) and hand sizes (fingers) per frame at ~30 fps, and are tunable.
import { FS_MAX_FRAMES, SPEC, type HolisticFrame } from "./preprocess";

export const SPELL = {
  stillWrist: 0.045,   // wrist speed below which the hand counts as held in place
  breakWrist: 0.1,     // wrist speed that ends a run at once (the hand moved to sign)
  maxGap: 6,           // frames without a still raised hand tolerated inside a run
  minFrames: 18,       // ~0.6 s: shorter runs are holds within a sign
  minFingerMotion: 0.035, // mean fingertip change per frame (hand sizes): handshapes keep changing
};

const POSE = SPEC.layout.pose;
const HANDS = [SPEC.layout.left_hand, SPEC.layout.right_hand];
const SHOULDERS = [POSE + 11, POSE + 12];
const TIPS = [4, 8, 12, 16, 20];

type HandPose = { wrist: [number, number]; tips: [number, number][] };

function point(f: HolisticFrame, i: number): [number, number] { return [f[i * 3], f[i * 3 + 1]]; }

/** The raised hand used for spelling: of the visible hands, the higher one. Tips are relative to the wrist, in hand sizes. */
function spellingHand(f: HolisticFrame): HandPose | null {
  let best: HandPose | null = null, bestY = Infinity;
  for (const off of HANDS) {
    const wrist = point(f, off);
    if (!Number.isFinite(wrist[0])) continue;
    const mcp = point(f, off + 9);
    const size = Math.hypot(mcp[0] - wrist[0], mcp[1] - wrist[1]) || 1e-3;
    if (wrist[1] < bestY) {
      bestY = wrist[1];
      best = { wrist, tips: TIPS.map((k) => { const p = point(f, off + k); return [(p[0] - wrist[0]) / size, (p[1] - wrist[1]) / size]; }) };
    }
  }
  return best;
}

function shoulderWidth(f: HolisticFrame): number {
  const [a, b] = SHOULDERS.map((i) => point(f, i));
  const w = Math.hypot(a[0] - b[0], a[1] - b[1]);
  return Number.isFinite(w) && w > 1e-3 ? w : 0.25;
}

export type SpellRun = { frames: HolisticFrame[]; fingerMotion: number };

export class SpellDetector {
  private run: HolisticFrame[] = [];
  private motion = 0;
  private gap = 0;
  private prev: HandPose | null = null;

  constructor(private config = SPELL) {}

  /** True while frames are being collected that may turn out to be fingerspelling. */
  get collecting() { return this.run.length >= 6; }

  /** True once the current run is long enough to count as fingerspelling if it ends now. */
  get spelling() { return this.run.length - this.gap >= this.config.minFrames; }

  /** Frames of the current run (to check whether a sign window overlaps it). */
  get current(): ReadonlySet<HolisticFrame> { return new Set(this.run); }

  /**
   * Feed one frame; `raised` says whether a hand is in signing space (from the segmenter's
   * hand state). Returns a finished run that looks like fingerspelling, or null.
   */
  push(f: HolisticFrame, raised: boolean): { ended: boolean; spelled: SpellRun | null } {
    const c = this.config;
    const hand = raised ? spellingHand(f) : null;
    let wristSpeed = Infinity, fingers = 0;
    if (hand && this.prev) {
      wristSpeed = Math.hypot(hand.wrist[0] - this.prev.wrist[0], hand.wrist[1] - this.prev.wrist[1]) / shoulderWidth(f);
      fingers = hand.tips.reduce((s, t, k) => s + Math.hypot(t[0] - this.prev!.tips[k][0], t[1] - this.prev!.tips[k][1]), 0) / TIPS.length;
    }
    const first = hand !== null && this.prev === null;
    this.prev = hand;

    const still = hand !== null && (first || wristSpeed < c.stillWrist);
    if (still) {
      this.run.push(f);
      if (Number.isFinite(fingers)) this.motion += fingers;
      this.gap = 0;
      return this.run.length >= FS_MAX_FRAMES ? this.finish() : { ended: false, spelled: null };
    }
    if (!this.run.length) return { ended: false, spelled: null };
    // A small shift between letters or a brief tracking loss: keep the frame (training clips
    // keep every frame) unless the hand clearly moved away or the gap grew too long.
    const moved = hand !== null && wristSpeed >= c.breakWrist;
    if (!moved && this.gap < c.maxGap) {
      this.run.push(f);
      this.gap++;
      return { ended: false, spelled: null };
    }
    return this.finish();
  }

  private finish(): { ended: boolean; spelled: SpellRun | null } {
    // Gap frames at the end are not part of the word.
    const frames = this.run.slice(0, this.run.length - this.gap);
    const fingerMotion = this.motion / Math.max(1, frames.length);
    this.run = [];
    this.motion = 0;
    this.gap = 0;
    const ok = frames.length >= this.config.minFrames && fingerMotion >= this.config.minFingerMotion;
    return { ended: true, spelled: ok ? { frames, fingerMotion } : null };
  }

  reset() {
    this.run = [];
    this.motion = this.gap = 0;
    this.prev = null;
  }
}
