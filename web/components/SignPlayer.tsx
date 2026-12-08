"use client";
// Plays a sign sequence from the library on the 2D avatar in lib/avatar.ts (the planned
// Three.js avatar can replace it using the same frames). Frames are normalized: shoulders
// centred at (0, 0), shoulder width 1. The avatar glides into each sign, rests between
// sequences, and breathes and blinks unless the viewer prefers reduced motion.
import { useEffect, useRef, useState } from "react";
import type { SequenceItem, SignSequence } from "@/lib/api";
import {
  blend, complete, drawAvatar, drawBadge, readPalette, restFrame, sample, smooth, spellFrame, type Frame,
} from "@/lib/avatar";
import { ReplayIcon } from "./icons";

const EASE_MS = 220;    // glide from the previous pose into each sign or letter
const SETTLE_MS = 450;  // glide back to rest after the last sign
const BLINK_EVERY_MS = 4300, BLINK_MS = 130;

type Step = { label: string; frames?: Frame[]; letter?: string; text?: string; ms: number };

function steps(items: SequenceItem[], fps: number): Step[] {
  const prepared = (frames: number[][][]) => smooth(frames.map(complete));
  const out: Step[] = [];
  for (const it of items) {
    if (it.type === "sign") out.push({ label: it.gloss, frames: prepared(it.frames), ms: (it.frames.length / fps) * 1000 });
    else if (it.type === "spell")
      for (const l of it.letters)
        out.push(l.frames ? { label: l.letter, frames: prepared(l.frames), ms: (l.frames.length / fps) * 1000 }
                          : { label: l.letter, letter: l.letter, ms: 650 });
    else out.push({ label: it.text, text: it.text, ms: 1400 });
  }
  return out;
}

const ease = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

export default function SignPlayer({ sequence, speed, emptyText }: { sequence: SignSequence | null; speed: number; emptyText: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const shown = useRef<Frame | null>(null); // last pose drawn, so a new sequence starts from where the avatar is
  const [label, setLabel] = useState("");
  const [replay, setReplay] = useState(0);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const ctx = c.getContext("2d")!;
    const motion = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const pal = readPalette(c);
    const fps = (sequence?.fps ?? 20) * speed;
    const plan = sequence ? steps(sequence.items, fps) : [];
    let i = 0, stepStart = performance.now(), raf = 0, shownLabel = "";
    let from = shown.current ?? restFrame(stepStart, motion);
    const tick = (now: number) => {
      let pose: Frame;
      let badge: Step | null = null;
      if (i < plan.length) {
        const step = plan[i];
        const elapsed = Math.max(0, now - stepStart);
        const target = step.frames ? sample(step.frames, (elapsed / 1000) * fps)
          : step.letter ? spellFrame(0.03 * Math.sin(Math.min(1, elapsed / 220) * Math.PI)) // small lift marks each letter
          : restFrame(now, motion);
        pose = blend(from, target, ease(elapsed / EASE_MS));
        if (!step.frames) badge = step;
        if (step.label !== shownLabel) setLabel((shownLabel = step.label));
        if (elapsed >= step.ms) { from = pose; i++; stepStart = now; }
      } else {
        if (shownLabel) setLabel((shownLabel = ""));
        pose = blend(from, restFrame(now, motion), ease((now - stepStart) / SETTLE_MS));
      }
      shown.current = pose;
      ctx.clearRect(0, 0, c.width, c.height);
      drawAvatar(ctx, pose, c.width, c.height, pal, motion && now % BLINK_EVERY_MS < BLINK_MS);
      if (badge) drawBadge(ctx, badge, c.width, c.height, pal);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [sequence, speed, replay]);

  return (
    <figure className="player">
      <canvas ref={canvas} width={640} height={480} aria-label={sequence ? `Signing: ${sequence.glosses.join(" ")}` : emptyText} />
      <figcaption>
        {sequence ? (
          <>
            <span className="player-words">
              <span className="player-gloss">{label || sequence.glosses.join(" ")}</span>
              <span className="player-text">{sequence.text}</span>
            </span>
            <button className="icon-button" aria-label="Replay" title="Replay" onClick={() => setReplay((r) => r + 1)}>
              <ReplayIcon />
            </button>
          </>
        ) : <span className="player-text muted">{emptyText}</span>}
      </figcaption>
    </figure>
  );
}
