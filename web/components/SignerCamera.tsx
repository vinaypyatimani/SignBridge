"use client";
// Camera -> MediaPipe Holistic -> segmenter -> in-browser recognizer.
// Video never leaves this component: only candidate glosses are passed up.
import { useEffect, useRef, useState } from "react";
import type { HolisticLandmarker } from "@mediapipe/tasks-vision";
import { BackgroundBlur } from "@/lib/backgroundBlur";
import { matchCustom, mergeCandidates, type CustomSign } from "@/lib/customSigns";
import { createHolistic, detect } from "@/lib/holistic";
import { SpellDetector } from "@/lib/fingerspell";
import { SPEC, type HolisticFrame } from "@/lib/preprocess";
import { Recognizer, type Candidate } from "@/lib/recognizer";
import { handState, Segmenter } from "@/lib/segmenter";
import type { SignLang } from "@/lib/api";
import type { Strings } from "@/lib/i18n";
import { CameraIcon } from "./icons";

type Props = {
  signLang: SignLang;
  leftHanded: boolean;
  /** Blur the room behind the signer in the preview (recognition still sees the original). */
  blurBackground: boolean;
  /** When set (a setting such as Medical appointment), only these signs can be predicted. */
  vocabulary?: ReadonlySet<string> | null;
  /** The signer's own recorded signs, matched alongside the model. */
  mySigns: CustomSign[];
  /** While set, each sign window is handed here (recording a new sign) instead of recognized. */
  onTake?: ((frames: HolisticFrame[]) => void) | null;
  onCameraOn?: (on: boolean) => void;
  t: Strings;
  onSign: (candidates: Candidate[]) => void;
  onSpelled: (word: string) => void;
  onUtteranceEnd: () => void;
  /** The latest caption of what the signer said, shown over the video for both people. */
  caption?: { id: number; text: string } | null;
};

const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

// A spelled word must have at least two letters read with this mean confidence; otherwise the
// same stretch is treated as signs.
const SPELL_MIN_CONFIDENCE = 0.45;
// A sign window joins the sentence only when its best guess reaches this probability.
const MIN_SIGN_CONFIDENCE = 0.35;

const overlap = (frames: HolisticFrame[], set: ReadonlySet<HolisticFrame>) =>
  frames.reduce((n, f) => n + (set.has(f) ? 1 : 0), 0) / Math.max(1, frames.length);

export default function SignerCamera({ signLang, leftHanded, blurBackground, vocabulary, mySigns, onTake, onCameraOn,
  t, onSign, onSpelled, onUtteranceEnd, caption }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const preview = useRef<HTMLCanvasElement>(null);
  const blur = useRef<BackgroundBlur | null>(null);
  const blurOn = useRef(blurBackground);
  blurOn.current = blurBackground;
  const [on, setOn] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [live, setLive] = useState<Candidate[]>([]);
  const [spelledNow, setSpelledNow] = useState<string | null>(null);
  const [signing, setSigning] = useState(false);
  const [spellingNow, setSpellingNow] = useState(false);
  const [canSpell, setCanSpell] = useState(true);
  const landmarker = useRef<HolisticLandmarker | null>(null);
  const recognizer = useRef<Recognizer | null>(null);
  const segmenter = useRef(new Segmenter());
  const speller = useRef(new SpellDetector());
  // Sign windows cut while a possible fingerspelling run was going on wait for its verdict.
  const held = useRef<HolisticFrame[][]>([]);
  const lastSpelled = useRef<ReadonlySet<HolisticFrame>>(new Set());
  // Keep the latest props in refs so the frame loop never restarts.
  const latest = useRef({ leftHanded, vocabulary, mySigns, onTake, onSign, onSpelled, onUtteranceEnd });
  latest.current = { leftHanded, vocabulary, mySigns, onTake, onSign, onSpelled, onUtteranceEnd };
  useEffect(() => { onCameraOn?.(on); }, [on, onCameraOn]);
  const [ready, setReady] = useState<Recognizer | null>(null);
  const focused = ready && vocabulary?.size ? ready.known(vocabulary) : 0;

  useEffect(() => {
    let cancelled = false;
    recognizer.current = null;
    Recognizer.load(signLang)
      .then((r) => {
        if (cancelled) return;
        recognizer.current = r;
        setReady(r);
        setCanSpell(r.canSpell);
        setStatus(r.canSign ? null : t.noModel);
      })
      .catch((e) => !cancelled && setStatus(`Recognition model failed to load: ${e instanceof Error ? e.message : e}`));
    segmenter.current.reset();
    speller.current.reset();
    held.current = [];
    return () => { cancelled = true; };
  }, [signLang, t.noModel]);

  async function start() {
    setStatus(t.loading);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: "user" }, audio: false });
      video.current!.srcObject = stream;
      await video.current!.play();
      landmarker.current ??= await createHolistic();
      setOn(true);
      setStatus((s) => (s === t.loading ? null : s));
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    if (!on) return;
    let raf = 0;
    let lastTs = -1;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const v = video.current, lm = landmarker.current;
      if (!v || !lm || v.readyState < 2) return;
      const ts = performance.now();
      if (ts - lastTs < 30) return; // ~30 fps, matching the training data
      lastTs = ts;
      const result = detect(lm, v, ts, blurOn.current);
      if (blurOn.current && preview.current) {
        blur.current ??= new BackgroundBlur();
        blur.current.paint(preview.current, v, result?.mask);
      }
      if (!result) return;
      draw(result.frame);
      handle(result.frame);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [on]);

  function classify(frames: HolisticFrame[]) {
    const { leftHanded, vocabulary, mySigns, onTake, onSign } = latest.current;
    if (onTake) { onTake(frames); return; } // recording a personal sign
    const rec = recognizer.current;
    const mine = matchCustom(frames, mySigns); // personal signs are never filtered by the setting
    const model = rec?.canSign ? rec.classify(frames, leftHanded, 5, vocabulary) : Promise.resolve([]);
    model.then((m) => {
      const c = mergeCandidates(m, mine);
      setLive(c);
      setSpelledNow(null);
      // Guesses shown, but only a confident one joins the sentence: a stray movement (scratching,
      // reaching for the mouse) otherwise becomes a sign the language model writes a sentence from.
      if (c.length && c[0][1] >= MIN_SIGN_CONFIDENCE) onSign(c);
    });
  }

  // One mode for both: a stretch where the hand holds still and only the fingers change is read
  // as fingerspelling; everything else goes to the sign model.
  function handle(frame: HolisticFrame) {
    const { leftHanded, onSpelled, onUtteranceEnd } = latest.current;
    const rec = recognizer.current;
    if (rec?.canSpell && !latest.current.onTake) { // while recording, every movement is the new sign
      const { ended, spelled } = speller.current.push(frame, handState(frame, null).active);
      if (ended) {
        const waiting = held.current.splice(0);
        if (spelled) {
          lastSpelled.current = new Set(spelled.frames);
          rec.spell(spelled.frames, leftHanded).then(({ word, confidence }) => {
            if (word.length >= 2 && confidence >= SPELL_MIN_CONFIDENCE) {
              setSpelledNow(word);
              setLive([]);
              onSpelled(word);
            } else waiting.forEach(classify);
          });
        } else waiting.forEach(classify);
      }
      setSpellingNow(speller.current.spelling);
    }
    for (const ev of segmenter.current.push(frame)) {
      if (ev.kind === "utterance_end") onUtteranceEnd();
      else if (overlap(ev.frames, lastSpelled.current) > 0.5) continue; // part of a word already spelled
      else if (speller.current.collecting && overlap(ev.frames, speller.current.current) > 0.5) held.current.push(ev.frames);
      else classify(ev.frames);
    }
    setSigning(segmenter.current.signing || speller.current.collecting);
  }

  function draw(frame: HolisticFrame) {
    const c = canvas.current, v = video.current;
    if (!c || !v) return;
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    const color = getComputedStyle(c).getPropertyValue("--signal").trim() || "#ff5a1f";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 3;
    for (const off of [SPEC.layout.left_hand, SPEC.layout.right_hand]) {
      if (!Number.isFinite(frame[off * 3])) continue;
      const p = (i: number) => [frame[(off + i) * 3] * c.width, frame[(off + i) * 3 + 1] * c.height];
      ctx.beginPath();
      for (const [a, b] of HAND_EDGES) { const [ax, ay] = p(a), [bx, by] = p(b); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); }
      ctx.stroke();
    }
  }

  return (
    <div className="camera">
      <div className={`camera-frame ${signing ? "is-signing" : ""} ${on ? "is-on" : ""} ${onTake ? "is-recording" : ""}`}>
        <video ref={video} playsInline muted className={`mirrored ${blurBackground ? "is-hidden" : ""}`} />
        {blurBackground && <canvas ref={preview} className="mirrored" aria-hidden />}
        <canvas ref={canvas} className="mirrored overlay" aria-hidden />
        {on && <span className="live-pill" aria-hidden><span className="live-dot" />{onTake ? t.recordingPill : spellingNow ? t.spellMode : t.signMode}</span>}
        {!on && (
          <div className="camera-empty">
            <span className="camera-empty-icon"><CameraIcon /></span>
            <p>{t.cameraOff}</p>
            <button className="button primary" onClick={start}>{t.startCamera}</button>
            <p className="camera-hint">{t.frameHint}</p>
          </div>
        )}
        {spelledNow && (
          <ol className="candidates" aria-label="Last fingerspelled word">
            <li><span className="gloss">{spelledNow.toUpperCase()}</span><span className="prob">{t.spellMode}</span></li>
          </ol>
        )}
        {live.length > 0 && !spelledNow && (
          <ol className="candidates" aria-label="Top guesses for the last sign">
            {live.map(([g, p]) => (
              <li key={g}><span className="gloss">{g}</span><span className="prob">{Math.round(p * 100)}%</span></li>
            ))}
          </ol>
        )}
      </div>
      {caption && (
        <p className="cam-caption" aria-live="polite">
          <span key={caption.id} className="caption-text">{caption.text}</span>
        </p>
      )}
      {status && <p className="status" role="status">{status}</p>}
      {on && !canSpell && <p className="status muted" role="status">{t.noSpellModel}</p>}
      {focused > 0 && <p className="status muted">{t.focusedVocab.replace("{n}", String(focused))}</p>}
    </div>
  );
}
