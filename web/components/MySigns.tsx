"use client";
// "My signs": add a sign by recording it three times, or link words to a sign the library
// already has. Everything is stored in this browser (see lib/customSigns.ts).
import { useState } from "react";
import type { SignLang } from "@/lib/api";
import { cleanGloss, handsOnly, medianMovement, saveSigns, spreadOf, TAKES_NEEDED,
  type CustomSign, type Movement } from "@/lib/customSigns";
import type { Strings } from "@/lib/i18n";
import { CloseIcon } from "./icons";

type Props = {
  t: Strings;
  signLang: SignLang;
  signs: CustomSign[];
  onSigns: (signs: CustomSign[]) => void;
  /** Takes recorded so far; null when not recording. */
  takes: Movement[] | null;
  onTakes: (takes: Movement[] | null) => void;
  cameraOn: boolean;
  onPreview: (sign: CustomSign) => void;
  onClose: () => void;
};

export default function MySigns({ t, signLang, signs, onSigns, takes, onTakes, cameraOn, onPreview, onClose }: Props) {
  const [gloss, setGloss] = useState("");
  const [words, setWords] = useState("");
  const [error, setError] = useState<string | null>(null);
  const done = !!takes && takes.length >= TAKES_NEEDED;
  const recording = !!takes && !done;

  function save() {
    const g = cleanGloss(gloss);
    if (!g) return setError(t.needGloss);
    if (!done && !words.trim()) return setError(t.needTakes);
    const hands = done ? takes!.map(handsOnly) : [];
    const entry: CustomSign = {
      gloss: g, words: words.trim(), takes: hands,
      reference: done ? medianMovement(takes!) : null,
      spread: done ? spreadOf(hands) : 0,
    };
    const next = [...signs.filter((s) => s.gloss !== g), entry].sort((a, b) => a.gloss.localeCompare(b.gloss));
    try {
      saveSigns(signLang, next);
    } catch {
      return setError(t.storageFull);
    }
    onSigns(next);
    onTakes(null);
    setGloss("");
    setWords("");
    setError(null);
  }

  function remove(g: string) {
    const next = signs.filter((s) => s.gloss !== g);
    saveSigns(signLang, next);
    onSigns(next);
  }

  return (
    <section className="my-signs" aria-label={t.mySigns}>
      <div className="my-signs-head">
        <h3>{t.mySigns}</h3>
        <button className="icon-button" aria-label={t.close} title={t.close} onClick={() => { onTakes(null); onClose(); }}>
          <CloseIcon />
        </button>
      </div>
      <p className="muted small">{t.mySignsNote}</p>

      <form className="my-signs-form" onSubmit={(e) => { e.preventDefault(); save(); }}>
        <label className="field">
          <span>{t.glossLabel}</span>
          <input value={gloss} placeholder={t.glossHint} autoCapitalize="characters" spellCheck={false}
            onChange={(e) => setGloss(e.target.value.toUpperCase())} />
        </label>
        <label className="field">
          <span>{t.wordsLabel}</span>
          <input value={words} placeholder={t.wordsHint} onChange={(e) => setWords(e.target.value)} />
        </label>

        <div className="recorder" aria-live="polite">
          {recording ? (
            <>
              <span className="takes" aria-hidden>
                {Array.from({ length: TAKES_NEEDED }, (_, i) => <span key={i} className={i < takes!.length ? "on" : ""} />)}
              </span>
              <span className="recorder-text">
                {t.takeOf.replace("{n}", String(takes!.length + 1)).replace("{total}", String(TAKES_NEEDED))}
              </span>
              <button type="button" className="link" onClick={() => onTakes(null)}>{t.cancel}</button>
            </>
          ) : (
            <>
              {done && <span className="tag ok">{t.recorded}</span>}
              <button type="button" className="button small" disabled={!cameraOn} onClick={() => { setError(null); onTakes([]); }}>
                {done ? t.reRecord : t.record}
              </button>
              {!cameraOn && <span className="muted small">{t.cameraFirst}</span>}
            </>
          )}
        </div>

        {error && <p className="form-error" role="alert">{error}</p>}
        <div className="my-signs-actions">
          <button type="submit" className="button primary small" disabled={recording}>{t.save}</button>
        </div>
      </form>

      {signs.length === 0 ? <p className="muted small">{t.noSignsYet}</p> : (
        <ul className="my-signs-list">
          {signs.map((s) => (
            <li key={s.gloss}>
              <span className="gloss">{s.gloss}</span>
              <span className="my-sign-words">{s.words}</span>
              <span className={`tag ${s.reference ? "ok" : ""}`}>{s.reference ? t.recorded : t.wordsOnly}</span>
              {s.reference && <button className="link" onClick={() => onPreview(s)}>{t.preview}</button>}
              <button className="icon-button" aria-label={`${t.remove} ${s.gloss}`} title={t.remove} onClick={() => remove(s.gloss)}>
                <CloseIcon />
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
