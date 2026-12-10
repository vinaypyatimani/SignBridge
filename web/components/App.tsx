"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Conversation, fetchModes, fetchModeVocabulary, type Caption, type ServerMessage, type SignLang,
  type SignSequence, type SpokenLang } from "@/lib/api";
import { BCP47, SIGN_NAMES, SIGN_TO_WRITTEN, SPOKEN_NAMES, strings } from "@/lib/i18n";
import type { Candidate } from "@/lib/recognizer";
import { ArrowsIcon, CloseIcon, FlipIcon, SendIcon } from "./icons";
import { loadSigns, TAKES_NEEDED, toMovement, toServer, type CustomSign, type Movement } from "@/lib/customSigns";
import type { HolisticFrame } from "@/lib/preprocess";
import MySigns from "./MySigns";
import SignerCamera from "./SignerCamera";
import SignPlayer from "./SignPlayer";

type Turn = { id: number; who: "signer" | "speaker"; text: string; detail?: string };

export default function App() {
  const [signLang, setSignLang] = useState<SignLang>("ase");
  const [spokenLang, setSpokenLang] = useState<SpokenLang>("en");
  const [mode, setMode] = useState<string>("");
  const [modes, setModes] = useState<{ id: string; title: Record<SpokenLang, string> }[]>([]);
  const [leftHanded, setLeftHanded] = useState(false);
  const [blurBackground, setBlurBackground] = useState(true);
  const [flipped, setFlipped] = useState(false);
  const [readAloud, setReadAloud] = useState(true);
  const [online, setOnline] = useState(false);
  const [pending, setPending] = useState<Candidate[][]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [confirm, setConfirm] = useState<Caption | null>(null);
  const [sequence, setSequence] = useState<SignSequence | null>(null);
  const [draft, setDraft] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [summary, setSummary] = useState<string | null>(null);
  // In a setting (e.g. Medical appointment) the recognizer only predicts signs its phrases use.
  const [vocabulary, setVocabulary] = useState<ReadonlySet<string> | null>(null);
  // "My signs": the signer's personal dictionary, kept in this browser.
  const [mySigns, setMySigns] = useState<CustomSign[]>([]);
  const [showMySigns, setShowMySigns] = useState(false);
  const [takes, setTakes] = useState<Movement[] | null>(null); // recording a new sign
  const [cameraOn, setCameraOn] = useState(false);
  useEffect(() => { setMySigns(loadSigns(signLang)); setTakes(null); }, [signLang]);
  const onTake = takes && takes.length < TAKES_NEEDED
    ? (frames: HolisticFrame[]) => {
        const m = toMovement(frames);
        if (m) setTakes((t) => (t && t.length < TAKES_NEEDED ? [...t, m] : t));
      }
    : null;

  useEffect(() => {
    if (!mode) { setVocabulary(null); return; }
    let cancelled = false;
    fetchModeVocabulary(mode, signLang)
      .then((v) => !cancelled && setVocabulary(v))
      .catch(() => !cancelled && setVocabulary(null));
    return () => { cancelled = true; };
  }, [mode, signLang]);

  const conv = useRef<Conversation | null>(null);
  const confirmBox = useRef<HTMLDivElement>(null);
  // Suggestions appear under the camera: bring them into view so they are never off screen.
  useEffect(() => { confirmBox.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [confirm]);
  const lastSent = useRef<Candidate[][]>([]);
  const settings = { signLang, spokenLang, mode: mode || null };
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  const tSigner = strings(SIGN_TO_WRITTEN[signLang]);
  const tSpeaker = strings(spokenLang);

  const addTurn = useCallback((who: Turn["who"], text: string, detail?: string) => {
    setTurns((ts) => [...ts, { id: Date.now() + Math.random(), who, text, detail }]);
  }, []);

  const readAloudRef = useRef(readAloud);
  readAloudRef.current = readAloud;
  const speak = useCallback((text: string) => {
    if (!readAloudRef.current || !("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = BCP47[settingsRef.current.spokenLang];
    speechSynthesis.speak(u);
  }, []);

  const onMessage = useCallback((m: ServerMessage) => {
    if (m.type === "caption") {
      if (m.confirm) { setConfirm(m); return; }
      setConfirm(null);
      addTurn("signer", m.text, m.glosses.join(" "));
      speak(m.text);
    } else if (m.type === "sign_sequence") {
      setSequence(m);
    } else {
      setNotice(m.message);
    }
  }, [addTurn, speak]);

  useEffect(() => {
    conv.current = new Conversation(onMessage, (s) => setOnline(s === "open"));
    fetchModes().then(setModes).catch(() => setModes([]));
    return () => conv.current?.close();
  }, [onMessage]);

  // The server uses the dictionary for both directions; it is re-sent on every reconnect.
  useEffect(() => { conv.current?.setDictionary(signLang, toServer(mySigns)); }, [mySigns, signLang, onMessage]);

  function previewSign(s: CustomSign) {
    if (!s.reference) return;
    setSequence({ type: "sign_sequence", text: s.words || s.gloss, simplified: s.words || s.gloss, glosses: [s.gloss],
      items: [{ type: "sign", gloss: s.gloss, frames: s.reference }], fps: 20, not_in_library: [] });
  }

  const flush = useCallback(() => {
    setPending((p) => {
      if (p.length) {
        lastSent.current = p;
        conv.current?.sendSigns(p, settingsRef.current);
      }
      return [];
    });
  }, []);

  function chooseOption(index: number, gloss: string) {
    const fixed = lastSent.current.map((c, i) => (i === index ? [[gloss, 1] as Candidate] : c));
    lastSent.current = fixed;
    conv.current?.sendSigns(fixed, settings);
  }

  function acceptAlternative(text: string) {
    setConfirm(null);
    addTurn("signer", text);
    speak(text);
  }

  function sendDraft() {
    const text = draft.trim();
    if (!text) return;
    addTurn("speaker", text);
    conv.current?.sendText(text, settings);
    setDraft("");
  }

  async function endConversation() {
    try {
      const r = await conv.current!.summary(SIGN_TO_WRITTEN[signLang]);
      setSummary(r.summary);
    } catch (e) {
      setNotice(e instanceof Error ? e.message : String(e));
    }
  }

  const lastSignerTurn = [...turns].reverse().find((t) => t.who === "signer");

  return (
    <div className="app">
      <header className="top">
        <h1 className="brand"><span className="brand-mark" aria-hidden />SignBridge</h1>

        <div className="pair">
          <label className="select">
            <span className="sr-only">Sign language</span>
            <select value={signLang} onChange={(e) => { setSignLang(e.target.value as SignLang); setPending([]); }}>
              {(Object.keys(SIGN_NAMES) as SignLang[]).map((l) => <option key={l} value={l}>{SIGN_NAMES[l]}</option>)}
            </select>
          </label>
          <span className="pair-arrows"><ArrowsIcon /></span>
          <label className="select">
            <span className="sr-only">Spoken language</span>
            <select value={spokenLang} onChange={(e) => setSpokenLang(e.target.value as SpokenLang)}>
              {(Object.keys(SPOKEN_NAMES) as SpokenLang[]).map((l) => <option key={l} value={l}>{SPOKEN_NAMES[l]}</option>)}
            </select>
          </label>
        </div>

        <div className="top-end">
          <span className={`conn ${online ? "ok" : ""}`} role="status" title={online ? "Connected" : tSpeaker.offline}>
            <span className="conn-dot" aria-hidden />
            <span className={online ? "sr-only" : "conn-text"}>{online ? "Connected" : tSpeaker.offline}</span>
          </span>
          <label className="select quiet">
            <span className="sr-only">Setting</span>
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="">General</option>
              {modes.map((m) => <option key={m.id} value={m.id}>{m.title[spokenLang] ?? m.id}</option>)}
            </select>
          </label>
        </div>
      </header>

      <main className="stage">
        <section className="panel signer" aria-label={tSigner.signer}>
          <div className="panel-head">
            <h2 className="role"><span className="role-dot" aria-hidden />{tSigner.signer}<span className="lang">{SIGN_NAMES[signLang]}</span></h2>
            <div className="tools">
              <label className="switch">
                <input type="checkbox" role="switch" checked={leftHanded} onChange={(e) => setLeftHanded(e.target.checked)} />
                <span>{tSigner.leftHanded}</span>
              </label>
              <label className="switch">
                <input type="checkbox" role="switch" checked={blurBackground} onChange={(e) => setBlurBackground(e.target.checked)} />
                <span>{tSigner.blurBackground}</span>
              </label>
              <button className="button small" aria-pressed={showMySigns} onClick={() => { setShowMySigns((v) => !v); setConfirm(null); }}>
                {showMySigns ? tSigner.mySigns : tSigner.addSign}{mySigns.length > 0 && ` (${mySigns.length})`}
              </button>
            </div>
          </div>

          {/* While adding signs: a portrait camera with the form beside it. */}
          <div className={`signer-body ${showMySigns ? "is-adding" : ""}`}>
            <SignerCamera signLang={signLang} leftHanded={leftHanded} blurBackground={blurBackground} vocabulary={vocabulary} t={tSigner}
              mySigns={mySigns} onTake={onTake} onCameraOn={setCameraOn}
              caption={showMySigns ? null : lastSignerTurn ? { id: lastSignerTurn.id, text: lastSignerTurn.text } : null}
              onSign={(c) => setPending((p) => [...p, c])}
              onSpelled={(w) => setPending((p) => [...p, [[`FS:${w}`, 1]]])}
              onUtteranceEnd={flush} />

            {showMySigns && (
              <MySigns t={tSigner} signLang={signLang} signs={mySigns} onSigns={setMySigns}
                takes={takes} onTakes={setTakes} cameraOn={cameraOn} onPreview={previewSign}
                onClose={() => setShowMySigns(false)} />
            )}
          </div>

          {pending.length > 0 && !showMySigns && (
            <div className="pending">
              <span className="eyebrow">{tSigner.youSigned}</span>
              <span className="gloss-line">{pending.map((c) => c[0][0]).join(" ")}</span>
              <button className="button primary small" onClick={flush}>{tSigner.send}</button>
            </div>
          )}

          {confirm?.confirm && !showMySigns && (
            <div ref={confirmBox} className="confirm" role="alertdialog" aria-label={tSigner.didYouMean}>
              <div className="confirm-head">
                <p className="eyebrow attention">{tSigner.didYouMean}</p>
                <button className="icon-button" aria-label={tSigner.close} title={tSigner.close}
                  onClick={() => setConfirm(null)}><CloseIcon /></button>
              </div>
              {confirm.confirm.uncertain_signs.map((u) => (
                <div key={u.index} className="confirm-row">
                  {u.options.map((g) => <button key={g} className="chip" onClick={() => chooseOption(u.index, g)}>{g}</button>)}
                </div>
              ))}
              {[confirm.text, ...confirm.confirm.alternatives].filter(Boolean).map((a) => (
                <button key={a} className="confirm-sentence" onClick={() => acceptAlternative(a)}>{a}</button>
              ))}
            </div>
          )}

        </section>

        <section className={`panel speaker ${flipped ? "flipped" : ""}`} aria-label={tSpeaker.speaker}>
          <div className="panel-head">
            <h2 className="role"><span className="role-dot" aria-hidden />{tSpeaker.speaker}<span className="lang">{SPOKEN_NAMES[spokenLang]}</span></h2>
            <div className="tools">
              <label className="switch">
                <input type="checkbox" role="switch" checked={readAloud} onChange={(e) => setReadAloud(e.target.checked)} />
                <span>{tSpeaker.readAloud}</span>
              </label>
              <button className="icon-button" aria-pressed={flipped} aria-label={tSpeaker.flip} title={tSpeaker.flip}
                onClick={() => setFlipped((f) => !f)}><FlipIcon /></button>
            </div>
          </div>

          {/* The signing avatar faces the signer; it sits on this side so the camera can be large. */}
          <SignPlayer sequence={sequence} speed={1} emptyText={tSigner.incoming} />
          {sequence && sequence.not_in_library.length > 0 && (
            <p className="muted small">{tSigner.notInLibrary} {sequence.not_in_library.join(", ")}.</p>
          )}

          {turns.length === 0 ? <p className="transcript-empty muted">{tSpeaker.waiting}</p> : (
            <ol className="transcript">
              {turns.map((t) => (
                <li key={t.id} className={`turn ${t.who}`}>
                  <span className="turn-text">{t.text}</span>
                  {t.detail && <span className="turn-detail">{t.detail}</span>}
                </li>
              ))}
            </ol>
          )}

          <div className="compose">
            <form className="composer" onSubmit={(e) => { e.preventDefault(); sendDraft(); }}>
              <input value={draft} onChange={(e) => setDraft(e.target.value)} lang={spokenLang} aria-label={tSpeaker.typeHere}
                placeholder={tSpeaker.typeHere} />
              <button className="send" type="submit" aria-label={tSpeaker.send} title={tSpeaker.send} disabled={!draft.trim()}>
                <SendIcon />
              </button>
            </form>
            <div className="compose-foot">
              <button className="link" onClick={endConversation}>{tSpeaker.end}</button>
            </div>
          </div>
        </section>
      </main>

      <footer className="foot">{tSpeaker.notInterpreter}</footer>

      {notice && (
        <div className="toast" role="alert">
          <span>{notice}</span>
          <button className="icon-button" aria-label={tSpeaker.close} onClick={() => setNotice(null)}><CloseIcon /></button>
        </div>
      )}

      {summary !== null && (
        <div className="scrim" onClick={() => setSummary(null)}>
          <dialog open className="summary" onClick={(e) => e.stopPropagation()}>
            <div className="summary-head">
              <h2>{tSigner.summary}</h2>
              <button className="icon-button" aria-label={tSigner.close} onClick={() => setSummary(null)}><CloseIcon /></button>
            </div>
            <pre>{summary}</pre>
          </dialog>
        </div>
      )}
    </div>
  );
}
