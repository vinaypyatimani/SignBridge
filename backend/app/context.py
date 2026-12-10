"""Context modes and phrase-pack retrieval (the RAG knowledge base).

A phrase pack (``data/context_packs/<mode>.json``) holds common sentences for a
situation, written in German, English and Spanish, with draft gloss sequences
for DGS, ASL and LSE. ASL glosses use the recognizer's label names where it
knows the sign (OWIE = hurt/pain, MINEMY = my, THANKYOU, HAVETO ...), so its
output can be matched against them directly.

Retrieval fuses up to three ranked lists with reciprocal rank fusion:

* **gloss match**  (signer side) the recognizer's candidate glosses, weighted by
  probability, against each phrase's gloss sequence in that sign language
* **BM25**         keywords over all three spoken versions
* **embeddings**   a local multilingual sentence model, so paraphrases and other
  languages match ("Bauchschmerzen" ~ "My stomach hurts"). Optional: without it
  the other two still work.

The gloss sequences shipped here are drafts and must be reviewed by Deaf
signers of each language before real use.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger("trisign")

_TOKEN = re.compile(r"[\wäöüßñáéíóúü]+", re.IGNORECASE)
# Fusion constant. The textbook 60 suits long result lists; ours are short, so rank 1 vs rank 3
# must matter: with 15, rank 1 scores 1/16 and rank 3 scores 1/18.
RRF_K = 15
# Function words in the three spoken languages. Left in, "Haben Sie ...?" matches every question.
STOPWORDS = set("""
a an the i me my you your it is are am be been was do does did have has had will would can could should
to of in on at for with and or not no this that these those there here what how so if by from as please
ich mir mich mein meine du dich dein sie ihr ihre ihnen es ist sind bin sein war haben habe hat hatte
wird werden kann können soll sollen der die das den dem des ein eine einen einem und oder nicht kein keine
zu in im an am auf für mit von bei wie was wo wann bitte
yo me mi mis tú te tu tus usted su sus le lo la los las el es son soy está estoy estar ser he ha
tiene tengo tener un una unos unas y o no de del al en con por para que qué cómo dónde cuándo favor
""".split())


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def keywords(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


Candidates = list[list[tuple[str, float]]]  # per sign: [(gloss, prob), ...]


@dataclass
class Phrase:
    id: str
    text: dict[str, str]     # spoken lang -> sentence
    gloss: dict[str, list]   # sign lang -> gloss sequence
    topic: str = ""


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...  # (n, d), rows L2-normalized


class LocalEmbedder:
    """Multilingual MiniLM through fastembed (ONNX, CPU). Text never leaves the machine."""

    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, cache_dir: Path):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(self.MODEL, cache_dir=str(cache_dir))

    def embed(self, texts: list[str]) -> np.ndarray:
        v = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


# Recognizer labels that are not plain words, spelled out for the keyword and embedding search.
GLOSS_WORDS = {"OWIE": "hurt pain", "MINEMY": "my", "HAVETO": "have to", "WEUS": "we", "HESHEIT": "he she it",
               "CALLONPHONE": "call phone", "THANKYOU": "thank you", "YOURSELF": "you", "POTTY": "toilet"}

# How much each ranked list counts in the fusion. Keyword hits on common words ("haben Sie")
# are weak evidence, so they count less than meaning (embeddings) and than signed glosses.
TEXT_WEIGHTS = {"bm25": 0.6, "dense": 1.0}
SIGN_WEIGHTS = {"gloss": 2.0, "bm25": 0.4, "dense": 0.7}


def fuse(*rankings: list[int], weights: list[float] | None = None) -> list[int]:
    """Weighted reciprocal rank fusion of ranked index lists."""
    score: Counter = Counter()
    for ranked, w in zip(rankings, weights or [1.0] * len(rankings)):
        for rank, i in enumerate(ranked):
            score[i] += w / (RRF_K + rank + 1)
    return [i for i, _ in score.most_common()]


class PhrasePack:
    def __init__(self, mode: str, title: dict[str, str], phrases: list[Phrase], vocabulary: dict[str, list],
                 closed: bool = False):
        self.mode, self.title, self.phrases = mode, title, phrases
        # A closed pack (the demo) only ever says one of its phrases: the signer's utterance becomes
        # the best-matching phrase instead of a free sentence.
        self.closed = closed
        # Glosses used by the pack per sign language (derived when the file does not list them).
        self.vocabulary = vocabulary or {
            lang: sorted({g for p in phrases for g in p.gloss.get(lang, [])})
            for lang in {l for p in phrases for l in p.gloss}}
        self._docs = [keywords(" ".join(p.text.values())) for p in phrases]
        self._df = Counter(t for d in self._docs for t in set(d))
        self._avg = sum(len(d) for d in self._docs) / max(1, len(self._docs))
        # Gloss rarity per sign language: HEAD says more about a phrase than MINEMY or PLEASE.
        n = max(1, len(phrases))
        self._gloss_idf: dict[str, dict[str, float]] = {}
        for lang in {l for p in phrases for l in p.gloss}:
            df = Counter(g for p in phrases for g in set(p.gloss.get(lang, [])))
            self._gloss_idf[lang] = {g: math.log(1 + n / c) for g, c in df.items()}
        self._embedder: Embedder | None = None
        self._vectors: np.ndarray | None = None  # (n_phrases, n_langs, d)

    @classmethod
    def load(cls, path: Path) -> "PhrasePack":
        d = json.loads(path.read_text(encoding="utf-8"))
        phrases = [Phrase(p["id"], p["text"], p.get("gloss", {}), p.get("topic", "")) for p in d["phrases"]]
        return cls(d["mode"], d["title"], phrases, d.get("vocabulary", {}), bool(d.get("closed", False)))

    # ------------------------------------------------------------ embeddings
    def index(self, embedder: Embedder) -> None:
        """Embed every spoken version of every phrase; a phrase matches through its closest version."""
        langs = sorted({l for p in self.phrases for l in p.text})
        texts = [p.text.get(l) or next(iter(p.text.values())) for p in self.phrases for l in langs]
        vecs = embedder.embed(texts)
        self._vectors = vecs.reshape(len(self.phrases), len(langs), -1)
        self._embedder = embedder

    def _dense(self, query: str, k: int) -> list[int]:
        if self._embedder is None or self._vectors is None or not query.strip():
            return []
        q = self._embedder.embed([query])[0]
        sims = (self._vectors @ q).max(axis=1)
        return [int(i) for i in np.argsort(-sims)[:k]]

    # ------------------------------------------------------------ keyword + gloss
    def _bm25(self, query: str, k: int) -> list[int]:
        q = keywords(query)
        n = len(self._docs)
        scored = []
        for i, doc in enumerate(self._docs):
            tf = Counter(doc)
            s = 0.0
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(doc) / self._avg))
            if s > 0:
                scored.append((i, s))
        return [i for i, _ in sorted(scored, key=lambda x: -x[1])[:k]]

    def _gloss_match(self, candidates: Candidates, sign_lang: str, k: int) -> list[int]:
        """Phrases whose glosses the signed candidates cover best.

        Each sign contributes its best matching candidate's probability times the gloss's rarity.
        The total is divided by the phrase's own rarity mass plus a share for every sign that
        matched nothing, so a phrase must explain the signs and the signs must explain the phrase.
        """
        idf = self._gloss_idf.get(sign_lang, {})
        mean_idf = sum(idf.values()) / max(1, len(idf))
        scored = []
        for i, p in enumerate(self.phrases):
            seq = p.gloss.get(sign_lang)
            if not seq:
                continue
            want = set(seq)
            best = [max((pr * idf.get(g, mean_idf) for g, pr in c if g in want), default=0.0) for c in candidates]
            hit = sum(best)
            if hit > 0:
                unmatched = sum(1 for b in best if b == 0)
                scored.append((i, hit / (sum(idf.get(g, mean_idf) for g in want) + unmatched * mean_idf)))
        return [i for i, _ in sorted(scored, key=lambda x: -x[1])[:k]]

    # ------------------------------------------------------------ public
    def search(self, query: str, k: int = 4) -> list[Phrase]:
        """Phrases for a spoken or typed sentence (any of the three languages)."""
        ranked = fuse(self._bm25(query, 20), self._dense(query, 20),
                      weights=[TEXT_WEIGHTS["bm25"], TEXT_WEIGHTS["dense"]])
        return [self.phrases[i] for i in ranked[:k]]

    def best_by_signs(self, candidates: Candidates, sign_lang: str) -> Phrase | None:
        """The phrase the signed glosses cover best, or None when no gloss matches any phrase.
        All five candidates per sign count, so a sign ranked second still points the right way."""
        ranked = self._gloss_match([[(g, p) for g, p in c] for c in candidates if c], sign_lang, 1)
        return self.phrases[ranked[0]] if ranked else None

    def search_signs(self, candidates: Candidates, sign_lang: str, k: int = 8) -> list[Phrase]:
        """Phrases for what the camera recognized: gloss matches first, then meaning."""
        top = [[(g, p) for g, p in c[:3]] for c in candidates if c]
        # Text query from the most likely gloss per sign (all three would mix unrelated meanings).
        words = " ".join(GLOSS_WORDS.get(c[0][0], c[0][0].replace("FS:", "").replace("-", " ")).lower()
                         for c in top)
        # Keywords from translated labels are noisy ("head hurt pain" hits "chest pain"), so the
        # meaning side uses embeddings and falls back to keywords only while they are unavailable.
        dense = self._dense(words, 20)
        meaning, w = (dense, SIGN_WEIGHTS["dense"]) if dense else (self._bm25(words, 20), SIGN_WEIGHTS["bm25"])
        ranked = fuse(self._gloss_match(top, sign_lang, 20), meaning, weights=[SIGN_WEIGHTS["gloss"], w])
        return [self.phrases[i] for i in ranked[:k]]


class ContextPacks:
    def __init__(self, root: Path):
        self.packs = {p.mode: p for p in (PhrasePack.load(f) for f in sorted(root.glob("*.json")))}
        self.embeddings = "off"  # off | loading | ready | failed

    def get(self, mode: str | None) -> PhrasePack | None:
        return self.packs.get(mode or "")

    def modes(self) -> list[dict]:
        return [{"id": p.mode, "title": p.title, "phrases": len(p.phrases)} for p in self.packs.values()]

    def index(self, embedder: Embedder) -> None:
        for pack in self.packs.values():
            pack.index(embedder)
        self.embeddings = "ready"

    def index_in_background(self, cache_dir: Path) -> None:
        """Load the embedding model without delaying startup; search uses keywords and glosses meanwhile."""
        self.embeddings = "loading"

        def run():
            try:
                self.index(LocalEmbedder(cache_dir))
                log.info("phrase embeddings ready")
            except Exception as e:  # missing package, no network on first download, ...
                self.embeddings = "failed"
                log.warning("embeddings unavailable, using keyword and gloss search only: %s", e)

        threading.Thread(target=run, name="embed-index", daemon=True).start()
