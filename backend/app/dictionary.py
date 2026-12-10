"""A signer's personal dictionary ("My signs"), sent by the browser for one session.

Each entry is a gloss with the words it means, and optionally a recorded movement in the
sign library layout (frames x 104 points x (x, y)). Recorded entries can be signed by the
avatar; words-only entries teach the language model which gloss to use for which words
(e.g. OWIE = hurt, ache). Entries live in memory for the session only: the browser keeps
the dictionary and sends it again on every connection.
"""
from __future__ import annotations

import re

import numpy as np

MAX_ENTRIES = 100
POINTS = 104   # selected landmarks, as in shared/landmark_spec.json and the sign library
GLOSS = re.compile(r"^[A-Z0-9ÄÖÜÑÁÉÍÓÚ][A-Z0-9ÄÖÜÑÁÉÍÓÚ_-]{0,39}$")


def parse_entries(raw) -> dict[str, dict]:
    """Validate the browser's entries into {gloss: {"words": str, "frames": list | None}}.
    Raises ValueError on anything malformed, so a bad entry never reaches the avatar."""
    if not isinstance(raw, list) or len(raw) > MAX_ENTRIES:
        raise ValueError(f"entries must be a list of at most {MAX_ENTRIES}")
    out: dict[str, dict] = {}
    for e in raw:
        if not isinstance(e, dict):
            raise ValueError("each entry must be an object")
        gloss = str(e.get("gloss", "")).strip().upper()
        if not GLOSS.match(gloss):
            raise ValueError(f"bad gloss {gloss!r}")
        words = " ".join(str(e.get("words") or "").split())[:200]
        frames = e.get("frames")
        if frames is not None:
            arr = np.asarray(frames, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[1:] != (POINTS, 2) or not 2 <= arr.shape[0] <= 64:
                raise ValueError(f"{gloss}: frames must be (2..64, {POINTS}, 2)")
            if not np.isfinite(arr).all() or np.abs(arr).max() > 10:
                raise ValueError(f"{gloss}: frames out of range")
            frames = np.round(arr.astype(np.float64), 3).tolist()
        out[gloss] = {"words": words, "frames": frames}
    return out


def meanings(entries: dict[str, dict]) -> dict[str, str]:
    """{gloss: words} for the entries that have words."""
    return {g: e["words"] for g, e in entries.items() if e["words"]}
