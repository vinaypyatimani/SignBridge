import os
from pathlib import Path

import numpy as np
import pytest

from app.context import ContextPacks, PhrasePack, fuse

PACKS = Path(__file__).resolve().parents[1] / "data" / "context_packs"


@pytest.fixture(scope="module")
def doctor() -> PhrasePack:
    return ContextPacks(PACKS).get("doctor")


def test_fuse_rewards_agreement():
    assert fuse([1, 2, 3], [3, 1])[:2] == [1, 3]


def test_medical_pack_is_well_formed(doctor):
    assert len(doctor.phrases) >= 120
    assert len({p.id for p in doctor.phrases}) == len(doctor.phrases)
    assert {"check-in", "symptoms", "medication", "communication"} <= {p.topic for p in doctor.phrases}
    assert all(g == g.upper() for p in doctor.phrases for seq in p.gloss.values() for g in seq)


def test_recognizer_glosses_find_the_phrase(doctor):
    # The recognizer's labels (OWIE = hurt) rank the matching phrase first, even with
    # the right sign only second among the candidates.
    hits = doctor.search_signs([[("MINEMY", 0.8)], [("EAR", 0.5), ("EYE", 0.4)], [("BAD", 0.4), ("OWIE", 0.35)]],
                               "ase", k=3)
    assert hits[0].id == "sym-ear"


def test_keyword_search_any_language(doctor):
    assert doctor.search("Wo ist die Toilette?", k=1)[0].id == "checkin-toilet"
    assert doctor.search("necesito un intérprete", k=1)[0].id == "interpreter"


class FakeEmbedder:
    """Maps each text to a fixed vector by keyword, to test the dense path without a model."""

    TOPICS = ["stomach", "bauch", "tummy", "estómago"]

    def embed(self, texts):
        v = np.array([[1.0 if any(k in t.lower() for k in self.TOPICS) else 0.0, 1.0] for t in texts], np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_dense_search_catches_paraphrases(doctor):
    pack = PhrasePack(doctor.mode, doctor.title, doctor.phrases, {})
    about_stomach = lambda hits: any("stomach" in p.text["en"].lower() for p in hits)  # noqa: E731
    assert not about_stomach(pack.search("my tummy is sore", k=3))  # keywords alone miss it
    pack.index(FakeEmbedder())
    assert about_stomach(pack.search("my tummy is sore", k=3))


@pytest.mark.skipif(not os.getenv("TRISIGN_TEST_EMBEDDINGS"),
                    reason="downloads the local embedding model once; set TRISIGN_TEST_EMBEDDINGS=1")
def test_local_embeddings_cross_language(doctor):
    from app.config import Settings
    from app.context import LocalEmbedder

    pack = PhrasePack(doctor.mode, doctor.title, doctor.phrases, {})
    pack.index(LocalEmbedder(Settings().model_cache))
    top3 = lambda q: [p.id for p in pack.search(q, k=3)]  # noqa: E731  (the LLM sees the top 6)
    assert "sym-stomach" in top3("my tummy is sore")
    assert top3("Ich kriege schlecht Luft")[0] == "sym-breath"
    assert top3("mi hijo tiene fiebre")[0] == "fever"
    assert top3("can I drink beer with these pills")[0] == "med-no-alcohol"
    assert top3("Haben Sie Medikamentenallergien?")[0] == "allergy"  # German compound, no shared keyword
    signed = [[("MINEMY", 0.7)], [("HEAD", 0.6), ("HAIR", 0.3)], [("OWIE", 0.5), ("SICK", 0.3)]]
    assert pack.search_signs(signed, "ase", k=1)[0].id == "headache"
