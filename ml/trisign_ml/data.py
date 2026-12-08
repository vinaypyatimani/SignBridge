"""Datasets.

Training reads one simple on-disk format, produced by ``trisign_ml.prepare``:

    <root>/index.csv      columns: file, label, signer       (isolated signs, label = gloss)
                          columns: file, phrase, signer      (fingerspelling)
    <root>/clips/*.npy    float16/32 arrays of shape (T, 543, 3), NaN = not detected

Splits are signer-independent: no signer appears in more than one split.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment
from .preprocess import drop_handless, normalize, pad, resample, select, to_features


@dataclass
class Sample:
    file: Path
    target: str      # gloss for signs, phrase for fingerspelling
    signer: str


def gloss(label: str) -> str:
    """Glosses are uppercase everywhere (phrase packs, sign library, recognizer); datasets differ."""
    return label.strip().upper()


def read_index(root: str | Path, kind: str = "sign") -> list[Sample]:
    root = Path(root)
    key = "label" if kind == "sign" else "phrase"
    with open(root / "index.csv", newline="", encoding="utf-8") as f:
        return [Sample(root / r["file"], gloss(r[key]) if kind == "sign" else r[key], r["signer"])
                for r in csv.DictReader(f)]


def signer_split(samples: list[Sample], val_frac: float = 0.1, test_frac: float = 0.1,
                 seed: str = "trisign") -> dict[str, list[Sample]]:
    """Deterministic split by hashed signer id."""
    def bucket(signer: str) -> float:
        h = hashlib.sha1(f"{seed}:{signer}".encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF

    out: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for s in samples:
        b = bucket(s.signer)
        out["test" if b < test_frac else "val" if b < test_frac + val_frac else "train"].append(s)
    return out


def build_vocab(samples: list[Sample]) -> list[str]:
    return sorted({s.target for s in samples})


def build_alphabet(samples: list[Sample]) -> list[str]:
    return sorted({c for s in samples for c in s.target})


class SignDataset(Dataset):
    def __init__(self, samples: list[Sample], vocab: list[str], max_frames: int, train: bool, seed: int = 0,
                 cache: bool = False):
        known = set(vocab)
        self.samples = [s for s in samples if s.target in known]
        self.lookup = {g: i for i, g in enumerate(vocab)}
        self.max_frames, self.train = max_frames, train
        self.rng = np.random.default_rng(seed)
        # The clips hold all 543 landmarks; keeping only the selected, normalized points in memory
        # (about 1.5 GB for Kaggle ISLR) removes the disk reads that otherwise bound each epoch.
        self.cached: list[np.ndarray] | None = None
        if cache:
            self.cached = []
            for n, s in enumerate(self.samples, 1):
                self.cached.append(self.base(np.load(s.file).astype(np.float32)).astype(np.float16))
                if n % 20000 == 0:
                    print(f"  cached {n}/{len(self.samples)} clips", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def base(self, frames: np.ndarray) -> np.ndarray:
        """The deterministic part: selected points, handless frames dropped, resampled, normalized."""
        xy = drop_handless(select(frames))
        # Resample a little above the limit when training so speed augmentation has room.
        return normalize(resample(xy, self.max_frames * (2 if self.train else 1)))

    def features(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.finish(self.base(frames))

    def finish(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.train:
            xy = augment(xy, self.rng)
        xy = resample(xy, self.max_frames)
        return pad(to_features(xy), self.max_frames)

    def __getitem__(self, i: int):
        s = self.samples[i]
        if self.cached is not None:
            feat, mask = self.finish(self.cached[i].astype(np.float32))
        else:
            feat, mask = self.features(np.load(s.file).astype(np.float32))
        return torch.from_numpy(feat), torch.from_numpy(mask), self.lookup[s.target]


def seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own augmentation stream (they start as copies of one dataset)."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(info.seed % 2**32)


class SpellDataset(SignDataset):
    """Fingerspelling: target is a character sequence (1-based indices, 0 = CTC blank)."""

    def __init__(self, samples: list[Sample], alphabet: list[str], max_frames: int, train: bool, seed: int = 0,
                 cache: bool = False):
        self.lookup = {c: i + 1 for i, c in enumerate(alphabet)}
        # CTC needs at least one frame per letter (two between repeated letters); longer phrases cannot fit.
        self.samples = [s for s in samples if s.target and len(s.target) * 2 <= max_frames]
        self.max_frames, self.train = max_frames, train
        self.rng = np.random.default_rng(seed)
        self.cached: list[np.ndarray] | None = None
        if cache:
            self.cached = []
            for n, s in enumerate(self.samples, 1):
                self.cached.append(self.base(np.load(s.file).astype(np.float32)).astype(np.float16))
                if n % 20000 == 0:
                    print(f"  cached {n}/{len(self.samples)} clips", flush=True)

    def base(self, frames: np.ndarray) -> np.ndarray:
        # Fingerspelling keeps every frame: handless frames carry timing between letters.
        return normalize(resample(select(frames), self.max_frames * (2 if self.train else 1)))

    def finish(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.train:
            xy = augment(xy, self.rng, time_mask=False)
        return pad(to_features(resample(xy, self.max_frames)), self.max_frames)

    def __getitem__(self, i: int):
        s = self.samples[i]
        if self.cached is not None:
            feat, mask = self.finish(self.cached[i].astype(np.float32))
        else:
            feat, mask = self.features(np.load(s.file).astype(np.float32))
        target = [self.lookup[c] for c in s.target if c in self.lookup]
        return torch.from_numpy(feat), torch.from_numpy(mask), torch.tensor(target, dtype=torch.long)


def collate_spell(batch):
    feats, masks, targets = zip(*batch)
    return (torch.stack(feats), torch.stack(masks),
            torch.cat(targets), torch.tensor([len(t) for t in targets], dtype=torch.long))


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
