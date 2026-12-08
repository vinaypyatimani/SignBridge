"""Augmentations applied to normalized (T, N, 2) coordinates before featurisation."""
from __future__ import annotations

import numpy as np

from .preprocess import mirror
from .spec import SPEC

HANDS = [np.array(SPEC["groups"]["left_hand"]), np.array(SPEC["groups"]["right_hand"])]


def _rotation(deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], dtype=np.float32)


def augment(xy: np.ndarray, rng: np.random.Generator, time_mask: bool = True) -> np.ndarray:
    """``time_mask=False`` for fingerspelling: blanking whole frames could erase a letter the
    CTC target still expects."""
    xy = xy.copy()
    # Mirror: covers left-handed signers and doubles the data.
    if rng.random() < 0.5:
        xy = mirror(xy)
    # Rotation, scale, shear and shift around the shoulder centre (camera angle and distance).
    aff = _rotation(rng.uniform(-12, 12)) * rng.uniform(0.85, 1.15)
    if rng.random() < 0.5:
        aff = aff @ np.array([[1, rng.uniform(-0.15, 0.15)], [rng.uniform(-0.15, 0.15), 1]], dtype=np.float32)
    xy = xy @ aff.T + rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
    # Each hand on its own: a slightly different handshape angle and size, around its wrist
    # (people form the same handshape a little differently).
    for hand in HANDS:
        if rng.random() < 0.5:
            wrist = xy[:, hand[:1]]
            local = _rotation(rng.uniform(-15, 15)) * rng.uniform(0.9, 1.1)
            xy[:, hand] = (xy[:, hand] - wrist) @ local.T + wrist
    # Speed change by resampling in time.
    t = len(xy)
    if t > 4 and rng.random() < 0.6:
        new_t = max(4, int(round(t * rng.uniform(0.75, 1.3))))
        idx = np.clip(np.round(np.linspace(0, t - 1, new_t)).astype(int), 0, t - 1)
        xy = xy[idx]
    # Small per-point jitter (tracking noise).
    if rng.random() < 0.5:
        xy += rng.normal(0, 0.006, xy.shape).astype(np.float32)
    # Landmark dropout: hide random points in random frames.
    if rng.random() < 0.5:
        drop = rng.random(xy.shape[:2]) < 0.05
        xy[drop] = np.nan
    # Hide one hand for a short span (simulates tracking loss).
    if rng.random() < 0.2 and len(xy) > 6:
        s = rng.integers(0, len(xy) - 3)
        xy[s:s + rng.integers(2, 6), HANDS[int(rng.random() < 0.5)]] = np.nan
    # Time mask: blank a short span of whole frames, so no single moment decides the sign.
    if time_mask and rng.random() < 0.3 and len(xy) > 10:
        span = int(rng.integers(1, max(2, len(xy) // 8)))
        s = int(rng.integers(0, len(xy) - span))
        xy[s:s + span] = np.nan
    return xy
