"""Rotation sets for the coarse search, all as 3x3 matrices acting on (z, y, x) vectors.

* ``legacy``  the v1 search space: 4 lossless orientations (id, flipX, flipZ, flipXZ) x
  in-plane rotations about z.
* ``axial``   every signed axis permutation (the 48-element octahedral group, 24 proper +
  24 mirrored) x in-plane rotations about the LR z axis: covers flipped, mirrored and
  90-degree-resliced stacks; residual tilt is recovered by the local search and the
  intensity refinement.
* ``full``    a low-discrepancy sampling of SO(3) (super-Fibonacci spirals, Alexa 2022),
  optionally doubled with mirror images.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

# v1 orientations as axis flips of the (z, y, x) array
LEGACY_ORIENTS = {"id": (), "flipX": (2,), "flipZ": (0,), "flipXZ": (0, 2)}


def flip_matrix(axes) -> np.ndarray:
    d = np.ones(3)
    for a in axes:
        d[a] = -1.0
    return np.diag(d)


def rot_axis(axis: int, angle_deg: float) -> np.ndarray:
    """Right-handed rotation about array axis ``axis`` (0=z, 1=y, 2=x) in (z, y, x) space."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def signed_permutations(proper_only: bool = False) -> list[np.ndarray]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs, strict=True)):
                m[i, p] = s
            if proper_only and np.linalg.det(m) < 0:
                continue
            out.append(m)
    return out


def quat_to_matrix(q) -> np.ndarray:
    """Unit quaternion (w, x, y, z) in a right-handed xyz frame -> matrix in (z, y, x) order."""
    w, x, y, z = q / np.linalg.norm(q)
    rxyz = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    p = np.eye(3)[::-1]
    return p @ rxyz @ p


def super_fibonacci(n: int) -> list[np.ndarray]:
    """n low-discrepancy rotations (Alexa, CVPR 2022, Algorithm 1)."""
    phi = math.sqrt(2.0)
    psi = 1.533751168755204288118041
    out = []
    for i in range(n):
        s = i + 0.5
        r, rr = math.sqrt(s / n), math.sqrt(1.0 - s / n)
        a, b = 2 * math.pi * s / phi, 2 * math.pi * s / psi
        out.append(quat_to_matrix(np.array([r * math.sin(a), r * math.cos(a),
                                            rr * math.sin(b), rr * math.cos(b)])))
    return out


def n_for_spacing(step_deg: float) -> int:
    """Samples so that every rotation lies within ~step of a super-Fibonacci sample: twice the
    count of radius-step/2 Haar balls that would tile SO(3) (measured: max nearest distance
    19.8 deg for step 20, 31.4 deg for step 30, over 300 random rotations)."""
    t = math.radians(step_deg) / 2.0
    frac = (2 * t - math.sin(2 * t)) / math.pi      # Haar volume of a ball of radius t
    return int(math.ceil(2.0 / frac))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Geodesic angle (deg) between two rotations of the same handedness."""
    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _dedupe(mats, tol=1e-6):
    out, keys = [], set()
    for m in mats:
        k = tuple(np.round(m / tol).astype(np.int64).ravel() // 1000)
        if k not in keys:
            keys.add(k)
            out.append(m)
    return out


def rotation_set(mode: str, step_deg: float = 10.0, mirror: bool = True) -> list[np.ndarray]:
    zrots = [rot_axis(0, a) for a in np.arange(0.0, 360.0, step_deg)]
    if mode == "legacy":
        bases = [flip_matrix(ax) for ax in LEGACY_ORIENTS.values()]
        if not mirror:
            bases = [bases[0]]
        mats = [rz @ b for b in bases for rz in zrots]
    elif mode == "axial":
        mats = [rz @ p for p in signed_permutations(proper_only=not mirror) for rz in zrots]
    elif mode == "full":
        base = super_fibonacci(n_for_spacing(step_deg))
        mats = base + ([m @ flip_matrix((2,)) for m in base] if mirror else [])
    else:
        raise ValueError(f"unknown rotation mode {mode!r}")
    return _dedupe(mats)


def local_perturbations(delta_deg: float) -> list[np.ndarray]:
    """The six +-delta rotations about the three axes (pattern-search neighbourhood)."""
    return [rot_axis(ax, s * delta_deg) for ax in range(3) for s in (1, -1)]
