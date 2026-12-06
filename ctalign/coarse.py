"""Multi-scale FFT coarse search over rotation x translation.

Pose convention (used throughout ctalign): ``x_lr = R @ (x_hr - c_hr) + t`` with physical
(z, y, x) micrometre coordinates in the *raw* HR and LR frames (voxel centre of raw index 0
at 0), ``c_hr`` the HR volume centre. ``R`` may be improper (a mirrored scan).

Stage A sweeps every rotation of the chosen set at a very coarse scale (HR ~24 voxels
across) with masked FFT NCC over the whole LR volume, so every translation -- including
partial overlap at the LR boundary -- is scored at once. Stage B re-scores the best distinct
candidates at twice the resolution in a window around each, with a pattern search over small
rotations about all three axes (recovering tilt the axial set does not sample).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from .fftncc import MaskedNCC, peaks
from .rotations import angle_between, local_perturbations


@dataclass
class Grid:
    """A (binned) image on a physical grid: x = origin + index * spacing (per axis)."""
    data: np.ndarray
    spacing: float
    origin: np.ndarray
    mask: np.ndarray | None = None


@dataclass
class Candidate:
    R: np.ndarray
    t: np.ndarray
    score: float
    stage: str = "A"
    history: list = field(default_factory=list)


def bin2(a, mask=None):
    z, y, x = (s // 2 for s in a.shape)
    b = a[:2 * z, :2 * y, :2 * x].reshape(z, 2, y, 2, x, 2).mean((1, 3, 5))
    if mask is None:
        return b, None
    m = mask[:2 * z, :2 * y, :2 * x].reshape(z, 2, y, 2, x, 2).mean((1, 3, 5)) > 0.5
    return b, m


def make_template(hr: Grid, c_hr, R, s, side, radius=None):
    """HR resampled into a rotation-invariant cube of ``side`` voxels at spacing ``s``,
    centred on the HR centre, oriented by ``R`` (HR -> LR frame). Returns (t, mask).
    ``radius`` (um) restricts the mask to a central sphere: a small template is far less
    sensitive to the residual between the true rotation and the nearest sampled one."""
    Rt = np.asarray(R).T                           # inverse of an orthogonal matrix
    k = s / hr.spacing
    mat = Rt * k
    half = (side - 1) / 2.0
    off = (np.asarray(c_hr) - hr.origin) / hr.spacing - Rt @ np.full(3, half * k)
    t = affine_transform(hr.data, mat, off, output_shape=(side,) * 3, order=1, cval=0.0)
    m = affine_transform(hr.mask.astype(np.float32), mat, off, output_shape=(side,) * 3,
                         order=1, cval=0.0) > 0.5
    if radius is not None:
        # radius = r (sphere) or (r_xy, half_height): a cylinder about the HR z axis, which
        # keeps the HR's full height (as the v1 interior prism did) -- more voxels, so a
        # sharper true peak against chance maxima over thousands of poses
        g = (np.arange(side) - half) * s
        G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1) @ np.asarray(R)  # = R^T g
        if np.ndim(radius) == 0:
            m &= (G ** 2).sum(-1) <= float(radius) ** 2
        else:
            rxy, hz = radius
            m &= (G[..., 1] ** 2 + G[..., 2] ** 2 <= rxy * rxy) & (np.abs(G[..., 0]) <= hz)
    return t.astype(np.float32), m


def smooth_for(g: Grid, s):
    """Anti-alias to spacing s by normalised convolution inside the mask, so the zeros
    outside a reconstruction cylinder never bleed in as a dark rim (a strong fake edge that
    otherwise dominates the coarse correlation)."""
    r = s / g.spacing
    if r <= 1.2:
        return g
    sig = 0.42 * math.sqrt(r * r - 1)
    m = g.mask.astype(np.float32)
    num = gaussian_filter(g.data * m, sig)
    den = gaussian_filter(m, sig)
    d = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0).astype(np.float32)
    return Grid(d, g.spacing, g.origin, g.mask)


def pose_from_shift(k, lr_origin, s, side):
    return np.asarray(lr_origin) + (np.asarray(k, float) + (side - 1) / 2.0) * s


def sweep(hr: Grid, lr: Grid, c_hr, rotations, side, *, min_overlap, per_rot=3, log=print,
          workers=-1, overlap_weight=1.0, radius=None, z_window=None, yx_disc=None):
    """Stage A. Returns a list of Candidate (per_rot best placements per rotation)."""
    s = lr.spacing
    hr_s = smooth_for(hr, s)
    obj = MaskedNCC(lr.data, lr.mask, (side,) * 3, workers=workers, min_overlap=min_overlap)
    out = []
    t0 = time.time()
    for i, R in enumerate(rotations):
        tpl, m = make_template(hr_s, c_hr, R, s, side, radius)
        ncc = obj.match(tpl, m, overlap_weight)
        if ncc is None:
            continue
        if z_window is not None:              # stage-metadata prior on the HR centre z
            kz = np.array([obj.shift_of((i, 0, 0))[0] for i in range(obj.P[0])])
            zc = lr.origin[0] + (kz + (side - 1) / 2.0) * s
            bad = (zc < z_window[0]) | (zc > z_window[1])
            ncc[bad] = -1.0
        if yx_disc is not None:               # stage prior: distance from the LR axis
            (cy, cx), rr = yx_disc
            ky = np.array([obj.shift_of((0, i, 0))[1] for i in range(obj.P[1])])
            kx = np.array([obj.shift_of((0, 0, i))[2] for i in range(obj.P[2])])
            yc = lr.origin[1] + (ky + (side - 1) / 2.0) * s - cy
            xc = lr.origin[2] + (kx + (side - 1) / 2.0) * s - cx
            far = (yc[:, None] ** 2 + xc[None, :] ** 2) > rr * rr
            ncc[:, far] = -1.0
        for p, v in peaks(ncc, per_rot, min_sep=max(2, side // 4)):
            k = obj.shift_of(p)
            out.append(Candidate(R, pose_from_shift(k, lr.origin, s, side), v, "A"))
        if (i + 1) % 50 == 0:
            log(f"[coarse] {i + 1}/{len(rotations)} rotations  ({time.time() - t0:.0f}s)")
    return out


def distinct(cands, k, sep_um, rot_tol_deg):
    """Greedy NMS: keep the best candidates that differ in place (> sep_um) or rotation.
    sep_um must be a few coarse voxels, not the sample size: in periodic lattices the
    neighbouring cells are exactly the competitors that must stay in the list."""
    keep = []
    for c in sorted(cands, key=lambda c: -c.score):
        same = False
        for q in keep:
            near = np.linalg.norm(c.t - q.t) < sep_um
            same_hand = np.linalg.det(c.R) * np.linalg.det(q.R) > 0
            if near and same_hand and angle_between(c.R, q.R) < rot_tol_deg:
                same = True
                break
        if not same:
            keep.append(c)
        if len(keep) >= k:
            break
    return keep


def best_other_place(cands, best, hr_radius):
    """Best score at a clearly different location (another sample / decoy)."""
    o = [c.score for c in cands if np.linalg.norm(c.t - best.t) >= 0.5 * hr_radius]
    return max(o) if o else -1.0


def window_score(hr_s: Grid, lr: Grid, c_hr, R, t, side, pad, min_overlap, workers=-1,
                 overlap_weight=1.0, max_vox=40000, radius=None):
    """Masked Pearson NCC of the pose (R, t), translation re-searched over +-pad voxels.

    Direct evaluation on the template's masked voxels (a few hundred shifts x ~1e5 voxels),
    which is far cheaper than an FFT for the small search boxes of stage B."""
    s = lr.spacing
    tpl, m = make_template(hr_s, c_hr, R, s, side, radius)
    idx = np.argwhere(m)
    if len(idx) < 64:
        return -1.0, t
    tv = tpl[m].astype(np.float64)
    if len(idx) > max_vox:                 # fixed-seed subsample: same voxels for every pose
        sel = np.random.default_rng(0).choice(len(idx), max_vox, replace=False)
        idx, tv = idx[sel], tv[sel]
    k0 = np.round((np.asarray(t) - lr.origin) / s - (side - 1) / 2.0).astype(int)
    shape = np.array(lr.data.shape)
    best_v, best_k = -1.0, None
    r = np.arange(-pad, pad + 1)
    for d in np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3):
        p = idx + (k0 + d)
        ok = np.all((p >= 0) & (p < shape), axis=1)
        if ok.mean() < min_overlap:
            continue
        q = p[ok]
        ok2 = lr.mask[q[:, 0], q[:, 1], q[:, 2]]
        if ok2.sum() < min_overlap * len(idx):
            continue
        q = q[ok2]
        a = lr.data[q[:, 0], q[:, 1], q[:, 2]].astype(np.float64)
        b = tv[ok][ok2]
        a = a - a.mean()
        b = b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        if den <= 0:
            continue
        v = float((a * b).sum() / den) * (len(q) / len(idx)) ** overlap_weight
        if v > best_v:
            best_v, best_k = v, k0 + d
    if best_k is None:
        return -1.0, t
    return best_v, pose_from_shift(best_k, lr.origin, s, side)


def refine_candidate(hr: Grid, lr: Grid, c_hr, cand: Candidate, side, *, deltas, pad0,
                     min_overlap, workers=-1, max_moves=3, radius=None):
    """Stage B: pattern search over small rotations + windowed translation search."""
    hr_s = smooth_for(hr, lr.spacing)
    R, t = cand.R, cand.t
    if cand.stage == "B0":            # already scored by screen_candidates
        best = cand.score
    else:
        best, t = window_score(hr_s, lr, c_hr, R, t, side, pad0, min_overlap, workers,
                               radius=radius)
    hist = [(0.0, best)]
    for d in deltas:
        for _ in range(max_moves):
            trials = []
            for P in local_perturbations(d):
                v, tt = window_score(hr_s, lr, c_hr, P @ R, t, side, 1, min_overlap, workers,
                                     radius=radius)
                trials.append((v, P @ R, tt))
            v, Rn, tn = max(trials, key=lambda x: x[0])
            if v > best + 1e-4:
                best, R, t = v, Rn, tn
                hist.append((d, best))
            else:
                break
    return Candidate(R, t, best, "B", hist)


def screen_candidates(hr: Grid, lr: Grid, c_hr, cands, side, *, pad0, min_overlap, radius=None):
    """Stage B screen: re-score every stage-A candidate at the finer scale (no rotation
    search) -- cheap, and robust to the true pose ranking low at the coarsest scale."""
    hr_s = smooth_for(hr, lr.spacing)
    out = []
    for c in cands:
        v, t = window_score(hr_s, lr, c_hr, c.R, c.t, side, pad0, min_overlap, radius=radius)
        out.append(Candidate(c.R, t, v, "B0", [("A", c.score)]))
    return sorted(out, key=lambda c: -c.score)
