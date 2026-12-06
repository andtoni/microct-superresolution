"""Synthetic LR scans with a known pose, made from a real HR volume.

The LR is simulated by the forward model: rigid (optionally mirrored) placement, a Gaussian
system PSF plus detector area-averaging (sigma^2 = (psf*s_lr)^2 + (s_lr^2 - s_hr^2)/12),
trilinear sampling on the LR grid, a gamma/gain/offset contrast change between objectives,
then Poisson-like and Gaussian noise. The aligner receives only the central part of the HR
(``hr_view``) with a circular FOV -- the LR sees the surrounding sample, as a real overview
scan does. Optional decoys (other samples on the same mount) are placed elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace, map_coordinates


@dataclass
class Case:
    hr_view: np.ndarray
    lr: np.ndarray
    s_hr: float
    s_lr: float
    M_true: np.ndarray            # hr_view raw physical -> LR physical (z,y,x um)
    info: dict = field(default_factory=dict)


def circular_fov(vol, frac=0.98):
    z, y, x = vol.shape
    yy, xx = np.ogrid[:y, :x]
    r = frac * min(y, x) / 2.0
    m = ((yy - (y - 1) / 2) ** 2 + (xx - (x - 1) / 2) ** 2) <= r * r
    out = vol.copy()
    out[:, ~m] = 0.0
    return out


def render(lr, src, s_src, M_src_to_lr, s_lr, psf_lr, value_fn=None):
    """Splat ``src`` (physical frame of its own raw grid) into ``lr`` in place."""
    sig = np.sqrt((psf_lr * s_lr) ** 2 + max(0.0, s_lr ** 2 - s_src ** 2) / 12.0) / s_src
    sb = gaussian_filter(src.astype(np.float32), sig)
    Mi = np.linalg.inv(M_src_to_lr)
    cn = np.array(np.meshgrid(*[[0, (n - 1) * s_src] for n in src.shape], indexing="ij"))
    cn = cn.reshape(3, -1).T
    q = (np.c_[cn, np.ones(8)] @ M_src_to_lr.T)[:, :3] / s_lr
    lo = np.maximum(np.floor(q.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(q.max(0)).astype(int) + 1, lr.shape)
    if np.any(hi <= lo):
        return
    g = np.stack(np.meshgrid(*[np.arange(a, b) * s_lr for a, b in zip(lo, hi, strict=True)],
                             indexing="ij"), 0).reshape(3, -1)
    src_pts = (Mi[:3, :3] @ g + Mi[:3, 3:4]) / s_src
    v = map_coordinates(sb, src_pts, order=1, cval=np.nan).reshape(hi - lo)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    cur = lr[sl]
    lr[sl] = np.where(np.isnan(v), cur, v)


def pose(R, centre_lr_um, c_hr_um):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(centre_lr_um) - R @ np.asarray(c_hr_um)
    return M


def make_case(hr_big, s_hr, s_lr, R, lr_shape, centre_frac=(0.5, 0.5, 0.5), view_frac=0.66,
              psf_lr=0.6, gamma=0.8, gain=0.7, offset=0.12, noise=0.03, poisson=200.0,
              decoys=(), phase_edges=0.0, seed=0):
    """hr_big: normalised [0,1] HR context volume. Returns a Case."""
    rng = np.random.default_rng(seed)
    n = np.array(hr_big.shape)
    vn = (n * view_frac).astype(int)
    v0 = (n - vn) // 2
    view = hr_big[v0[0]:v0[0] + vn[0], v0[1]:v0[1] + vn[1], v0[2]:v0[2] + vn[2]]
    c_big = (n - 1) / 2.0 * s_hr
    centre = np.asarray(centre_frac) * (np.asarray(lr_shape) - 1) * s_lr
    M_big = pose(R, centre, c_big)
    air = float(np.percentile(hr_big, 2))
    lr = np.full(lr_shape, air, np.float32)
    for (d_vol, d_R, d_centre_frac) in decoys:
        dc = np.asarray(d_centre_frac) * (np.asarray(lr_shape) - 1) * s_lr
        render(lr, d_vol, s_hr, pose(d_R, dc, (np.array(d_vol.shape) - 1) / 2 * s_hr), s_lr, psf_lr)
    render(lr, hr_big, s_hr, M_big, s_lr, psf_lr)
    lr = np.clip(lr, 0, 1) ** gamma * gain + offset
    if poisson:
        lr = rng.poisson(np.clip(lr, 0, None) * poisson).astype(np.float32) / poisson
    lr = (lr + noise * rng.standard_normal(lr.shape)).astype(np.float32)
    # the HR the aligner sees: central view, circular FOV, optional phase-contrast fringes
    hv = view.astype(np.float32)
    if phase_edges:
        hv = np.clip(hv - phase_edges * gaussian_laplace(hv, 1.0), 0, 1)
    hv = circular_fov(hv)
    # view raw physical -> big raw physical is a shift by v0*s_hr
    Sh = np.eye(4)
    Sh[:3, 3] = v0 * s_hr
    return Case(hv, lr, s_hr, s_lr, M_big @ Sh,
                dict(view_origin=v0.tolist(), lr_shape=list(lr_shape), R=R.tolist(),
                     centre_frac=list(centre_frac), psf_lr=psf_lr, noise=noise,
                     poisson=poisson, gamma=gamma, phase_edges=phase_edges,
                     n_decoys=len(decoys)))


def random_rotation(rng, kind, max_tilt_deg=8.0):
    from .rotations import flip_matrix, rot_axis, signed_permutations
    zr = rot_axis(0, rng.uniform(0, 360))
    tilt = rot_axis(1, rng.uniform(-max_tilt_deg, max_tilt_deg)) @ \
        rot_axis(2, rng.uniform(-max_tilt_deg, max_tilt_deg))
    if kind == "legacy":            # inside the v1 search space: z-rotation (+flipX)
        return zr @ (flip_matrix((2,)) if rng.random() < 0.5 else np.eye(3))
    if kind == "tilt":
        return tilt @ zr
    if kind == "reslice":           # a 90-degree axis swap (z not preserved) + tilt
        perms = [p for p in signed_permutations() if abs(p[0, 0]) < 0.5]
        return tilt @ zr @ perms[rng.integers(len(perms))]
    if kind == "so3":
        q = rng.normal(size=4)
        from .rotations import quat_to_matrix
        return quat_to_matrix(q)
    raise ValueError(kind)
