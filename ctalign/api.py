"""align_pair(): the end-to-end HR/LR alignment pipeline and its result object.

Pipeline
  1. voxel sizes resolved and cross-checked (no silent defaults)
  2. both volumes streamed once into a binned copy; reconstruction-cylinder and user masks
  3. stage A: FFT masked-NCC sweep over a rotation set x every translation (coarse)
  4. stage B: distinct candidates re-scored at 2x resolution with a small-rotation search
  5. stage C: SimpleITK multi-resolution rigid refinement from several starts (the best
     candidates plus seeded perturbations), best by a common metric evaluation
  6. similarity check (voxel-size sanity), optional similarity/affine refinement
  7. inverse-consistency check, quality metrics, verdict with explicit reasons
  8. outputs on the full HR grid written slab-wise (HR target only ever flipped losslessly)
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import platform
import time
from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    gaussian_gradient_magnitude,
)

from . import refine as rf
from .coarse import (
    Grid,
    best_other_place,
    bin2,
    distinct,
    refine_candidate,
    screen_candidates,
    sweep,
)
from .io import TiffStackWriter, Volume, binned, norm01, robust_range
from .quality import legacy_quality, nmi
from .rotations import LEGACY_ORIENTS, flip_matrix, rotation_set
from .voxel import resolve as resolve_voxel
from .voxel import stage_z_prior

VERSION = "2.0.0"


@dataclass
class AlignConfig:
    # geometry / metadata
    hr_voxel: float | None = None          # um; None = discover from metadata (required)
    lr_voxel: float | None = None
    hr_zrange: tuple | None = None         # crop HR slices [z0, z1) before alignment
    lr_zrange: tuple | None = None         # restrict the LR search to slices [z0, z1)
    hr_mask: str | None = None             # optional HR-grid mask (tif) of usable voxels
    # coarse search
    rotations: str = "axial"               # legacy | axial | full
    rot_step: float = 10.0                 # degrees between sampled rotations
    allow_mirror: bool = True              # search mirrored (improper) poses too
    init_rotation: list | None = None      # fix the rotation (3x3, zyx); search position only
    coarse_voxels: int = 36                # HR extent in voxels at stage A (stage B = 2x)
    coarse_template: str = "cylinder"      # cylinder (full HR height, v1-like) | sphere | full
    coarse_radius_frac: float = 0.6        # template radius as a fraction of the HR in-plane
                                           # inscribed radius (sphere: of the inscribed radius)
    feature: str = "intensity"             # intensity | gradient
    n_candidates: int = 24                 # stage-A candidates screened at stage B
    n_refine: int = 4                      # screened candidates given the rotation search
    min_overlap: float = 0.5               # min fraction of the HR FOV that the LR must cover
    stage_prior: bool = True               # restrict the HR centre z using scanner stage records
    prior_z_um: float | None = None        # explicit LR physical z (um) of the HR centre
    prior_tol_um: float = 150.0            # +- window around the prior
    # refinement
    metric: str = "mi"                     # mi (Mattes) | ncc
    mi_bins: int = 50
    refine: str = "rigid"                  # rigid | similarity | affine
    starts: int = 3                        # distinct coarse candidates refined
    restarts: int = 3                      # extra perturbed restarts around the best
    perturb_deg: float = 3.0
    perturb_lr_vox: float = 1.5
    iters: int = 300
    samples_per_level: int = 200_000
    max_work_voxels: int = 40_000_000
    roi_margin_lr: int = 8
    inverse_check: bool = True
    # verdict thresholds
    scale_warn: float = 0.005              # |s-1| above this -> REVIEW (voxel-size mismatch?)
    max_scale_dev: float = 0.03            # |s-1| above this -> FAIL / never applied
    agree_lr_vox: float = 0.5              # restart agreement tolerance (LR voxels, RMS)
    ic_review_lr_vox: float = 1.0
    ic_fail_lr_vox: float = 3.0
    ambiguity_margin: float = 0.1          # second place within 10% of best -> REVIEW
    min_blur_ncc: float = 0.08
    # run
    seed: int = 0
    workers: int = -1                      # FFT threads (-1 = all cores)
    reg_threads: int = 0                   # SimpleITK threads (0 = all cores)
    outputs: str = "full"                  # full | qc | none
    max_mem: str | None = "8G"             # hard bound on anonymous RSS (None = unbounded)
    slab: int = 32


@dataclass
class AlignResult:
    verdict: str
    reasons: list
    hr_to_lr: np.ndarray                   # raw HR (z,y,x um) -> raw LR (z,y,x um)
    target_to_lr: np.ndarray               # hr_target grid (z,y,x um) -> raw LR
    meta: dict
    out_dir: str | None = None
    timings: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def fov_mask(a, erode=1):
    """In-plane reconstruction cylinder: voxels that differ from the constant fill value
    found in the corners, projected over z and hole-filled. All-True if there is no fill."""
    c = np.concatenate([a[:, :2, :2].ravel(), a[:, :2, -2:].ravel(),
                        a[:, -2:, :2].ravel(), a[:, -2:, -2:].ravel()])
    fill = float(np.median(c))
    tol = 1e-3 * (float(a.max() - a.min()) + 1e-12)
    if np.mean(np.abs(c - fill) <= tol) < 0.9:
        return np.ones(a.shape, bool)
    proj = (np.abs(a - fill) > tol).mean(0) > 0.2
    proj = binary_fill_holes(proj)
    if erode:
        proj = binary_erosion(proj, iterations=erode)
    if proj.mean() < 0.05:
        return np.ones(a.shape, bool)
    return np.broadcast_to(proj[None], a.shape).copy()


def feature_map(a, kind, spacing_vox=1.0):
    if kind == "gradient":
        return gaussian_gradient_magnitude(a, 1.0).astype(np.float32)
    return a


def robust01(a, mask):
    v = a[mask] if mask is not None and mask.any() else a
    lo, hi = np.percentile(v, [0.5, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def pose_affine(R, t, c):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(t) - np.asarray(R) @ np.asarray(c)
    return M


def flip_affine(axes, n, s, off_zyx):
    """raw HR physical -> hr_target physical (crop offset removed, lossless flips)."""
    F = np.eye(4)
    F[:3, 3] = -np.asarray(off_zyx, float)
    G = np.eye(4)
    for a in axes:
        G[a, a] = -1.0
        G[a, 3] = (n[a] - 1) * s
    return G @ F


def choose_target_orient(R):
    """Legacy frame policy: the v1 orientation (id/flipX/flipZ/flipXZ) that leaves a proper
    residual with the least tilt of the z axis -- reproduces v1 hr_target for v1 poses."""
    best = None
    for name, ax in LEGACY_ORIENTS.items():
        Q = R @ flip_matrix(ax)
        if np.linalg.det(Q) < 0:
            continue
        key = Q[0, 0]
        if best is None or key > best[0] + 1e-9:
            best = (key, name, ax, Q)
    return best[1], best[2], best[3]


def hr_points(n, s, mask_fn=None, k=12):
    """Grid of points inside the HR crop (target frame, um) -- TRE/consistency probes."""
    g = [np.linspace(0.1 * (ni - 1), 0.9 * (ni - 1), k) * s for ni in n]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    if mask_fn is not None:
        P = P[mask_fn(P)]
    return P


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- pipeline
def align_pair(hr_path, lr_path, out_dir=None, config: AlignConfig | None = None, log=print):
    """Align and (optionally) write the pair; runs under the --max-mem guard."""
    from .memguard import MemGuard, parse_size
    cfg = config or AlignConfig()
    with MemGuard(parse_size(cfg.max_mem), out_dir) as g:
        res = _align_pair(hr_path, lr_path, out_dir, cfg, log, g)
    res.meta["peak_rss_anon_gib"] = g.peak / 2**30
    if out_dir is not None:
        with open(os.path.join(out_dir, "align_meta.json"), "w") as f:
            json.dump(res.meta, f, indent=2, default=_jsonable)
    log(f"[mem] peak anonymous RSS {g.peak / 2**30:.2f} GiB")
    return res


def _align_pair(hr_path, lr_path, out_dir, cfg, log, guard):
    T = {}
    t_all = time.time()
    rng = np.random.default_rng(cfg.seed)
    warnings, reasons = [], []

    # 1. voxel sizes ------------------------------------------------------------------
    s_hr, src_hr, cand_hr, w1 = resolve_voxel(hr_path, cfg.hr_voxel)
    s_lr, src_lr, cand_lr, w2 = resolve_voxel(lr_path, cfg.lr_voxel)
    warnings += w1 + w2
    for w in w1 + w2:
        log(f"[voxel] WARNING {w}")
    log(f"[voxel] HR {s_hr:.5g} um ({src_hr})  LR {s_lr:.5g} um ({src_lr})  "
        f"factor {s_lr / s_hr:.3f}")

    hr = Volume(hr_path, cfg.hr_zrange)
    lr = Volume(lr_path, cfg.lr_zrange)
    n_hr = np.array(hr.shape)
    hr_off = np.array([hr.z_offset * s_hr, 0.0, 0.0])
    lr_off_vox = np.array([lr.z_offset, 0, 0])
    ext = n_hr * s_hr
    c_hr = hr_off + (n_hr - 1) / 2.0 * s_hr
    hr_radius = 0.5 * float(np.linalg.norm(ext))
    log(f"[load] HR {tuple(n_hr)} ({hr.dtype})  LR {lr.shape} ({lr.dtype}) "
        f"z-offset {lr.z_offset}")

    # 2. binned copies + masks ------------------------------------------------------------
    t0 = time.time()
    sB_target = float(ext.max()) / (2 * cfg.coarse_voxels)
    b_lB = max(1, int(round(sB_target / s_lr)))
    s_B = b_lB * s_lr
    b_hB = max(1, int(math.floor(s_B / s_hr)))
    lrB = binned(lr, b_lB)
    lr_maskB = fov_mask(lrB)
    lrB = feature_map(robust01(lrB, lr_maskB), cfg.feature)
    lrB = robust01(lrB, lr_maskB)
    hrB = binned(hr, b_hB)
    hr_maskB = fov_mask(hrB)
    if cfg.hr_mask:
        um = Volume(cfg.hr_mask, cfg.hr_zrange)
        hr_maskB &= binned(um, b_hB)[: hrB.shape[0], : hrB.shape[1], : hrB.shape[2]] > 0.5
    hrB = robust01(feature_map(robust01(hrB, hr_maskB), cfg.feature), hr_maskB)
    # binned voxels straddling the FOV edge are part air-fill: drop them and give everything
    # outside the mask the masked mean, so interpolation never mixes in the fill value
    hr_maskB = binary_erosion(hr_maskB, iterations=1) if hr_maskB.mean() < 1 else hr_maskB
    hrB[~hr_maskB] = float(hrB[hr_maskB].mean())
    lrB[~lr_maskB] = float(lrB[lr_maskB].mean())
    lr_origin_B = (lr_off_vox + (b_lB - 1) / 2.0) * s_lr
    hr_origin_B = hr_off + (b_hB - 1) / 2.0 * s_hr
    gB_lr = Grid(lrB, s_B, lr_origin_B, lr_maskB)
    g_hr = Grid(hrB, b_hB * s_hr, hr_origin_B, hr_maskB)
    lrA, lr_maskA = bin2(lrB, lr_maskB)
    gA_lr = Grid(lrA, 2 * s_B, lr_origin_B + (s_B / 2.0), lr_maskA)
    T["load_bin_s"] = time.time() - t0
    log(f"[coarse] scales: A {2 * s_B:.1f} um (LR {lrA.shape}), B {s_B:.1f} um "
        f"(LR {lrB.shape}); HR binned x{b_hB} -> {hrB.shape}; "
        f"HR FOV mask {100 * hr_maskB.mean():.0f}%  LR FOV mask {100 * lr_maskB.mean():.0f}%")

    # 3. stage A sweep --------------------------------------------------------------------
    t0 = time.time()
    if cfg.init_rotation is not None:
        rots = [np.asarray(cfg.init_rotation, float)]
        log("[coarse] rotation fixed by init_rotation -> searching position only")
    else:
        rots = rotation_set(cfg.rotations, cfg.rot_step, cfg.allow_mirror)
    r_xy = 0.5 * 0.95 * float(min(ext[1], ext[2]))
    if cfg.coarse_template == "cylinder":
        r_tpl = (cfg.coarse_radius_frac * r_xy, 0.45 * float(ext[0]))
        r_out = math.hypot(*r_tpl)
    elif cfg.coarse_template == "sphere":
        r_tpl = cfg.coarse_radius_frac * min(0.5 * float(ext[0]), r_xy)
        r_out = r_tpl
    else:
        r_tpl, r_out = None, hr_radius
    side_A = int(math.ceil(2 * r_out / gA_lr.spacing)) + 2
    log(f"[coarse] stage A: {len(rots)} rotations ({cfg.rotations}, {cfg.rot_step} deg"
        f"{', +mirror' if cfg.allow_mirror else ''}), template {side_A}^3")
    z_prior, r_prior = cfg.prior_z_um, None
    z_src = "explicit" if z_prior is not None else None
    if z_prior is None and cfg.stage_prior:
        sp = stage_z_prior(hr_path, lr_path)
        if sp is not None:
            z_prior, r_prior = sp
            z_src = "stage metadata"
    z_window = yx_disc = None
    if z_prior is not None:
        z_window = (z_prior - cfg.prior_tol_um, z_prior + cfg.prior_tol_um)
        log(f"[prior] HR centre expected at LR z = {z_prior / s_lr:.0f} vox ({z_src}); "
            f"searching +-{cfg.prior_tol_um:.0f} um")
    if r_prior is not None:
        lr_c = ((lr.shape[1] - 1) / 2.0 * s_lr, (lr.shape[2] - 1) / 2.0 * s_lr)
        yx_disc = (lr_c, r_prior + cfg.prior_tol_um)
        log(f"[prior] HR centre within {r_prior + cfg.prior_tol_um:.0f} um of the LR axis "
            f"(stage offset {r_prior:.0f} um)")
    g_search, side_search = gA_lr, side_A
    if z_window is not None:
        # a prior bounds the search region: sweep it at the finer stage-B scale on a cropped
        # LR window. Coarser grids alias periodic lattices (measured on the cylinder 4X scan:
        # the true cell scores 0.70 at 29 um but 0.88 at 15 um, neighbouring cells 0.95/0.71)
        side_B0 = int(math.ceil(2 * r_out / s_B)) + 2
        lo = np.zeros(3, int)
        hi = np.array(gB_lr.data.shape)
        lo[0] = int(math.floor((z_window[0] - gB_lr.origin[0]) / s_B)) - side_B0 // 2 - 2
        hi[0] = int(math.ceil((z_window[1] - gB_lr.origin[0]) / s_B)) + side_B0 // 2 + 3
        if yx_disc is not None:
            (cy, cx), rr = yx_disc
            for ax, cc in ((1, cy), (2, cx)):
                lo[ax] = int(math.floor((cc - rr - gB_lr.origin[ax]) / s_B)) - side_B0 // 2 - 2
                hi[ax] = int(math.ceil((cc + rr - gB_lr.origin[ax]) / s_B)) + side_B0 // 2 + 3
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, gB_lr.data.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        g_search = Grid(np.ascontiguousarray(gB_lr.data[sl]), s_B, gB_lr.origin + lo * s_B,
                        np.ascontiguousarray(gB_lr.mask[sl]))
        side_search = side_B0
        log(f"[coarse] prior window searched at {s_B:.1f} um: LR crop {g_search.data.shape}")
    candA = sweep(g_hr, g_search, c_hr, rots, side_search, min_overlap=cfg.min_overlap, log=log,
                  workers=cfg.workers, radius=r_tpl, z_window=z_window, yx_disc=yx_disc)
    if not candA:
        raise RuntimeError("coarse search found no valid placement (check overlap/masks)")
    topA = distinct(candA, cfg.n_candidates, 3 * g_search.spacing, 2 * cfg.rot_step)
    otherA = best_other_place(candA, topA[0], hr_radius)
    T["stage_A_s"] = time.time() - t0
    for c in topA[:5]:
        log(f"[coarse]   A cand NCC={c.score:.3f}  centre LR vox="
            f"{np.round(c.t / s_lr).astype(int).tolist()}  det={np.linalg.det(c.R):+.0f}")
    log(f"[coarse] best A {topA[0].score:.3f}; best elsewhere {otherA:.3f}  "
        f"({T['stage_A_s']:.0f}s)")

    # 4. stage B ---------------------------------------------------------------------------
    t0 = time.time()
    side_B = int(math.ceil(2 * r_out / s_B)) + 2
    d0 = cfg.rot_step / 2.0 if cfg.init_rotation is None else 2.0
    deltas = [d0, d0 / 2, d0 / 4]
    screened = screen_candidates(g_hr, gB_lr, c_hr, topA, side_B, pad0=3,
                                 min_overlap=cfg.min_overlap, radius=r_tpl)
    keepB = distinct(screened, cfg.n_refine, 3 * s_B, 2 * cfg.rot_step)
    candB = [refine_candidate(g_hr, gB_lr, c_hr, c, side_B, deltas=deltas, pad0=4,
                              min_overlap=cfg.min_overlap, workers=cfg.workers, radius=r_tpl)
             for c in keepB]
    candB.sort(key=lambda c: -c.score)
    otherB_screen = best_other_place(screened, candB[0], hr_radius)
    otherB = max(best_other_place(candB, candB[0], hr_radius), otherB_screen)
    T["stage_B_s"] = time.time() - t0
    for c in candB:
        log(f"[coarse]   B cand NCC={c.score:.3f}  centre LR vox="
            f"{np.round(c.t / s_lr).astype(int).tolist()}")
    log(f"[coarse] best B {candB[0].score:.3f}; best elsewhere {otherB:.3f} "
        f"({T['stage_B_s']:.0f}s)")
    del lrB, lrA

    # 5. working grids + rigid restarts ----------------------------------------------------
    t0 = time.time()
    best0 = candB[0]
    orient_name, orient_axes, _ = choose_target_orient(best0.R)
    G = flip_affine(orient_axes, n_hr, s_hr, hr_off)          # raw -> target
    Gi = np.linalg.inv(G)
    b_hw = max(1, int(math.ceil((np.prod(n_hr) / cfg.max_work_voxels) ** (1 / 3))))
    # fixed + masks + pyramid/smoothing copies + LR ROI and resampled copies (float32)
    guard.check_estimate("registration working set",
                         10 * 4 * np.prod(n_hr) / b_hw ** 3 + 2 * gB_lr.data.nbytes)
    s_w = b_hw * s_hr
    hw = binned(hr, b_hw)
    nb = np.array(hw.shape)
    hw_mask = fov_mask(hw)
    if cfg.hr_mask:
        hw_mask &= binned(Volume(cfg.hr_mask, cfg.hr_zrange), b_hw)[: nb[0], : nb[1], : nb[2]] > 0.5
    hw = robust01(hw, hw_mask)
    origin_t = np.full(3, (b_hw - 1) / 2.0 * s_hr)
    for a in orient_axes:
        hw = np.flip(hw, a)
        hw_mask = np.flip(hw_mask, a)
        origin_t[a] = (n_hr[a] - 1 - (nb[a] - 1) * b_hw - (b_hw - 1) / 2.0) * s_hr
    hw, hw_mask = np.ascontiguousarray(hw), np.ascontiguousarray(hw_mask)
    fixed = rf.to_sitk(hw, s_w, origin_t)
    fmask = rf.to_sitk(hw_mask.astype(np.uint8), s_w, origin_t)
    b_lw = max(1, int(math.floor(s_w / s_lr)))
    s_lw = b_lw * s_lr

    def target_box_lr(Mt, margin_vox):
        """LR raw voxel box covering the HR target mapped by Mt (+margin), clipped."""
        cn = np.array(np.meshgrid(*[[0, (n - 1) * s_hr] for n in n_hr], indexing="ij"))
        cn = cn.reshape(3, -1).T
        q = (np.c_[cn, np.ones(8)] @ Mt.T)[:, :3] / s_lr - lr_off_vox
        lo = np.maximum(np.floor(q.min(0)).astype(int) - margin_vox, 0)
        hi = np.minimum(np.ceil(q.max(0)).astype(int) + 1 + margin_vox, lr.shape)
        return lo, hi

    roi_cache = {}

    def moving_for(Mt):
        lo, hi = target_box_lr(Mt, cfg.roi_margin_lr + int(math.ceil(cfg.perturb_lr_vox)) + 4)
        key = (tuple(lo // 16), tuple(hi // 16))
        if key not in roi_cache:
            box = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            a = binned(lr, b_lw, box)
            m = fov_mask(a) if a.size else np.ones(a.shape, bool)
            a = robust01(a, m)
            org = (lo + lr_off_vox + (b_lw - 1) / 2.0) * s_lr
            roi_cache[key] = (rf.to_sitk(a, s_lw, org),
                              rf.to_sitk(m.astype(np.uint8), s_lw, org), (lo, hi))
        return roi_cache[key]

    pts = hr_points(n_hr, s_hr)                                  # target-frame probes
    starts = []
    for c in candB[: max(1, cfg.starts)]:
        starts.append(("cand", pose_affine(c.R, c.t, c_hr) @ Gi))
    M_best0 = starts[0][1]
    for _ in range(cfg.restarts):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = math.radians(rng.uniform(-cfg.perturb_deg, cfg.perturb_deg))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        dR = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
        P = np.eye(4)
        P[:3, :3] = dR
        ctr = (M_best0 @ np.r_[c_hr - hr_off, 1])[:3]
        P[:3, 3] = ctr - dR @ ctr + rng.uniform(-1, 1, 3) * cfg.perturb_lr_vox * s_lr
        starts.append(("perturb", P @ M_best0))
    levels = ((4, 2, 1), (2, 1, 0))
    runs = []
    for i, (kind, M0) in enumerate(starts):
        mov, mmask, box = moving_for(M0)
        t1 = time.time()
        try:
            r = rf.register(fixed, mov, M0, cfg, "rigid", levels, fmask, mmask)
        except RuntimeError as e:
            log(f"[refine] start {i} ({kind}) failed: {str(e).splitlines()[0][:120]}")
            continue
        r.update(kind=kind, start=i, box=box, secs=time.time() - t1)
        # ensure metrics comparable: evaluate everyone on the best start's moving image later
        runs.append(r)
        log(f"[refine] start {i} ({kind}): metric {r['metric']:.4f}  iters {r['iters']}  "
            f"({r['secs']:.0f}s)")
    if not runs:
        raise RuntimeError("all refinement starts failed")
    # common evaluation on one moving ROI per result (its own), lower is better
    runs.sort(key=lambda r: r["metric"])
    best = runs[0]
    for r in runs:
        r["rms_to_best_um"], r["max_to_best_um"] = rf.displacement_rms(r["M"], best["M"], pts)
    agree = [r for r in runs if r["rms_to_best_um"] <= cfg.agree_lr_vox * s_lr]
    T["stage_C_s"] = time.time() - t0
    log(f"[refine] {len(agree)}/{len(runs)} starts agree with the best within "
        f"{cfg.agree_lr_vox} LR voxel RMS")

    # 6. similarity check / optional similarity-affine refinement ---------------------------
    t0 = time.time()
    mov, mmask, roi_box = moving_for(best["M"])
    M_final, final_kind = best["M"], "rigid"
    sim = None
    try:
        sim = rf.register(fixed, mov, best["M"], cfg, "similarity", ((2, 1), (1, 0)), fmask, mmask)
        scale = sim["scale"]
    except RuntimeError as e:
        scale = float("nan")
        warnings.append(f"similarity check failed: {e}")
    log(f"[scale] similarity scale {scale:.5f} -> implied LR voxel {s_lr * scale:.5g} um "
        f"(given {s_lr:.5g})")
    aff = None
    if cfg.refine == "similarity" and sim is not None:
        if abs(scale - 1) <= cfg.max_scale_dev:
            M_final, final_kind = sim["M"], "similarity"
        else:
            reasons.append(f"FAIL: similarity scale {scale:.4f} beyond +-{cfg.max_scale_dev}")
    elif cfg.refine == "affine":
        try:
            aff = rf.register(fixed, mov, (sim or best)["M"], cfg, "affine", ((2, 1), (1, 0)),
                              fmask, mmask)
            sv = np.linalg.svd(aff["M"][:3, :3], compute_uv=False)
            if np.all(np.abs(sv - 1) <= cfg.max_scale_dev):
                M_final, final_kind = aff["M"], "affine"
            else:
                reasons.append(f"FAIL: affine singular values {np.round(sv, 4).tolist()} "
                               f"beyond +-{cfg.max_scale_dev}")
        except RuntimeError as e:
            reasons.append(f"FAIL: affine refinement failed: {e}")
    T["scale_s"] = time.time() - t0

    # 7. inverse consistency -------------------------------------------------------------
    t0 = time.time()
    ic = None
    if cfg.inverse_check:
        try:
            Mi0 = np.linalg.inv(M_final)
            rev = rf.register(mov, fixed, Mi0, cfg, "rigid" if final_kind == "rigid" else
                              ("similarity" if final_kind == "similarity" else "affine"),
                              ((2, 1), (1, 0)), mmask, fmask)
            comp = rev["M"] @ M_final
            ic = rf.displacement_rms(comp, np.eye(4), pts)
            log(f"[inverse] forward-reverse RMS {ic[0]:.2f} um "
                f"({ic[0] / s_lr:.2f} LR vox), max {ic[1]:.2f} um")
        except RuntimeError as e:
            warnings.append(f"inverse-consistency check failed: {e}")
    T["inverse_s"] = time.time() - t0

    # 8. quality on the working grid --------------------------------------------------------
    t0 = time.time()
    lr_w = sitk.GetArrayFromImage(rf.resample(mov, fixed, M_final))
    ones = sitk.Cast(mmask, sitk.sitkFloat32)
    ov = sitk.GetArrayFromImage(rf.resample(ones, fixed, M_final, sitk.sitkNearestNeighbor))
    ov = (ov > 0.5) & hw_mask
    blur = 0.52 * s_lr / s_w
    n1 = max(1, int(round(1.25 * s_lr / s_w)))
    n2 = max(n1 + 1, int(round(2.5 * s_lr / s_w)))
    q = legacy_quality(hw, lr_w, ov.astype(np.float32), blur, (n1, n2))
    q["nmi"] = nmi(gaussian_filter(hw, blur), lr_w, ov)
    overlap_pct = 100.0 * float(ov.sum()) / max(1, int(hw_mask.sum()))
    T["quality_s"] = time.time() - t0

    # 9. verdict -------------------------------------------------------------------------
    fail, review = [], []
    if overlap_pct < 100 * cfg.min_overlap:
        fail.append(f"LR covers only {overlap_pct:.0f}% of the HR FOV (< {100 * cfg.min_overlap:.0f}%)")
    if q["ncc_blur_matched"] < cfg.min_blur_ncc:
        fail.append(f"blur-matched NCC {q['ncc_blur_matched']:.3f} < {cfg.min_blur_ncc}")
    if q["legacy_verdict"] == "FAIL":
        fail.append(f"not a local optimum: nudging the LR improves the fit "
                    f"(min drop {q['peak_min_drop']:+.3f})")
    elif not q["locked"]:
        review.append(f"peak-sharpness not locked (base {q['peak_base_ncc']:.3f}, "
                      f"min drop {q['peak_min_drop']:+.3f})")
    if not math.isnan(scale):
        if abs(scale - 1) > cfg.max_scale_dev:
            fail.append(f"scale {scale:.4f}: voxel sizes inconsistent by "
                        f"{100 * (scale - 1):+.2f}% (check --hr-voxel/--lr-voxel)")
        elif abs(scale - 1) > cfg.scale_warn and final_kind == "rigid":
            review.append(f"scale {scale:.4f}: voxel sizes look off by {100 * (scale - 1):+.2f}% "
                          f"(implied LR voxel {s_lr * scale:.5g} um); consider --refine "
                          f"similarity or fixing the metadata")
    if ic is not None:
        if ic[0] > cfg.ic_fail_lr_vox * s_lr:
            fail.append(f"inverse consistency {ic[0] / s_lr:.2f} LR vox RMS")
        elif ic[0] > cfg.ic_review_lr_vox * s_lr:
            review.append(f"inverse consistency {ic[0] / s_lr:.2f} LR vox RMS")
    if len(runs) >= 3 and len(agree) < 2:
        review.append(f"restarts disagree: only {len(agree)}/{len(runs)} converge to the best")
    if otherB > -1 and otherB >= candB[0].score * (1 - cfg.ambiguity_margin):
        review.append(f"ambiguous placement: another location scores {otherB:.3f} vs "
                      f"{candB[0].score:.3f} (multi-sample mount? restrict --lr-zrange)")
    disagree = len(runs) >= 3 and len(agree) < 2
    ambiguous = otherB > -1 and otherB >= candB[0].score * (1 - cfg.ambiguity_margin)
    if not q["locked"] and (disagree or ambiguous):
        fail.append("independent warnings coincide: no locked optimum and "
                    + ("restarts disagree" if disagree else "another placement scores as well"))
    reasons += [f"FAIL: {x}" for x in fail] + [f"REVIEW: {x}" for x in review]
    verdict = "FAIL" if any(r.startswith("FAIL") for r in reasons) else \
        "REVIEW" if reasons else "PASS"
    confidence = float(np.clip(
        0.4 * min(1.0, q["peak_min_drop"] / 0.05) + 0.2 * (len(agree) / max(1, len(runs)))
        + 0.2 * (1.0 if ic is None else max(0.0, 1 - ic[0] / (cfg.ic_fail_lr_vox * s_lr)))
        + 0.2 * max(0.0, 1 - max(otherB, 0) / max(candB[0].score, 1e-6)), 0, 1))

    # 10. assemble meta ---------------------------------------------------------------------
    M_raw = M_final @ G
    Q = M_final[:3, :3] / np.cbrt(abs(np.linalg.det(M_final[:3, :3])))
    angle_z = math.degrees(math.atan2(Q[1, 2], Q[2, 2]))     # residual in-plane angle
    center_lr = (M_raw @ np.r_[c_hr, 1])[:3] / s_lr
    meta = dict(
        tool="ctalign", version=VERSION, git_sha=os.environ.get("CTALIGN_GIT_SHA"),
        python=platform.python_version(),
        sitk=sitk.Version_VersionString(), host=platform.node(),
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        hr_path=os.path.abspath(hr_path), lr_path=os.path.abspath(lr_path),
        config=dataclasses.asdict(cfg),
        hr_voxel_um=s_hr, lr_voxel_um=s_lr, factor=s_lr / s_hr,
        voxel_sources=dict(hr=dict(used=src_hr, candidates=cand_hr),
                           lr=dict(used=src_lr, candidates=cand_lr)),
        hr_shape=n_hr.tolist(), lr_shape=list(lr.shape), hr_z_offset=hr.z_offset,
        lr_z_offset=lr.z_offset, grid_shape=n_hr.tolist(),
        derived=dict(s_A=2 * s_B, s_B=s_B, coarse_template_radius_um=r_tpl, b_lr_B=b_lB, b_hr_B=b_hB, side_A=side_A,
                     side_B=side_B, n_rotations=len(rots), b_hr_work=b_hw, b_lr_work=b_lw,
                     work_spacing_um=s_w, work_shape=nb.tolist(), stageB_deltas=deltas,
                     levels=levels),
        orient=orient_name, angle_deg=angle_z,
        lr_crop_box=dict(z0=int(roi_box[0][0] + lr.z_offset), z1=int(roi_box[1][0] + lr.z_offset),
                         y0=int(roi_box[0][1]), y1=int(roi_box[1][1]),
                         x0=int(roi_box[0][2]), x1=int(roi_box[1][2])),
        center_lr=center_lr.tolist(),
        prior_z_um=z_prior, prior_inplane_offset_um=r_prior, prior_source=z_src,
        coarse_ncc=topA[0].score, coarse_ncc_elsewhere=otherA,
        fine_ncc=candB[0].score, fine_ncc_elsewhere=otherB,
        candidates=[dict(stage="B", ncc=c.score, R=c.R, t=c.t, det=float(np.linalg.det(c.R)))
                    for c in candB],
        restarts=[dict(kind=r["kind"], metric=r["metric"], iters=r["iters"], stop=r["stop"],
                       rms_to_best_um=r["rms_to_best_um"], max_to_best_um=r["max_to_best_um"],
                       secs=r["secs"], M=r["M"]) for r in runs],
        restarts_agree=len(agree), restarts_total=len(runs),
        similarity_scale=scale, implied_lr_voxel_um=s_lr * scale if not math.isnan(scale) else None,
        affine_singular_values=(np.linalg.svd(aff["M"][:3, :3], compute_uv=False).tolist()
                                if aff else None),
        transform_kind=final_kind,
        inverse_consistency_rms_um=ic[0] if ic else None,
        inverse_consistency_max_um=ic[1] if ic else None,
        postreg_metric=best["metric"],
        postreg_MI=-best["metric"] if cfg.metric == "mi" else None,
        overlap_pct=overlap_pct, **{k: v for k, v in q.items()},
        confidence=confidence, verdict=verdict, reasons=reasons, warnings=warnings,
        hr_to_lr_affine_zyx_um=M_raw, target_to_lr_affine_zyx_um=M_final,
        hr_target_flip_axes=list(orient_axes),
        timings=T,
    )
    log(f"[verdict] {verdict}  confidence {confidence:.2f}  blur-NCC {q['ncc_blur_matched']:.3f}"
        f"  NMI {q['nmi']:.3f}  overlap {overlap_pct:.0f}%")
    for r in reasons:
        log(f"[verdict]   {r}")

    # 11. outputs --------------------------------------------------------------------------
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        if cfg.outputs in ("full", "qc"):
            from .qc import save_qc
            lines = [f"verdict {verdict}  conf {confidence:.2f}",
                     f"HR {s_hr:.4g} um  LR {s_lr:.4g} um  x{s_lr / s_hr:.3f}",
                     f"orient {orient_name}  kind {final_kind}",
                     f"coarse {topA[0].score:.3f} (else {otherA:.3f})",
                     f"stageB {candB[0].score:.3f} (else {otherB:.3f})",
                     f"blurNCC {q['ncc_blur_matched']:.3f}  NMI {q['nmi']:.3f}",
                     f"peak min drop {q['peak_min_drop']:+.3f}  locked {q['locked']}",
                     f"restarts {len(agree)}/{len(runs)} agree",
                     f"scale {scale:.4f}",
                     f"inverse {('%.2f LR vox' % (ic[0] / s_lr)) if ic else 'n/a'}",
                     f"overlap {overlap_pct:.0f}%"] + [r[:60] for r in reasons]
            save_qc(hw, lr_w, ov.astype(np.float32), os.path.join(out_dir, "align_qc.png"),
                    blur, f"ctalign {os.path.basename(out_dir.rstrip('/'))}: {verdict}", lines)
        if cfg.outputs == "full":
            lo, hi = target_box_lr(M_final, 3)
            guard.check_estimate("full-resolution output (native LR window + slabs)",
                                 np.prod(hi - lo) * (np.dtype(lr.dtype).itemsize + 1) * 1.2
                                 + 8 * cfg.slab * n_hr[1] * n_hr[2] * 4)
            meta["output_norm"] = write_full_outputs(hr, lr, M_final, orient_axes, s_hr, s_lr,
                                                     lr_off_vox, out_dir, cfg.slab, log)
        tr = sitk.AffineTransform(3)
        tr.SetMatrix(tuple(M_final[:3, :3][::-1, ::-1].ravel()))
        tr.SetTranslation(tuple(M_final[:3, 3][::-1]))
        sitk.WriteTransform(tr, os.path.join(out_dir, "hr_to_lr.tfm"))
        T["outputs_s"] = time.time() - t0
        T["total_s"] = time.time() - t_all
        with open(os.path.join(out_dir, "align_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=_jsonable)
        flag = os.path.join(out_dir, "ALIGN_FAILED")
        if verdict == "FAIL":
            with open(flag, "w") as f:
                f.write("\n".join(reasons) + "\n")
        elif os.path.exists(flag):
            os.remove(flag)
        log(f"[out] {out_dir}")
    T["total_s"] = time.time() - t_all
    hr.close()
    lr.close()
    return AlignResult(verdict, reasons, M_raw, M_final, meta, out_dir, T)


def write_full_outputs(hr, lr, M_t, flip_axes, s_hr, s_lr, lr_off_vox, out_dir, slab, log):
    """hr_target / lr_input / overlap_mask on the full HR grid, streamed in z-slabs."""
    n = np.array(hr.shape)
    hlo, hhi = robust_range(hr)
    cn = np.array(np.meshgrid(*[[0, (k - 1) * s_hr] for k in n], indexing="ij")).reshape(3, -1).T
    q = (np.c_[cn, np.ones(8)] @ M_t.T)[:, :3] / s_lr - lr_off_vox
    lo = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(q.max(0)).astype(int) + 3, lr.shape)
    roi = lr.read(lo[0], hi[0], slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    llo, lhi = np.percentile(roi[:: max(1, roi.shape[0] // 64)], [0.5, 99.5])
    org = (lo + lr_off_vox) * s_lr
    mov = rf.to_sitk(roi, s_lr, org)
    del roi                                    # sitk holds its own copy
    ones = sitk.Image(mov.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(mov)
    w_h = TiffStackWriter(os.path.join(out_dir, "hr_target.tif"))
    w_l = TiffStackWriter(os.path.join(out_dir, "lr_input.tif"))
    w_m = TiffStackWriter(os.path.join(out_dir, "overlap_mask.tif"))
    for z0 in range(0, n[0], slab):
        z1 = min(n[0], z0 + slab)
        if 0 in flip_axes:
            a = hr.read(n[0] - z1, n[0] - z0)[::-1]
        else:
            a = hr.read(z0, z1)
        for ax in flip_axes:
            if ax != 0:
                a = np.flip(a, ax)
        w_h.write(norm01(a, hlo, hhi))
        ref = rf.to_sitk(np.zeros((z1 - z0, n[1], n[2]), np.float32), s_hr,
                         np.array([z0 * s_hr, 0.0, 0.0]))
        lr_s = sitk.GetArrayFromImage(rf.resample(mov, ref, M_t))
        m_s = sitk.GetArrayFromImage(rf.resample(ones, ref, M_t, sitk.sitkNearestNeighbor))
        w_l.write(norm01(lr_s, llo, lhi))
        w_m.write((m_s > 0.5).astype(np.float32))
    for w in (w_h, w_l, w_m):
        w.close()
    log(f"[out] full-resolution pair written ({n.tolist()})")
    return dict(hr_lo=hlo, hr_hi=hhi, lr_lo=float(llo), lr_hi=float(lhi),
                lr_read_box=[lo.tolist(), hi.tolist()])
