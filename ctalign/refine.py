"""Intensity-based refinement with SimpleITK: multi-resolution rigid -> similarity/affine.

Affines are 4x4 matrices on (z, y, x) micrometre coordinates mapping the fixed (HR target)
frame to the moving (raw LR) frame -- the same direction SimpleITK uses.

Memory: the ITKv4 metrics precompute a full gradient image (3 doubles per voxel) unless told
not to; on a 1e9-voxel moving image that alone is ~24 GB, which is what pushed the v1 tool
into swap/OOM. Both gradient filters are switched off here and the images are binned to at
most ``max_work_voxels`` before registration.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def to_sitk(arr, spacing, origin_zyx):
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr))
    img.SetSpacing((float(spacing),) * 3)
    img.SetOrigin(tuple(float(v) for v in np.asarray(origin_zyx)[::-1]))
    return img


def image_center_zyx(img):
    size = np.array(img.GetSize(), float)
    c = img.TransformContinuousIndexToPhysicalPoint(tuple((size - 1) / 2.0))
    return np.array(c)[::-1]


def affine_of(tr) -> np.ndarray:
    """Exact 4x4 (z,y,x) affine of any linear sitk transform, via point images."""
    p0 = np.array(tr.TransformPoint((0.0, 0.0, 0.0)))
    cols = [np.array(tr.TransformPoint(tuple(e))) - p0 for e in np.eye(3)]
    a_xyz = np.stack(cols, 1)
    m = np.eye(4)
    m[:3, :3] = a_xyz[::-1, ::-1]
    m[:3, 3] = p0[::-1]
    return m


def build_transform(M, center_zyx, kind="rigid"):
    a = M[:3, :3][::-1, ::-1]
    b = M[:3, 3][::-1]
    c = np.asarray(center_zyx)[::-1]
    if kind == "rigid":
        u, _, vt = np.linalg.svd(a)
        tr = sitk.Euler3DTransform()
        tr.SetCenter(tuple(c))
        tr.SetMatrix(tuple((u @ vt).ravel()))
    elif kind == "similarity":
        u, sv, vt = np.linalg.svd(a)
        tr = sitk.Similarity3DTransform()
        tr.SetCenter(tuple(c))
        tr.SetMatrix(tuple((u @ vt).ravel()))
        tr.SetScale(float(np.cbrt(np.prod(sv))))
    elif kind == "affine":
        tr = sitk.AffineTransform(3)
        tr.SetCenter(tuple(c))
        tr.SetMatrix(tuple(a.ravel()))
    else:
        raise ValueError(kind)
    lin = np.array(tr.GetMatrix()).reshape(3, 3)
    tr.SetTranslation(tuple(b + lin @ c - c))
    return tr


def method(cfg, fixed, levels, fixed_mask=None, moving_mask=None):
    shrink, sigmas = levels
    r = sitk.ImageRegistrationMethod()
    if cfg.metric == "mi":
        r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=cfg.mi_bins)
    elif cfg.metric == "ncc":
        r.SetMetricAsCorrelation()
    else:
        raise ValueError(cfg.metric)
    r.SetMetricUseFixedImageGradientFilter(False)
    r.SetMetricUseMovingImageGradientFilter(False)
    nvox = np.prod(fixed.GetSize())
    pct = [float(min(1.0, cfg.samples_per_level / max(1.0, nvox / s ** 3))) for s in shrink]
    r.SetMetricSamplingStrategy(r.RANDOM)
    # seed 0 is sitkWallClock (non-reproducible) in SimpleITK, so offset the user seed
    r.SetMetricSamplingPercentagePerLevel(pct, int(cfg.seed) + 1)
    r.SetInterpolator(sitk.sitkLinear)
    if cfg.reg_threads > 0:
        r.SetNumberOfThreads(int(cfg.reg_threads))
    r.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=cfg.iters,
        gradientMagnitudeTolerance=1e-6)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel(list(shrink))
    sp = fixed.GetSpacing()[0]
    r.SetSmoothingSigmasPerLevel([s * sp for s in sigmas])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    if fixed_mask is not None:
        r.SetMetricFixedMask(fixed_mask)
    if moving_mask is not None:
        r.SetMetricMovingMask(moving_mask)
    return r


def register(fixed, moving, M0, cfg, kind="rigid", levels=((4, 2, 1), (2, 1, 0)),
             fixed_mask=None, moving_mask=None):
    """Returns dict(M, metric, iters, stop, scale)."""
    tr = build_transform(M0, image_center_zyx(fixed), kind)
    r = method(cfg, fixed, levels, fixed_mask, moving_mask)
    r.SetInitialTransform(tr, inPlace=True)
    r.Execute(fixed, moving)
    out = dict(M=affine_of(tr), iters=int(r.GetOptimizerIteration()),
               stop=r.GetOptimizerStopConditionDescription(),
               metric=evaluate(fixed, moving, affine_of(tr), cfg, fixed_mask, moving_mask))
    if kind == "similarity":
        out["scale"] = float(tr.GetScale())
    return out


def evaluate(fixed, moving, M, cfg, fixed_mask=None, moving_mask=None):
    """Metric at the finest level with a fixed sample set -- comparable across restarts."""
    tr = sitk.AffineTransform(3)
    tr.SetMatrix(tuple(M[:3, :3][::-1, ::-1].ravel()))
    tr.SetTranslation(tuple(M[:3, 3][::-1]))
    r = method(cfg, fixed, ((1,), (0,)), fixed_mask, moving_mask)
    r.SetInitialTransform(tr, inPlace=False)
    try:
        return float(r.MetricEvaluate(fixed, moving))
    except RuntimeError:
        return float("inf")


def resample(moving, fixed, M, interp=sitk.sitkLinear, default=0.0, pixel=sitk.sitkFloat32):
    tr = sitk.AffineTransform(3)
    tr.SetMatrix(tuple(M[:3, :3][::-1, ::-1].ravel()))
    tr.SetTranslation(tuple(M[:3, 3][::-1]))
    return sitk.Resample(moving, fixed, tr, interp, default, pixel)


def displacement_rms(M1, M2, pts_zyx):
    p = np.c_[pts_zyx, np.ones(len(pts_zyx))]
    d = (p @ M1.T)[:, :3] - (p @ M2.T)[:, :3]
    n = np.linalg.norm(d, axis=1)
    return float(np.sqrt((n ** 2).mean())), float(n.max())
