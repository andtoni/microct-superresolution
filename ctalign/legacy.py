"""Reconstruct the full raw-HR -> raw-LR affine of a v1 ``align_pair.py`` result.

v1 stores its transform relative to an intermediate frame (the LR crop box, de-rotated with
``scipy.ndimage.rotate(..., reshape=True)``), so the ``.tfm`` alone does not map raw LR. This
module composes: raw HR -> lossless flips (hr_target) -> Euler3D (.tfm) -> de-rotated LR crop
-> rotate back -> crop offset -> raw LR. Used for the regression tests and benchmarks.
"""
from __future__ import annotations

import math

import numpy as np

from .rotations import LEGACY_ORIENTS


def read_tfm(path):
    params = fixed = None
    for line in open(path):
        if line.startswith("Parameters:"):
            params = [float(v) for v in line.split()[1:]]
        elif line.startswith("FixedParameters:"):
            fixed = [float(v) for v in line.split()[1:]]
    return params, fixed


def euler_affine_xyz(params, fixed):
    """ITK Euler3DTransform (ZXY order, ComputeZYX off) -> 4x4 on (x,y,z)."""
    import SimpleITK as sitk
    t = sitk.Euler3DTransform()
    t.SetCenter(tuple(fixed[:3]))
    t.SetRotation(*params[:3])
    t.SetTranslation(tuple(params[3:6]))
    if len(fixed) > 3 and fixed[3]:
        t.SetComputeZYX(True)
    p0 = np.array(t.TransformPoint((0.0, 0.0, 0.0)))
    cols = [np.array(t.TransformPoint(tuple(e))) - p0 for e in np.eye(3)]
    m = np.eye(4)
    m[:3, :3] = np.stack(cols, 1)
    m[:3, 3] = p0
    return m


def xyz_to_zyx(m):
    out = np.eye(4)
    out[:3, :3] = m[:3, :3][::-1, ::-1]
    out[:3, 3] = m[:3, 3][::-1]
    return out


def scipy_rotate_index_map(in_plane_shape, angle_deg, reshape=True):
    """2D affine (3x3, homogeneous) mapping OUTPUT (y,x) index of scipy.ndimage.rotate to the
    INPUT index, replicating scipy's own construction."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    rm = np.array([[c, s], [-s, c]])
    ish = np.asarray(in_plane_shape, float)
    if reshape:
        iy, ix = in_plane_shape
        ob = rm @ np.array([[0, 0, iy, iy], [0, ix, 0, ix]])
        osh = (np.ptp(ob, axis=1) + 0.5).astype(int)
    else:
        osh = np.asarray(in_plane_shape)
    out_c = rm @ ((osh - 1) / 2.0)
    in_c = (ish - 1) / 2.0
    m = np.eye(3)
    m[:2, :2] = rm
    m[:2, 2] = in_c - out_c
    return m, tuple(int(v) for v in osh)


def v1_affine(meta, tfm_params, tfm_fixed, lr_shape, hr_z_offset=0, euler_zyx=None):
    """raw HR physical (z,y,x um, index*hr_voxel incl. any HR z-crop offset) -> raw LR physical.
    Pass the .tfm (params, fixed) or, for an in-memory v1 result, ``euler_zyx`` (4x4)."""
    s_h, s_l = meta["hr_voxel_um"], meta["lr_voxel_um"]
    n = np.array(meta["hr_shape"])                     # hr_target shape (after z-crop)
    axes = LEGACY_ORIENTS[meta["orient"]]
    # raw HR physical -> hr_target physical
    F = np.eye(4)
    F[0, 3] = -hr_z_offset * s_h
    G = np.eye(4)
    for a in axes:
        G[a, a] = -1
        G[a, 3] = (n[a] - 1) * s_h
    # hr_target physical -> de-rotated crop physical (Euler, sitk xyz)
    E = euler_zyx if euler_zyx is not None else xyz_to_zyx(euler_affine_xyz(tfm_params, tfm_fixed))
    # de-rotated crop physical -> de-rotated crop index
    S = np.diag([1 / s_l] * 3 + [1])
    b = meta["lr_crop_box"]
    z0, y0, x0 = b["z0"], b["y0"], b["x0"]
    y1, x1 = min(b["y1"], lr_shape[1]), min(b["x1"], lr_shape[2])
    roi_plane = (y1 - y0, x1 - x0)
    ang = meta["angle_deg"]
    Rr = np.eye(4)
    if ang % 360 != 0:
        m2, _ = scipy_rotate_index_map(roi_plane, -ang, reshape=True)
        Rr[1:3, 1:3] = m2[:2, :2]
        Rr[1:3, 3] = m2[:2, 2]
    Off = np.eye(4)
    Off[:3, 3] = [z0, y0, x0]
    Si = np.diag([s_l] * 3 + [1])
    return Si @ Off @ Rr @ S @ E @ G @ F


def tre(M_est, M_true, pts):
    p = np.c_[pts, np.ones(len(pts))]
    d = np.linalg.norm((p @ M_est.T)[:, :3] - (p @ M_true.T)[:, :3], axis=1)
    return float(np.sqrt((d ** 2).mean())), float(d.max())
