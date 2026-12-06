"""Fast unit tests for ctalign building blocks (no real data, < 30 s)."""
import json

import numpy as np
import pytest
from scipy.ndimage import rotate as ndrotate

from ctalign import fftncc, rotations, voxel
from ctalign.legacy import scipy_rotate_index_map


def test_rotation_sets_are_orthogonal_and_complete():
    leg = rotations.rotation_set("legacy", 10)
    ax = rotations.rotation_set("axial", 10)
    ax_proper = rotations.rotation_set("axial", 10, mirror=False)
    assert len(leg) == 4 * 36
    assert len(ax) == 432 and len(ax_proper) == 216
    for m in ax[::7]:
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
    # every signed permutation (incl. 90-degree reslices and mirrors) is in the axial set
    for p in rotations.signed_permutations():
        assert min(np.abs(p - m).max() for m in ax) < 1e-9
    full = rotations.rotation_set("full", 30, mirror=False)
    assert len(full) == rotations.n_for_spacing(30)
    # covering: a random rotation is within ~step of some sample
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = rotations.quat_to_matrix(rng.normal(size=4))
        assert min(rotations.angle_between(r, m) for m in full) < 33


def test_masked_ncc_finds_offset_including_partial_overlap():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(40, 44, 48))
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(f, 1.5)
    for off in [(10, 12, 9), (-5, 20, 30)]:          # second: template sticks out of f
        t = np.zeros((16, 16, 16))
        mt = np.zeros_like(t, bool)
        for idx in np.ndindex(t.shape):
            p = tuple(i + o for i, o in zip(idx, off, strict=True))
            if all(0 <= p[k] < f.shape[k] for k in range(3)):
                t[idx] = f[p]
                mt[idx] = True
        obj = fftncc.MaskedNCC(f, np.ones(f.shape, bool), t.shape, min_overlap=0.5)
        ncc = obj.match(t, mt)
        i = np.unravel_index(np.argmax(ncc), ncc.shape)
        assert tuple(obj.shift_of(i)) == off
        assert ncc[i] > 0.999


def test_scipy_rotate_index_map_matches_scipy():
    a = np.zeros((1, 41, 57))
    a[0, 12, 40] = 1.0
    for ang in (-37.0, 90.0, 180.0, 13.0):
        out = ndrotate(a, ang, axes=(1, 2), reshape=True, order=1)
        m, osh = scipy_rotate_index_map((41, 57), ang)
        assert out.shape[1:] == osh
        o = np.unravel_index(np.argmax(out[0]), out.shape[1:])
        src = m @ np.array([o[0], o[1], 1.0])
        assert np.allclose(src[:2], (12, 40), atol=0.75)


def test_voxel_resolution_sources(tmp_path):
    import tifffile
    p = tmp_path / "scan_20X_0.9696um.tif"
    tifffile.imwrite(p, np.zeros((3, 8, 8), np.uint16), photometric="minisblack")
    v, src, c, w = voxel.resolve(str(p))
    assert (v, src) == (0.9696, "filename") and not w
    (tmp_path / "scan_20X_0.9696um.meta.json").write_text(json.dumps({"PixelSize": 0.98115}))
    v, src, c, w = voxel.resolve(str(p))
    assert src == "sidecar" and abs(v - 0.98115) < 1e-9 and w     # 1.2% disagreement flagged
    v, src, _, _ = voxel.resolve(str(p), explicit=1.0)
    assert (v, src) == (1.0, "explicit")
    q = tmp_path / "noinfo.tif"
    tifffile.imwrite(q, np.zeros((3, 8, 8), np.uint16), photometric="minisblack")
    with pytest.raises(voxel.VoxelSizeError):
        voxel.resolve(str(q))
