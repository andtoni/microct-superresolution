"""Lazy, slab-wise access to CT volumes (folder of slice TIFFs, multipage TIFF or .npy).

Nothing here loads a whole volume as float: volumes are streamed in z-slabs and binned on
the fly, so a 2000^3 LR scan or a 1000^3 HR scan can be searched in a few hundred MB.
"""
from __future__ import annotations

import glob
import os

import numpy as np


class Volume:
    def __init__(self, path, zrange=None):
        self.path = str(path)
        self._files = None
        self._arr = None
        self._tif = None
        if os.path.isdir(self.path):
            files = sorted(glob.glob(os.path.join(self.path, "*.tif")) +
                           glob.glob(os.path.join(self.path, "*.tiff")))
            if not files:
                raise FileNotFoundError(f"no .tif/.tiff slices in {self.path}")
            import tifffile
            first = tifffile.imread(files[0])
            self._files = files
            full = (len(files),) + first.shape
            self.dtype = first.dtype
        elif self.path.endswith(".npy"):
            self._arr = np.load(self.path, mmap_mode="r")
            full, self.dtype = self._arr.shape, self._arr.dtype
        else:
            import tifffile
            try:
                self._arr = tifffile.memmap(self.path, mode="r")
            except Exception:
                self._tif = tifffile.TiffFile(self.path)
            if self._arr is not None:
                full, self.dtype = self._arr.shape, self._arr.dtype
            else:
                p0 = self._tif.pages[0]
                full = (len(self._tif.pages),) + tuple(p0.shape)
                self.dtype = p0.dtype
        if len(full) != 3:
            raise ValueError(f"{self.path}: expected a 3D volume, got shape {full}")
        z0, z1 = (0, full[0]) if zrange is None else (zrange[0], zrange[1] or full[0])
        z0, z1 = max(0, int(z0)), min(full[0], int(z1))
        if z1 <= z0:
            raise ValueError(f"empty z-range {zrange} for {self.path} with {full[0]} slices")
        self.z_offset = z0
        self.shape = (z1 - z0,) + tuple(full[1:])

    def read(self, z0, z1, ys=slice(None), xs=slice(None)) -> np.ndarray:
        """Native-dtype sub-volume [z0:z1, ys, xs] (z relative to the z-range)."""
        z0, z1 = max(0, z0), min(self.shape[0], z1)
        a, b = z0 + self.z_offset, z1 + self.z_offset
        if self._arr is not None:
            return np.asarray(self._arr[a:b, ys, xs])
        if self._files is not None:
            import tifffile
            return np.stack([tifffile.imread(f)[ys, xs] for f in self._files[a:b]], 0)
        return np.stack([self._tif.pages[i].asarray()[ys, xs] for i in range(a, b)], 0)

    def close(self):
        if self._tif is not None:
            self._tif.close()


def block_mean_2d(a: np.ndarray, b: int) -> np.ndarray:
    if b == 1:
        return a.astype(np.float32)
    ny, nx = a.shape[-2] // b, a.shape[-1] // b
    a = a[..., :ny * b, :nx * b].astype(np.float32)
    return a.reshape(a.shape[:-2] + (ny, b, nx, b)).mean(axis=(-3, -1))


def binned(vol: Volume, b: int, box=None, chunk_slices=16) -> np.ndarray:
    """Block-mean bin by integer factor ``b`` (remainder trimmed at the high end).

    ``box`` = (z0, z1, y0, y1, x0, x1) restricts to a sub-volume first. Binned voxel k has
    its centre at native index k*b + (b-1)/2 (relative to the box start)."""
    if box is None:
        box = (0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2])
    z0, z1, y0, y1, x0, x1 = box
    nz = (z1 - z0) // b
    out = np.empty((nz, (y1 - y0) // b, (x1 - x0) // b), np.float32)
    step = max(b, (chunk_slices // b) * b)
    k = 0
    for s in range(z0, z0 + nz * b, step):
        e = min(s + step, z0 + nz * b)
        a = block_mean_2d(vol.read(s, e, slice(y0, y1), slice(x0, x1)), b)
        m = (e - s) // b
        out[k:k + m] = a.reshape(m, b, *a.shape[1:]).mean(1) if b > 1 else a
        k += m
    return out


def robust_range(vol: Volume, n_slices=48, lo=0.5, hi=99.5):
    """Percentile intensity window from an evenly spaced subset of slices."""
    zs = np.unique(np.linspace(0, vol.shape[0] - 1, min(n_slices, vol.shape[0])).astype(int))
    sample = np.concatenate([vol.read(z, z + 1)[0, ::2, ::2].ravel() for z in zs])
    a, b = np.percentile(sample, [lo, hi])
    return float(a), float(max(b, a + 1e-6))


def norm01(a, lo, hi):
    return np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1).astype(np.float32)


class TiffStackWriter:
    """Append z-slabs to a (Big)TIFF -- readable by tifffile.imread / load_stack."""

    def __init__(self, path, dtype=np.float32):
        import tifffile
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.w = tifffile.TiffWriter(path, bigtiff=True)
        self.dtype = dtype

    def write(self, slab):
        for s in slab:
            self.w.write(np.ascontiguousarray(s, dtype=self.dtype), contiguous=True)

    def close(self):
        self.w.close()
