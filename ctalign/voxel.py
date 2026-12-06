"""Voxel-size discovery and cross-checking.

Sources, in precedence order: explicit value (CLI/API) > sidecar JSON (``PixelSize`` /
``voxel_um``, e.g. the ``<name>.meta.json`` written by ``p2/decode_batch.py``) > TIFF tags
(ImageJ ``spacing``, OME ``PhysicalSizeX``, X/YResolution) > a ``0.9696um`` token in the file
name or the sidecar's ``source`` path. There is no silent default: if nothing is found the
caller must say so. Disagreements above ``tol`` are reported (the v1 tool silently used
0.9696/2.4442 defaults, and the 20X TXM header says 0.9812 while the file name says 0.9696).
"""
from __future__ import annotations

import glob
import json
import os
import re

_UM = re.compile(r"(\d+(?:\.\d+)?)\s*(?:um|µm|micron)", re.I)


class VoxelSizeError(ValueError):
    pass


def _sidecars(path):
    p = path.rstrip("/")
    stem = os.path.splitext(p)[0]
    c = [stem + ".meta.json", p + ".meta.json", stem + ".json"]
    if os.path.isdir(p):
        c += [os.path.join(p, n) for n in ("meta.json", "voxel.json", "align_meta.json")]
    return [x for x in c if os.path.isfile(x)]


def _tiff_first(path):
    if os.path.isdir(path):
        fs = sorted(glob.glob(os.path.join(path, "*.tif")) + glob.glob(os.path.join(path, "*.tiff")))
        return fs[0] if fs else None
    return path if path.lower().endswith((".tif", ".tiff")) else None


def _from_tiff(fp):
    out = {}
    try:
        import tifffile
        with tifffile.TiffFile(fp) as tf:
            ij = tf.imagej_metadata or {}
            unit = str(ij.get("unit", "")).lower()
            scale = {"micron": 1, "um": 1, "µm": 1, "\\u00b5m": 1, "mm": 1e3, "nm": 1e-3}.get(unit)
            if "spacing" in ij and scale:
                out["tiff_imagej_spacing"] = float(ij["spacing"]) * scale
            if tf.ome_metadata:
                m = re.search(r'PhysicalSizeX="([\d.eE+-]+)"', tf.ome_metadata)
                u = re.search(r'PhysicalSizeXUnit="([^"]+)"', tf.ome_metadata)
                if m:
                    f = {"µm": 1, "um": 1, "mm": 1e3, "nm": 1e-3}.get(u.group(1) if u else "µm", 1)
                    out["tiff_ome"] = float(m.group(1)) * f
            page = tf.pages[0]
            xr = page.tags.get("XResolution")
            ru = page.tags.get("ResolutionUnit")
            if xr and scale and ru is not None and int(ru.value) == 1:
                num, den = xr.value
                if num:
                    out.setdefault("tiff_resolution", den / num * scale)
    except Exception:
        pass
    return out


def candidates(path) -> dict:
    c = {}
    for sc in _sidecars(path):
        try:
            d = json.load(open(sc))
        except Exception:
            continue
        for k in ("PixelSize", "voxel_um", "pixel_size_um", "VoxelSize"):
            if isinstance(d.get(k), (int, float)) and d[k] > 0:
                c["sidecar"] = float(d[k])
                break
        src = d.get("source")
        if isinstance(src, str) and (m := _UM.search(os.path.basename(src))):
            c["sidecar_source_name"] = float(m.group(1))
    fp = _tiff_first(path)
    if fp:
        c.update(_from_tiff(fp))
    if m := _UM.search(os.path.basename(path.rstrip("/"))):
        c["filename"] = float(m.group(1))
    return c


ORDER = ("explicit", "sidecar", "tiff_ome", "tiff_imagej_spacing", "tiff_resolution",
         "filename", "sidecar_source_name")


def resolve(path, explicit=None, tol=0.005):
    """Return (voxel_um, source, candidates, warnings)."""
    c = candidates(path)
    if explicit is not None:
        c["explicit"] = float(explicit)
    for k in ORDER:
        if k in c:
            v, src = c[k], k
            break
    else:
        raise VoxelSizeError(
            f"no voxel size found for {path}: pass it explicitly (--hr-voxel/--lr-voxel) or "
            f"add a sidecar JSON with PixelSize")
    warns = [f"voxel size disagreement for {os.path.basename(path.rstrip('/'))}: "
             f"{src}={v:.5g} vs {k}={x:.5g} ({100 * (x / v - 1):+.2f}%)"
             for k, x in c.items() if k != src and abs(x / v - 1) > tol]
    return v, src, c, warns


def stage_z_prior(hr_path, lr_path):
    """Expected LR physical z (um) of the HR centre, and the in-plane offset (um) of the HR
    centre from the LR rotation axis, from the scanners' stage records.

    Zeiss TXM sidecars (``p2/decode_batch.py``) store the vertical stage position per slice as
    ``YPosition = {first, mean, n}``; slice i of a stack sits at first + i * pixel, so the HR
    centre (its mean) lies (Y_hr_mean - Y_lr_first) um above LR slice 0. In-plane stage axes
    are not mapped to image axes, so in-plane only the distance from the LR centre is
    constrained (stage X/Z offsets). Returns None without metadata, else (z_um, r_um|None)."""
    def side(path):
        for sc in _sidecars(path):
            try:
                d = json.load(open(sc))
            except Exception:
                continue
            y = d.get("YPosition")
            if isinstance(y, dict) and "first" in y and "mean" in y:
                return d
        return None
    h, l_ = side(hr_path), side(lr_path)
    if h is None or l_ is None:
        return None
    z = float(h["YPosition"]["mean"] - l_["YPosition"]["first"])
    try:      # horizontal stage offsets: their image-axis mapping is unknown, the norm is not
        r = float(((h["XPosition"] - l_["XPosition"]) ** 2
                   + (h["ZPosition"] - l_["ZPosition"]) ** 2) ** 0.5)
    except (KeyError, TypeError):
        r = None
    return z, r
