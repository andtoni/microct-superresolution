"""Masked normalised cross-correlation for every 3D shift via FFTs (Padfield 2012).

``MaskedNCC(f, mf)`` precomputes the transforms of a fixed image ``f`` with validity mask
``mf``; ``.match(t, mt)`` returns the NCC of template ``t`` (mask ``mt``) at every integer
placement of the template origin, including placements that only partly overlap ``f``.
Placements whose overlap or local variance is too small are set to -1, so flat air, the
outside of a reconstruction cylinder or a sliver of overlap can never win.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft


class MaskedNCC:
    def __init__(self, f, mf, tshape, workers=-1, min_overlap=0.5, min_var_frac=0.01):
        # min_var_frac: local LR variance under the template must exceed this fraction of the
        # global LR variance. 0.05 rejected the true pose of homogeneous materials (an
        # electrospun mat at 20 um is nearly uniform grey: local/global variance = 0.036).
        f = np.asarray(f, np.float64)
        mf = (np.asarray(mf) > 0).astype(np.float64)
        self.fshape = f.shape
        self.tshape = tuple(int(s) for s in tshape)
        self.P = tuple(sfft.next_fast_len(a + b - 1, real=True)
                       for a, b in zip(self.fshape, self.tshape, strict=True))
        self.workers = workers
        self.min_overlap = min_overlap
        fm = f * mf
        v = f[mf > 0]
        self.fvar = float(v.var()) if v.size else 0.0
        self.min_var_frac = min_var_frac
        self.F_f = self._rfft(fm)
        self.F_ff = self._rfft(fm * f)
        self.F_m = self._rfft(mf)

    def _rfft(self, a):
        return sfft.rfftn(a, s=self.P, workers=self.workers)

    def _corr(self, Fa, Fb):
        return sfft.irfftn(Fa * np.conj(Fb), s=self.P, workers=self.workers)

    def match(self, t, mt, overlap_weight=0.0):
        """NCC map; with overlap_weight=g the map is NCC * (overlap fraction)**g, so a
        placement backed by only part of the template must correlate better to win."""
        t = np.asarray(t, np.float64)
        mt = (np.asarray(mt) > 0).astype(np.float64)
        n_t = mt.sum()
        if n_t < 8:
            return None
        tv = t[mt > 0]
        tvar = float(tv.var())
        G_m = self._rfft(mt)
        G_t = self._rfft(t * mt)
        G_tt = self._rfft(t * t * mt)
        N = self._corr(self.F_m, G_m)
        Sf = self._corr(self.F_f, G_m)
        Sff = self._corr(self.F_ff, G_m)
        St = self._corr(self.F_m, G_t)
        Stt = self._corr(self.F_m, G_tt)
        Sft = self._corr(self.F_f, G_t)
        Nc = np.maximum(N, 1.0)
        varf = Sff - Sf * Sf / Nc
        vart = Stt - St * St / Nc
        num = Sft - Sf * St / Nc
        ok = (N >= self.min_overlap * n_t) & (varf > self.min_var_frac * self.fvar * Nc) \
            & (vart > 0.05 * tvar * Nc)
        den = np.sqrt(np.maximum(varf * vart, 1e-30))
        ncc = np.where(ok, np.clip(num / den, -1, 1), -1.0)
        if overlap_weight:
            frac = np.clip(N / n_t, 0.0, 1.0)
            ncc = np.where(ok, ncc * frac ** overlap_weight, -1.0)
        return ncc

    def shift_of(self, idx):
        """Circular FFT index -> template-origin offset in fixed voxels (may be negative)."""
        return np.array([i if i < fs else i - p
                         for i, fs, p in zip(idx, self.fshape, self.P, strict=True)])


def peaks(ncc, k, min_sep):
    """Top-k local maxima separated by >= min_sep voxels (Chebyshev)."""
    flat = np.argpartition(ncc.ravel(), -min(ncc.size, 50 * k))[-50 * k:]
    flat = flat[np.argsort(ncc.ravel()[flat])[::-1]]
    picks = []
    for i in flat:
        p = np.array(np.unravel_index(int(i), ncc.shape))
        if ncc[tuple(p)] <= -1:
            break
        if all(np.abs(p - q).max() >= min_sep for q, _ in picks):
            picks.append((p, float(ncc[tuple(p)])))
        if len(picks) >= k:
            break
    return picks
