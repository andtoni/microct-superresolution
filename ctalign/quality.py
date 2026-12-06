"""Post-alignment quality metrics.

``legacy_quality`` is the v1 ``alignment_quality`` (foreground / blur-matched NCC and the
peak-sharpness "locked" test) unchanged except that nudge sizes and blur are given in
physical units, so it can run on the binned working grid. ``nmi`` is Studholme's normalised
mutual information (overlap-invariant).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def masked_ncc(a, b, mask):
    m = mask > 0.5
    if int(m.sum()) < 100:
        return -1.0
    av, bv = a[m].astype(np.float64), b[m].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    d = np.sqrt((av * av).sum() * (bv * bv).sum())
    return float((av * bv).sum() / d) if d > 0 else -1.0


def _central(arr, frac=0.6):
    sl = tuple(slice(int(s * (1 - frac) / 2), int(s * (1 - frac) / 2) + max(1, int(s * frac)))
               for s in arr.shape)
    return arr[sl]


def legacy_quality(hr, lr, mask, blur_sigma_vox, nudges, fg_thresh=0.05):
    fg = (hr > fg_thresh) & (mask > 0.5)
    ncc_fg = masked_ncc(hr, lr, fg)
    ncc_blur = masked_ncc(gaussian_filter(hr, blur_sigma_vox), lr, fg)
    step = max(1, hr.shape[0] // 40)
    prof = [masked_ncc(hr[z], lr[z], fg[z]) for z in range(0, hr.shape[0], step)
            if int(fg[z].sum()) > 200]
    prof = np.array(prof) if prof else np.array([ncc_fg])
    hc, lc, fc = _central(hr), _central(lr), _central(fg)
    base = masked_ncc(hc, lc, fc)
    drops = [base - masked_ncc(hc, np.roll(lc, s, axis=ax), fc)
             for ax in (0, 1, 2) for s in (nudges[0], -nudges[0], nudges[1], -nudges[1])]
    min_drop, mean_drop = float(min(drops)), float(np.mean(drops))
    locked = (base > 0.08) and (min_drop > 0.01)
    verdict = "PASS" if locked else "REVIEW" if min_drop > -0.005 else "FAIL"
    return dict(ncc_foreground=ncc_fg, ncc_blur_matched=ncc_blur,
                slice_ncc_median=float(np.median(prof)),
                slice_ncc_p10=float(np.percentile(prof, 10)),
                peak_base_ncc=base, peak_min_drop=min_drop, peak_mean_drop=mean_drop,
                locked=bool(locked), legacy_verdict=verdict)


def nmi(a, b, mask, bins=64):
    m = mask > 0.5
    if int(m.sum()) < 100:
        return float("nan")
    h, _, _ = np.histogram2d(a[m], b[m], bins=bins)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)

    def ent(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()

    return float((ent(px) + ent(py)) / ent(p.ravel()))
