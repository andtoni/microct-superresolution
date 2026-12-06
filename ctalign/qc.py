"""QC figure: orthogonal overlays, checkerboards, residual maps and line profiles."""
from __future__ import annotations

import os

import numpy as np
from scipy.ndimage import gaussian_filter


def _fit(hr_b, lr, m):
    """LR ~ a*HR_blur + b over the overlap, so residuals show misalignment, not contrast."""
    x, y = hr_b[m], lr[m]
    if x.size < 10:
        return lr
    a, b = np.polyfit(x, y, 1)
    return (lr - b) / a if abs(a) > 1e-6 else lr


def _checker(a, b, n=8):
    yy, xx = np.indices(a.shape)
    s = max(1, min(a.shape) // n)
    return np.where(((yy // s) + (xx // s)) % 2 == 0, a, b)


def save_qc(hr, lr, ov, out_path, blur_sigma_vox, title, lines):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = (ov > 0.5) & (hr > 0.05)
    hb = gaussian_filter(hr, blur_sigma_vox)
    lrf = _fit(hb, lr, m) if m.any() else lr
    idx = np.argwhere(m)
    c = idx.mean(0).astype(int) if len(idx) else np.array(hr.shape) // 2
    planes = [(f"axial z={c[0]}", np.s_[c[0], :, :]),
              (f"coronal y={c[1]}", np.s_[:, c[1], :]),
              (f"sagittal x={c[2]}", np.s_[:, :, c[2]])]
    fig, ax = plt.subplots(4, 5, figsize=(19, 15))
    for r, (name, sl) in enumerate(planes):
        h, l_, o = hb[sl], np.clip(lrf[sl], 0, 1), ov[sl] > 0.5
        res = np.where(o, np.abs(h - l_), np.nan)
        rgb = np.dstack([h, np.where(o, l_, 0), h])
        panels = [(h, "HR (blur-matched)"), (np.where(o, l_, 0), "LR registered"),
                  (rgb, "overlay HR magenta / LR green"),
                  (_checker(h, np.where(o, l_, 0)), "checkerboard"), (res, "|residual|")]
        for k, (im, t) in enumerate(panels):
            a = ax[r, k]
            if im.ndim == 3:
                a.imshow(np.clip(im, 0, 1))
            elif k == 4:
                a.imshow(im, cmap="magma", vmin=0, vmax=0.5)
            else:
                a.imshow(im, cmap="gray", vmin=0, vmax=1)
            a.set_title(f"{name}: {t}", fontsize=8)
            a.axis("off")
    for k, axis in enumerate(("z", "y", "x")):
        a = ax[3, k]
        sl = [int(v) for v in c]
        sl[k] = slice(None)
        o = ov[tuple(sl)] > 0.5
        a.plot(hb[tuple(sl)], label="HR blur", lw=1)
        a.plot(np.where(o, lrf[tuple(sl)], np.nan), label="LR reg", lw=1)
        a.set_title(f"line profile along {axis}", fontsize=8)
        a.legend(fontsize=7)
    ax[3, 3].axis("off")
    ax[3, 4].axis("off")
    ax[3, 3].text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5,
                  transform=ax[3, 3].transAxes)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return out_path
