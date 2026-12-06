#!/usr/bin/env python3
"""fit_degradation.py (2026-11-07): measured LR degradation per factor from v3 pairs.
Model (same as train_sr_v3.synthesize): HR -> Gaussian PSF sigma (HR voxels) -> area-downsample
by f -> + white Gaussian noise sigma_n -> trilinear back to the HR grid.
sigma: maximise NCC(sim_noise_free, real LR) over interior scaffold blocks.
sigma_n: match the std of (real LR - sim) by simulating the same pipeline with noise.
Usage: fit_degradation.py OUT.json factor:pairdir[:box_json_list] ..."""
import json, sys, numpy as np, tifffile, torch, torch.nn.functional as F
sys.path.insert(0, "/path/to/data")
from train_sr_v3 import blur3

dev = "cuda" if torch.cuda.is_available() else "cpu"
out = sys.argv[1]; specs = sys.argv[2:]
rng = np.random.default_rng(0)


def blocks(d, boxes, q=96, k=24):
    hr = tifffile.imread(d + "/hr.tif", aszarr=False); lr = tifffile.imread(d + "/lr.tif")
    sc = tifffile.imread(d + "/scaffold_mask.tif") > 0; ov = tifffile.imread(d + "/overlap_mask.tif") > 0
    boxes = boxes or [[0, hr.shape[0], 0, hr.shape[1], 0, hr.shape[2]]]
    H, L = [], []
    for _ in range(400):
        b = boxes[rng.integers(len(boxes))]
        if min(b[1] - b[0], b[3] - b[2], b[5] - b[4]) < q: continue
        z, y, x = (int(rng.integers(b[0], b[1] - q + 1)), int(rng.integers(b[2], b[3] - q + 1)), int(rng.integers(b[4], b[5] - q + 1)))
        s = np.s_[z:z + q, y:y + q, x:x + q]
        if ov[s].mean() < 0.999 or sc[s].mean() < 0.2: continue
        H.append(hr[s].astype(np.float32)); L.append(lr[s].astype(np.float32))
        if len(H) == k: break
    return torch.tensor(np.stack(H))[:, None].to(dev), torch.tensor(np.stack(L))[:, None].to(dev)


def sim(H, f, sig, sn, seed=0):
    torch.manual_seed(seed); q = H.shape[-1]; m = max(4, int(round(q / f)))
    x = F.interpolate(blur3(H, sig), size=(m, m, m), mode="area")
    x = x + torch.randn_like(x) * sn
    return F.interpolate(x, size=(q, q, q), mode="trilinear", align_corners=False)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()))


res = {}
by_f = {}
for sp in specs:
    parts = sp.split(":"); f = float(parts[0]); d = parts[1]; boxes = json.loads(parts[2]) if len(parts) > 2 else None
    H, L = blocks(d, boxes)
    c = (slice(None), slice(None), slice(8, -8), slice(8, -8), slice(8, -8))
    sigs = np.arange(0.0, 4.01, 0.25) * (f / 2.5)
    sc = [ncc(sim(H, f, s, 0)[c], L[c]) for s in sigs]
    sb = float(sigs[int(np.argmax(sc))])
    S = sim(H, f, sb, 0)[c]; Lc = L[c]
    a = float(((S - S.mean()) * (Lc - Lc.mean())).sum() / ((S - S.mean()) ** 2).sum()); bb = float(Lc.mean() - a * S.mean())
    r_real = float((Lc - (a * S + bb)).std())
    best = None
    for sn in np.linspace(0, 0.6, 61):
        Sn = sim(H, f, sb, sn, 1)[c]; rr = float((Sn - S).std() * a)
        e = abs(rr - r_real) if best is None or True else 0
        if best is None or e < best[0]: best = (e, float(sn))
    rec = dict(pair=d, factor=f, psf_sigma_hr_vox=sb, ncc_curve=dict(zip([float(s) for s in sigs], sc)), ncc_best=max(sc),
               gain=a, offset=bb, residual_std=r_real, noise_sigma=best[1], n_blocks=int(H.shape[0]))
    print(json.dumps({k: rec[k] for k in ("pair", "factor", "psf_sigma_hr_vox", "ncc_best", "noise_sigma", "n_blocks")}), flush=True)
    by_f.setdefault(f"{f:.1f}", []).append(rec)
summary = {k: dict(psf_sigma_hr_vox=float(np.median([r["psf_sigma_hr_vox"] for r in v])),
                   noise_sigma=float(np.median([r["noise_sigma"] for r in v])), per_pair=v) for k, v in by_f.items()}
json.dump(summary, open(out, "w"), indent=1)
print({k: (v["psf_sigma_hr_vox"], v["noise_sigma"]) for k, v in summary.items()})
