#!/usr/bin/env python3
"""
p2/lbm_batch.py -- network-model audit (P1 reviewer 1; novelty design job N7).

For each finished p2/transport.py ROI (roi_metrics.csv) take the central cube (edge --cube) and
compute on the IDENTICAL voxels:
  * direct voxel Stokes permeability + wall shear stress (D3Q19 TRT LBM, GPU; solver
    p2-novel/code/lbm_stokes.py, Poiseuille-validated by the design agent), flow along axis 0,
    sample mirrored along the flow axis for periodicity; WSS scaled to superficial 1 um/s;
  * SNOW2 + OpenPNM StokesFlow K (equivalent and inscribed throat definitions);
  * TauFactor voxel tortuosity (GPU) along axis 0.
Writes <roi dir>/lbm_audit.csv (one row per ROI) and lbm_wss_roi<k>.png.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.expanduser("~/phd-analysis/p2-novel/code"))
from p2 import transport as T            # noqa: E402
from p2.tau_blocks import tau_gpu         # noqa: E402
import lbm_stokes                          # noqa: E402

MU = 0.69e-3      # Pa s at 37 C (design convention)
Q = 1e-6          # m/s superficial velocity for WSS scaling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--cube", type=int, default=160)
    ap.add_argument("--rois", nargs="*", type=int, default=[0], help="ROI indices per dir (LBM cost)")
    ap.add_argument("--modalities", nargs="*", default=["hr", "interp"])
    ap.add_argument("--max-iter", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dirs = sorted({os.path.dirname(p) for r in a.roots
                   for p in glob.glob(os.path.join(r, "**", "roi_metrics.csv"), recursive=True)})
    for d in dirs:
        mod = d.split(os.sep)[-2]
        if (a.modalities and mod not in a.modalities and not any(mod.startswith(m) for m in a.modalities)) \
                or os.path.exists(os.path.join(d, "lbm_audit.csv")):
            continue
        prm = json.load(open(os.path.join(d, "params.json"))); shp = tuple(prm["shape"]); n = int(np.prod(shp))
        solid = np.unpackbits(np.load(os.path.join(d, "solid_packed.npy")))[:n].reshape(shp).astype(bool)
        env = np.unpackbits(np.load(os.path.join(d, "env_packed.npy")))[:n].reshape(shp).astype(bool)
        vx = float(prm["voxel"]); rois = pd.read_csv(os.path.join(d, "roi_metrics.csv")); out = []
        for i, r in rois.iterrows():
            if a.rois and int(r.roi) not in a.rois:
                continue
            t0 = time.time()
            e = int(r.edge_vox); c = min(a.cube, e)
            o = [int(r.z) + (e - c) // 2, int(r.y) + (e - c) // 2, int(r.x) + (e - c) // 2]
            sl = tuple(slice(o[k], o[k] + c) for k in range(3))
            s = solid[sl] | ~env[sl]                       # outside envelope = wall
            void = ~s
            row = dict(dir=d, roi=int(r.roi), cube_vox=c, cube_um=c * vx, porosity=float(void.mean()))
            try:
                mir = np.concatenate([s, s[::-1]], axis=0)  # periodic along flow
                res = lbm_stokes.solve(mir, max_iter=a.max_iter, verbose=False, device=a.device)
                k, tw, _ = lbm_stokes.to_physical(res, vx * 1e-6, Q, MU)
                row.update(K_lbm_m2=float(k), log10K_lbm=float(np.log10(k)) if k > 0 else np.nan,
                           lbm_iters=int(res["iters"]), wss_med_Pa=float(np.median(tw)) if tw.size else np.nan,
                           wss_p95_Pa=float(np.percentile(tw, 95)) if tw.size else np.nan)
                try:
                    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
                    sh = res["shear_lat"][c // 2] * (Q / res["usup_lat"]) / (vx * 1e-6) * MU
                    sh = np.where(res["wall"][c // 2], sh, np.nan)
                    fig, ax = plt.subplots(figsize=(5, 4)); im = ax.imshow(sh * 1e3, cmap="viridis")
                    plt.colorbar(im, label="WSS (mPa) at 1 µm/s superficial"); ax.axis("off")
                    plt.savefig(os.path.join(d, f"lbm_wss_roi{int(r.roi)}.png"), dpi=90); plt.close(fig)
                except Exception:
                    pass
                del res
            except Exception as ex:
                row["lbm_error"] = repr(ex)
            try:
                pn = T.network(void, vx)
                for tdef in ("equivalent", "inscribed"):
                    K, _ = T.stokes(pn, void.shape, vx, 0, tdef)
                    row[f"K_pnm_{tdef}_m2"] = K
                    row[f"pnm_over_lbm_{tdef}"] = K / row["K_lbm_m2"] if row.get("K_lbm_m2") else np.nan
                row["n_pores"] = int(pn.Np)
            except Exception as ex:
                row["pnm_error"] = repr(ex)
            try:
                row["tau_voxel_0"], row["Deff_D0_voxel_0"] = tau_gpu(void, 0, a.device)
            except Exception as ex:
                row["tau_error"] = repr(ex)
            row["seconds"] = round(time.time() - t0, 1)
            out.append(row); print(json.dumps({k: v for k, v in row.items() if k != "dir"}, default=str), flush=True)
        pd.DataFrame(out).to_csv(os.path.join(d, "lbm_audit.csv"), index=False)


if __name__ == "__main__":
    main()
