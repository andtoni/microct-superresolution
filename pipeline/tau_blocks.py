#!/usr/bin/env python3
"""
p2/tau_blocks.py -- GPU TauFactor pass over finished p2/transport.py outputs.

For every <dir>/done.json without tau_done.json: reload solid/env (packed), compute the
tortuosity factor and D_eff/D0 (TauFactor Solver, CUDA) for each REV window (axis 0, edge <=
--max-rev-vox) and for each full ROI (axes 0,1,2), write them into rev_windows.csv and
roi_metrics.csv, and recompute rev_summary.json plateaus (including tau0).
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2.transport import detect_plateau   # noqa: E402


def tau_gpu(void, ax, device="cuda"):
    import torch, taufactor as tf
    v = np.ascontiguousarray(np.moveaxis(void, ax, 0)).astype(np.float32)
    if v.mean() < 0.02:
        return np.nan, np.nan
    s = tf.Solver(v[None], device=torch.device(device))
    s.solve(verbose=False)
    out = float(np.asarray(s.tau).ravel()[0]), float(np.asarray(s.D_eff).ravel()[0])
    del s
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--max-rev-vox", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dirs = sorted({os.path.dirname(p) for r in a.roots for p in glob.glob(os.path.join(r, "**", "done.json"), recursive=True)})
    for d in dirs:
        if os.path.exists(os.path.join(d, "tau_done.json")):
            continue
        t0 = time.time()
        prm = json.load(open(os.path.join(d, "params.json"))); shp = tuple(prm["shape"]); n = int(np.prod(shp))
        solid = np.unpackbits(np.load(os.path.join(d, "solid_packed.npy")))[:n].reshape(shp).astype(bool)
        env = np.unpackbits(np.load(os.path.join(d, "env_packed.npy")))[:n].reshape(shp).astype(bool)
        void = (~solid) & env
        rw = os.path.join(d, "rev_windows.csv")
        if os.path.exists(rw) and os.path.getsize(rw) > 5:
            df = pd.read_csv(rw); taus = []
            for _, r in df.iterrows():
                if r.edge_vox > a.max_rev_vox:
                    taus.append(np.nan); continue
                ez = int(r.edge_vox) if prm.get("thin_axis") is None else None
                ext = [int(r.edge_vox)] * 3
                if prm.get("thin_axis") is not None:
                    ta = int(prm["thin_axis"]); ext[ta] = min(ext[ta], shp[ta])
                sl = (slice(int(r.z), int(r.z) + ext[0]), slice(int(r.y), int(r.y) + ext[1]),
                      slice(int(r.x), int(r.x) + ext[2]))
                taus.append(tau_gpu(void[sl], 0, a.device)[0])
            df["tau0"] = taus; df.to_csv(rw, index=False)
            json.dump(detect_plateau(df.to_dict("records")), open(os.path.join(d, "rev_summary.json"), "w"), indent=2)
        rm = os.path.join(d, "roi_metrics.csv")
        if os.path.exists(rm) and os.path.getsize(rm) > 5:
            df = pd.read_csv(rm)
            for i, r in df.iterrows():
                e = int(r.edge_vox); ext = [e] * 3
                if prm.get("thin_axis") is not None:
                    ta = int(prm["thin_axis"]); ext[ta] = min(e, shp[ta])
                sl = (slice(int(r.z), int(r.z) + ext[0]), slice(int(r.y), int(r.y) + ext[1]),
                      slice(int(r.x), int(r.x) + ext[2]))
                for ax in range(3):
                    t, deff = tau_gpu(void[sl], ax, a.device)
                    df.loc[i, f"tau_{ax}"] = t; df.loc[i, f"Deff_D0_{ax}"] = deff
            df.to_csv(rm, index=False)
        json.dump(dict(seconds=round(time.time() - t0, 1), engine="taufactor cuda"),
                  open(os.path.join(d, "tau_done.json"), "w"))
        print(f"[tau] {d} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
