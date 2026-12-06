#!/usr/bin/env python3
"""
p2/transport.py -- per-group REV + pore-network transport on one volume (HR, LR or SR).

Pipeline (identical for every modality; parameters in physical units):
  1. load grey crop -> classical 'local' segmentation (de-cup + Sauvola, window ~25 um,
     repo segment.py) -> solid / void; optional precomputed labels instead.
  2. envelope: given mask (tube annulus, disc band) or per-slice convex hull of the solid.
  3. REV (dREV, P1-style): windows of growing edge (um), 10 random placements per edge with
     >= 80 % inside the envelope; per window porosity, d50 pore diameter (local thickness),
     tortuosity factor along axis 0 (TauFactor, CPU), PNM permeability (axis 0, small windows).
     Plateau = window CV below tolerance at that edge and at every larger edge (up to two).
  4. Full transport on n ROIs at the REV edge (or the largest feasible): porosity (total,
     face-accessible), local thickness PSD (void and solid), SNOW2 -> OpenPNM network,
     StokesFlow permeability per axis with two throat definitions (area-equivalent and
     inscribed), tortuosity per axis + D_eff/D0, constrictivity (Holzer), accessible porosity
     vs probe diameter (cell sizes), throat wall shear stress at a fixed gradient, Euler density,
     specific surface.
Outputs (out_dir): rev_windows.csv, rev_summary.json, roi_metrics.csv, psd.csv,
accessibility.csv, throats.csv, pores.csv, params.json, qc_*.png
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MU = 8.9e-4                    # Pa s, water 25 C
PROBES_UM = (5, 7.5, 10, 12.5, 15, 20, 30, 50, 80)
WSS_GRAD = 1e6                 # Pa/m (= 1 kPa/mm) applied gradient for throat WSS
TOL = dict(porosity=0.025, d50_um=0.10, tau0=0.05, logK0=0.10)


# ------------------------------------------------------------------ io / segmentation
def load_grey(path, box=None):
    import tifffile, glob
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.tif")) + glob.glob(os.path.join(path, "*.tiff")))
        z0, z1 = (box[0], box[1]) if box else (0, len(files))
        sl = [tifffile.imread(f) for f in files[z0:z1]]
        v = np.stack([s[box[2]:box[3], box[4]:box[5]] if box else s for s in sl])
    else:
        with tifffile.TiffFile(path) as t:
            try:
                arr = t.asarray(out="memmap")
            except Exception:
                arr = t.asarray()
        v = arr[box[0]:box[1], box[2]:box[3], box[4]:box[5]] if box else arr
    return np.ascontiguousarray(v)


def segment(grey, voxel_um, fill=True):
    import segment as sg
    w = int(round(25 * 0.981 / voxel_um)); w = max(7, w + (w + 1) % 2)
    min_size = max(4, int(round(27 * (0.981 / voxel_um) ** 3)))
    void, solid, thr, _ = sg.segment_classical(grey.astype(np.float32), mode="local",
                                                local_window=w, fill=fill, min_size=min_size)
    return solid.astype(bool), dict(method="classical_local", window_vox=w, min_size=min_size,
                                    fill=fill, thr=float(thr))


def envelope(solid, mask=None):
    if mask is not None:
        return mask.astype(bool)
    import morphometry as mp
    return mp.sample_envelope(solid)


# ------------------------------------------------------------------ metrics
def lt_stats(im, voxel_um, prefix):
    import porespy as ps
    if im.sum() < 10:
        return {f"{prefix}_d10_um": np.nan, f"{prefix}_d50_um": np.nan, f"{prefix}_d90_um": np.nan}, None
    lt = ps.filters.local_thickness(im, method="dt", sizes=25, approx=True)
    d = 2 * lt[im] * voxel_um
    q = np.percentile(d, [10, 50, 90])
    return {f"{prefix}_d10_um": float(q[0]), f"{prefix}_d50_um": float(q[1]),
            f"{prefix}_d90_um": float(q[2]), f"{prefix}_dmean_um": float(d.mean())}, d


def tau_axis(void, ax, threads=None):
    import torch, taufactor as tf
    if threads:
        torch.set_num_threads(threads)
    v = np.ascontiguousarray(np.moveaxis(void, ax, 0)).astype(np.float32)
    if v.mean() < 0.02:
        return np.nan, np.nan
    s = tf.Solver(v[None], device=torch.device("cpu"))
    s.solve(verbose=False)
    t = float(np.asarray(s.tau).ravel()[0]); deff = float(np.asarray(s.D_eff).ravel()[0])
    return t, deff


def network(void, voxel_um):
    import porespy as ps, openpnm as op
    vm = voxel_um * 1e-6
    snow = ps.networks.snow2(void, voxel_size=vm, boundary_width=3, accuracy="standard")
    pn = op.io.network_from_porespy(snow.network)
    h = op.utils.check_network_health(pn)
    bad = [np.asarray(h[k], int) for k in ("disconnected_pores", "isolated_pores")
           if h[k] is not None and len(h[k])]
    if bad:
        op.topotools.trim(network=pn, pores=np.unique(np.concatenate(bad)))
    return pn


AX = {0: ("zmin", "zmax"), 1: ("ymin", "ymax"), 2: ("xmin", "xmax")}


def _labels(pn, ax):
    """porespy boundary labels: try xmin.. names (porespy uses x,y,z = array axes 0,1,2)."""
    names = {0: ("xmin", "xmax"), 1: ("ymin", "ymax"), 2: ("zmin", "zmax")}[ax]
    pin, pout = pn.pores(names[0]), pn.pores(names[1])
    return pin, pout


def stokes(pn, shape, voxel_um, ax, throat_def="equivalent"):
    import openpnm as op
    vm = voxel_um * 1e-6
    L = np.where(pn["throat.total_length"] <= 0, vm, pn["throat.total_length"])
    if throat_def == "equivalent":
        A = pn["throat.cross_sectional_area"]
    else:
        A = np.pi * (pn["throat.inscribed_diameter"] / 2) ** 2
    g = A ** 2 / (8 * np.pi * MU * L)
    pin, pout = _labels(pn, ax)
    if pin.size == 0 or pout.size == 0:
        return np.nan, None
    ph = op.phase.Phase(network=pn)
    ph["throat.hydraulic_conductance"] = g
    sf = op.algorithms.StokesFlow(network=pn, phase=ph)
    span = shape[ax] * vm
    dP = WSS_GRAD * span
    sf.set_value_BC(pores=pin, values=dP); sf.set_value_BC(pores=pout, values=0.0)
    sf.run()
    Q = abs(float(sf.rate(pores=pin)[0]))
    face = np.prod([shape[i] for i in range(3) if i != ax]) * vm ** 2
    K = Q * MU * span / (face * dP)
    p = sf["pore.pressure"]; c = pn["throat.conns"]
    q_t = np.abs(g * (p[c[:, 0]] - p[c[:, 1]]))
    r = pn["throat.inscribed_diameter"] / 2
    wss = 4 * MU * q_t / (np.pi * np.maximum(r, vm / 2) ** 3)
    return K, wss


def accessibility(void, voxel_um, ax=0):
    """Largest-accessible-sphere analysis from the inlet face (axis ax, min side): for each probe
    diameter d, sphere centres = void voxels with distance-to-solid >= d/2; keep centre clusters
    (26-connected) touching the inlet face; accessible void = centres dilated by d/2. Returns the
    accessible fraction of void per d, whether the probe reaches the outlet face, and r_min50
    (median radius of the invasion-limited PSD, for constrictivity)."""
    import edt, cc3d
    dt = edt.edt(void.astype(np.uint8), parallel=8) * voxel_um          # um to nearest solid
    tot = max(int(void.sum()), 1)
    out, through = {}, {}
    sl0 = [slice(None)] * 3; sl0[ax] = 0; sl1 = [slice(None)] * 3; sl1[ax] = -1
    inv_r = np.zeros(void.shape, np.float32)                              # invasion radius map
    dperc = 0.0; depth95 = {}
    for d in sorted(set(PROBES_UM) | {2 * voxel_um, 2, 3, 4, 6, 8, 25, 40, 60, 100}):
        r = d / 2.0
        centres = dt >= max(r, voxel_um * 0.5)
        if not centres.any():
            out_v, thr_v = 0.0, False
        else:
            lab = cc3d.connected_components(centres.astype(np.uint8), connectivity=26)
            keep = np.unique(lab[tuple(sl0)]); keep = keep[keep > 0]
            if keep.size == 0:
                out_v, thr_v = 0.0, False; acc = None
            else:
                cen = np.isin(lab, keep)
                thr_v = bool(cen[tuple(sl1)].any())
                dd = edt.edt((~cen).astype(np.uint8), parallel=8) * voxel_um
                acc = (dd <= r) & void
                out_v = float(acc.sum() / tot)
                inv_r[acc & (inv_r < r)] = r
                if thr_v:
                    dperc = max(dperc, d)
                if d in PROBES_UM:
                    depth95[d] = float(np.percentile(np.nonzero(acc)[ax], 95) * voxel_um) if acc.any() else 0.0
        if d in PROBES_UM:
            out[d] = out_v; through[d] = thr_v
    radii = inv_r[void & (inv_r > 0)]
    r_min50 = float(np.median(radii)) if radii.size else np.nan
    return out, through, r_min50, dperc, depth95


def betti(void, solid, voxel_um):
    """b0 (solid components, 26-conn), b2 (enclosed void cavities not touching the border),
    chi of the solid (skimage, 26-conn), b1 = b0 + b2 - chi; densities per mm^3."""
    import cc3d
    from skimage.measure import euler_number
    lab_s, b0 = cc3d.connected_components(solid.astype(np.uint8), connectivity=26, return_N=True)
    lab_v, nv = cc3d.connected_components(void.astype(np.uint8), connectivity=6, return_N=True)
    border = set()
    for sl in (np.s_[0], np.s_[-1]):
        border |= set(np.unique(lab_v[sl])); border |= set(np.unique(lab_v[:, sl]))
        border |= set(np.unique(lab_v[:, :, sl]))
    border.discard(0)
    b2 = nv - len(border)
    chi = euler_number(solid, connectivity=3)
    b1 = b0 + b2 - chi
    vol = solid.size * (voxel_um * 1e-3) ** 3
    sizes = np.bincount(lab_v.ravel())[1:]
    lcf = float(sizes.max() / max(void.sum(), 1)) if sizes.size else np.nan
    return dict(b0=int(b0), b1=int(b1), b2=int(b2), chi_solid=int(chi), b0_per_mm3=b0 / vol,
                b1_per_mm3=b1 / vol, b2_per_mm3=b2 / vol, void_largest_cluster_frac=lcf)


def euler_density(void, voxel_um):
    from skimage.measure import euler_number
    chi = euler_number(void, connectivity=3)
    vol_mm3 = void.size * (voxel_um * 1e-3) ** 3
    return float(chi / vol_mm3)


def ssa(solid, voxel_um):
    from skimage.measure import marching_cubes, mesh_surface_area
    if solid.all() or not solid.any():
        return np.nan
    v, f, _, _ = marching_cubes(np.pad(solid, 1).astype(np.float32), 0.5, step_size=2)
    return float(mesh_surface_area(v, f) * voxel_um ** 2 / (solid.size * voxel_um ** 3))  # 1/um


def full_metrics(solid, env, voxel_um, axes=(0, 1, 2), want_tables=False, threads=6, do_tau=True):
    out, tabs, err = {}, {}, {}
    void = (~solid) & env
    out["porosity"] = float(void.sum() / max(env.sum(), 1))
    out["env_frac"] = float(env.mean())
    try:
        import morphometry as mp
        for ax in axes:
            vv = np.moveaxis(void, ax, 0); ee = np.moveaxis(env, ax, 0)
            out[f"porosity_accessible_{ax}"] = mp.porosity_metrics(vv, ee)[1]
    except Exception as e:
        err["acc"] = repr(e)
    try:
        s, d = lt_stats(void, voxel_um, "pore_lt"); out.update(s); tabs["pore_lt"] = d
        s, d = lt_stats(solid & env, voxel_um, "solid_lt"); out.update(s); tabs["solid_lt"] = d
    except Exception as e:
        err["lt"] = repr(e)
    for ax in (axes if do_tau else ()):
        try:
            t, deff = tau_axis(void, ax, threads)
            out[f"tau_{ax}"] = t; out[f"Deff_D0_{ax}"] = deff
        except Exception as e:
            err[f"tau{ax}"] = repr(e)
    try:
        acc, thr, rmin, dperc, dep = accessibility(void, voxel_um, 0)
        out["d_perc_um"] = dperc
        for d, v in dep.items():
            out[f"depth95_um_d{d}"] = v
        for d, v in acc.items():
            out[f"access_frac_d{d}"] = v
        for d, v in thr.items():
            out[f"through_d{d}"] = v
        rmax = out.get("pore_lt_d50_um", np.nan) / 2
        out["r_min50_um"] = rmin; out["constrictivity"] = float((rmin / rmax) ** 2) if rmax > 0 else np.nan
    except Exception as e:
        err["access"] = repr(e)
    try:
        pn = network(void, voxel_um)
        out["n_pores"] = int(pn.Np); out["n_throats"] = int(pn.Nt)
        pd_ = pn["pore.equivalent_diameter"] * 1e6; ti = pn["throat.inscribed_diameter"] * 1e6
        te = pn["throat.equivalent_diameter"] * 1e6 if "throat.equivalent_diameter" in pn else ti * np.nan
        Z = np.bincount(pn["throat.conns"].ravel(), minlength=pn.Np)
        out.update(pore_d50_um=float(np.median(pd_)), throat_ins_d50_um=float(np.median(ti)),
                   throat_eq_d50_um=float(np.nanmedian(te)), coordination_mean=float(Z.mean()))
        wss_all = []
        for ax in axes:
            for tdef in ("equivalent", "inscribed"):
                K, wss = stokes(pn, void.shape, voxel_um, ax, tdef)
                out[f"K_{tdef}_{ax}_m2"] = K
                out[f"log10K_{tdef}_{ax}"] = float(np.log10(K)) if K and K > 0 else np.nan
                if tdef == "inscribed" and wss is not None:
                    out[f"wss_med_Pa_{ax}"] = float(np.median(wss)); out[f"wss_p95_Pa_{ax}"] = float(np.percentile(wss, 95))
                    wss_all.append(wss)
        if want_tables:
            tabs["pores"] = dict(d_um=pd_, Z=Z)
            tabs["throats"] = dict(ins_um=ti, eq_um=te, wss_ax0=wss_all[0] if wss_all else np.full(len(ti), np.nan))
    except Exception as e:
        err["pnm"] = repr(e)
    try:
        out["euler_density_per_mm3"] = euler_density(void, voxel_um)
    except Exception as e:
        err["euler"] = repr(e)
    try:
        out.update(betti(void, solid & env, voxel_um))
    except Exception as e:
        err["betti"] = repr(e)
    try:
        out["ssa_per_um"] = ssa(solid & env, voxel_um)
    except Exception as e:
        err["ssa"] = repr(e)
    out["errors"] = json.dumps(err) if err else ""
    return out, tabs


# ------------------------------------------------------------------ REV
def window_metrics(solid, env, voxel_um, do_tau, do_perm, threads, do_lt=True):
    void = (~solid) & env
    r = dict(porosity=float(void.sum() / max(env.sum(), 1)))
    try:
        r["d50_um"] = lt_stats(void, voxel_um, "p")[0]["p_d50_um"] if do_lt else np.nan
    except Exception:
        r["d50_um"] = np.nan
    if do_tau:
        try:
            r["tau0"] = tau_axis(void, 0, threads)[0]
        except Exception:
            r["tau0"] = np.nan
    if do_perm:
        try:
            pn = network(void, voxel_um)
            K, _ = stokes(pn, void.shape, voxel_um, 0, "equivalent")
            r["logK0"] = float(np.log10(K)) if K and K > 0 else np.nan
        except Exception:
            r["logK0"] = np.nan
    return r


def rev(solid, env, voxel_um, n_win=10, seed=0, min_um=50, n_sizes=8, threads=6,
        tau_max_vox=320, perm_max_vox=240, thin_axis=None, do_tau=True):
    rng = np.random.default_rng(seed)
    shp = np.array(solid.shape)
    # cap at 0.7 x the dimension so the largest windows are still distinct placements
    max_vox = int(0.7 * (shp.min() if thin_axis is None else np.delete(shp, thin_axis).min()))
    min_vox = max(8, int(round(min_um / voxel_um)))
    if max_vox <= min_vox:
        return [], {}
    sizes = np.unique(np.geomspace(min_vox, max_vox, n_sizes).astype(int))
    rows = []
    for e in sizes:
        ext = np.array([e, e, e])
        if thin_axis is not None:
            ext[thin_axis] = min(e, shp[thin_axis])
        got = 0
        for _ in range(60 * n_win):
            if got >= n_win:
                break
            o = [int(rng.integers(0, shp[i] - ext[i] + 1)) for i in range(3)]
            sl = tuple(slice(o[i], o[i] + ext[i]) for i in range(3))
            ef = env[sl].mean()
            if ef < 0.8:
                continue
            m = window_metrics(solid[sl], env[sl], voxel_um, do_tau and e <= tau_max_vox, e <= perm_max_vox, threads, e <= 330)
            rows.append(dict(edge_vox=int(e), edge_um=float(e * voxel_um), z=o[0], y=o[1], x=o[2],
                             env_frac=float(ef), **m))
            got += 1
    summ = detect_plateau(rows)
    return rows, summ


def detect_plateau(rows):
    import pandas as pd
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    res = {}
    for m, tol in TOL.items():
        if m not in df:
            continue
        g = df.groupby("edge_um")[m].agg(["mean", "std", "count"]).dropna()
        g = g[g["count"] >= 3]
        if g.empty:
            res[m] = dict(rev_um=None, status="no data"); continue
        if m == "logK0":
            cv = g["std"]                       # absolute SD in log10 units
        else:
            cv = g["std"] / g["mean"].abs()
        if m == "porosity":
            cv = g["std"]                       # absolute (porosity fraction)
        ok = (cv <= tol).values
        edges = g.index.values
        rev_um = None
        for i in range(len(ok)):
            if ok[i:min(len(ok), i + 3)].all() and (len(ok) - i) >= 2:
                rev_um = float(edges[i]); break
        res[m] = dict(rev_um=rev_um, status="reached" if rev_um else "not reached",
                      max_edge_um=float(edges.max()), cv_curve=dict(zip(map(float, edges), map(float, cv.values))))
    return res


def qc_png(grey, solid, env, out_png, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    z = grey.shape[0] // 2
    g = grey[z].astype(np.float32); lo, hi = np.percentile(g, [1, 99.5])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(g, cmap="gray", vmin=lo, vmax=hi); ax[0].set_title("grey")
    ax[1].imshow(g, cmap="gray", vmin=lo, vmax=hi); ax[1].contour(solid[z], [0.5], colors="r", linewidths=0.4)
    ax[1].contour(env[z], [0.5], colors="c", linewidths=0.8); ax[1].set_title("solid (red), envelope (cyan)")
    yy = grey.shape[1] // 2
    ax[2].imshow(grey[:, yy].astype(np.float32), cmap="gray", vmin=lo, vmax=hi, aspect="auto")
    ax[2].contour(solid[:, yy], [0.5], colors="r", linewidths=0.4); ax[2].set_title("xz")
    for a in ax:
        a.axis("off")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(out_png, dpi=90); plt.close(fig)


def rev_plot(rows, summ, out_png, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, pandas as pd
    df = pd.DataFrame(rows); ms = [m for m in TOL if m in df]
    fig, ax = plt.subplots(1, len(ms), figsize=(4 * len(ms), 3.5))
    for a, m in zip(np.atleast_1d(ax), ms):
        a.scatter(df.edge_um, df[m], s=8, alpha=0.5)
        g = df.groupby("edge_um")[m].mean(); a.plot(g.index, g.values, "k-")
        r = summ.get(m, {}).get("rev_um")
        if r:
            a.axvline(r, color="r", ls="--")
        a.set_xscale("log"); a.set_xlabel("window edge (um)"); a.set_title(f"{m}: {summ.get(m, {}).get('status')}")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(out_png, dpi=90); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", required=True, help="grey volume (tif / folder) or label tif with --labels")
    ap.add_argument("--labels", action="store_true", help="--vol is already solid=1 labels")
    ap.add_argument("--mask", help="envelope mask tif (same shape)")
    ap.add_argument("--box", nargs=6, type=int, help="z0 z1 y0 y1 x0 x1 crop in --vol")
    ap.add_argument("--voxel", type=float, required=True)
    ap.add_argument("--group", required=True); ap.add_argument("--modality", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fill", action="store_true", help="do not rim-fill (porogen/2PP walls)")
    ap.add_argument("--thin-axis", type=int, default=None)
    ap.add_argument("--n-roi", type=int, default=5)
    ap.add_argument("--n-win", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-roi-vox", type=int, default=400)
    ap.add_argument("--tau", action="store_true", help="compute TauFactor on CPU here (slow); "
                    "default: left to p2/tau_blocks.py on the GPU queue")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch; torch.set_num_threads(a.threads)
    t0 = time.time()
    grey = load_grey(a.vol, a.box)
    if a.labels:
        solid, seg = grey > 0, dict(method="precomputed_labels")
    else:
        solid, seg = segment(grey, a.voxel, fill=not a.no_fill)
    mask = load_grey(a.mask, a.box) > 0 if a.mask else None
    env = envelope(solid, mask)
    np.save(os.path.join(a.out, "solid_packed.npy"), np.packbits(solid))
    np.save(os.path.join(a.out, "env_packed.npy"), np.packbits(env))
    qc_png(grey, solid, env, os.path.join(a.out, "qc_segmentation.png"), f"{a.group} {a.modality}")
    params = dict(vars(a), seg=seg, shape=list(solid.shape), tol=TOL, probes_um=PROBES_UM,
                  wss_grad_Pa_per_m=WSS_GRAD, mu=MU)
    try:
        from p2.datahash import env_versions, git_sha
        params.update(env=env_versions(), git_sha=git_sha())
    except Exception:
        pass
    json.dump(params, open(os.path.join(a.out, "params.json"), "w"), indent=2, default=str)
    import pandas as pd
    rows, summ = rev(solid, env, a.voxel, n_win=a.n_win, seed=a.seed, threads=a.threads, thin_axis=a.thin_axis, do_tau=a.tau)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "rev_windows.csv"), index=False)
    json.dump(summ, open(os.path.join(a.out, "rev_summary.json"), "w"), indent=2)
    if rows:
        rev_plot(rows, summ, os.path.join(a.out, "qc_rev.png"), f"{a.group} {a.modality}")
    # ROI edge: largest REV over metrics, capped by volume and max-roi-vox
    revs = [v["rev_um"] for v in summ.values() if v.get("rev_um")]
    shp = np.array(solid.shape)
    cap = int(min(a.max_roi_vox, shp.min() if a.thin_axis is None else np.delete(shp, a.thin_axis).min()))
    e = int(min(cap, round(max(revs) / a.voxel))) if revs else cap
    rng = np.random.default_rng(a.seed + 1)
    out_rows, psd, acc_rows = [], [], []
    tried = 0
    while len(out_rows) < a.n_roi and tried < 300:
        tried += 1
        ext = np.array([e, e, e])
        if a.thin_axis is not None:
            ext[a.thin_axis] = min(e, shp[a.thin_axis])
        o = [int(rng.integers(0, shp[i] - ext[i] + 1)) for i in range(3)]
        sl = tuple(slice(o[i], o[i] + ext[i]) for i in range(3))
        if env[sl].mean() < 0.8:
            continue
        m, tabs = full_metrics(solid[sl], env[sl], a.voxel, want_tables=True, threads=a.threads, do_tau=a.tau)
        rid = len(out_rows)
        out_rows.append(dict(group=a.group, modality=a.modality, roi=rid, edge_vox=int(e),
                             edge_um=float(e * a.voxel), z=o[0], y=o[1], x=o[2], **m))
        for k in ("pore_lt", "solid_lt"):
            if tabs.get(k) is not None:
                h, b = np.histogram(tabs[k], bins=np.arange(0, 301, 2.5))
                psd += [dict(group=a.group, modality=a.modality, roi=rid, phase=k, bin_lo_um=b[i],
                             count=int(h[i])) for i in range(len(h))]
        if "throats" in tabs:
            pd.DataFrame(dict(roi=rid, **tabs["throats"])).to_csv(
                os.path.join(a.out, "throats.csv"), mode="a", index=False,
                header=not os.path.exists(os.path.join(a.out, "throats.csv")))
            pd.DataFrame(dict(roi=rid, **tabs["pores"])).to_csv(
                os.path.join(a.out, "pores.csv"), mode="a", index=False,
                header=not os.path.exists(os.path.join(a.out, "pores.csv")))
        print(f"[roi {rid}] edge {e} vox  porosity={m.get('porosity'):.3f}  tau0={m.get('tau_0')}  "
              f"logK0={m.get('log10K_equivalent_0')}  ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(out_rows).to_csv(os.path.join(a.out, "roi_metrics.csv"), index=False)
    pd.DataFrame(psd).to_csv(os.path.join(a.out, "psd.csv"), index=False)
    json.dump(dict(seconds=round(time.time() - t0, 1), n_roi=len(out_rows), roi_edge_vox=e),
              open(os.path.join(a.out, "done.json"), "w"))
    print(f"[done] {a.group} {a.modality} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
