#!/usr/bin/env python3
"""
p2/pnm_compare.py -- reproducible comparison of pore-network geometry / conductance models on the
SAME SNOW2 extraction, seed and voxels (config/pnm_compare.yaml).

For each finished p2/transport.py ROI: central cube (cube_vox) -> one SNOW2 extraction ->
  * every OpenPNM geometry collection: hydraulic + diffusive conductances from the collection's
    size factors -> StokesFlow K (axis flow_axis) and FickianDiffusion network tortuosity
    tau = porosity / (D_eff / D0);
  * image-based diffusive size factors (PoreSpy diffusive_size_factor_DNS, and _AI if it loads)
    on the SNOW2 topology -> network tau;
  * a medial-axis skeleton graph (skan) with integrated hydraulic and diffusive resistances.
Every variant is repeated `repeats` times for run-to-run reproducibility.
Output: <roi dir>/pnm_compare.csv (long: roi, variant, repeat, K_m2, tau, n_pores, error).
"""
from __future__ import annotations
import argparse, copy, glob, json, os, sys, time, traceback
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def labels(pn, ax):
    names = {0: ("xmin", "xmax"), 1: ("ymin", "ymax"), 2: ("zmin", "zmax")}[ax]
    return pn.pores(names[0]), pn.pores(names[1])


def trim_health(pn, op):
    for _ in range(10):
        h = op.utils.check_network_health(pn)
        bad = np.union1d(np.asarray(h["isolated_pores"] or [], int), np.asarray(h["disconnected_pores"] or [], int))
        if bad.size == 0:
            break
        op.topotools.trim(network=pn, pores=bad)


def solve_network(pn, op, shape, vx_m, ax, mu, porosity, g_h=None, g_d=None):
    """K from StokesFlow and tau from FickianDiffusion with given (or model) conductances."""
    pin, pout = labels(pn, ax)
    if pin.size == 0 or pout.size == 0:
        return np.nan, np.nan
    span = shape[ax] * vx_m; face = np.prod([shape[i] for i in range(3) if i != ax]) * vx_m ** 2
    ph = op.phase.Phase(network=pn)
    ph["pore.viscosity"] = mu; ph["pore.diffusivity"] = 1.0
    K = tau = np.nan
    if g_h is None and "throat.hydraulic_size_factors" in pn:
        ph.add_model(propname="throat.hydraulic_conductance", model=op.models.physics.hydraulic_conductance.generic_hydraulic)
    elif g_h is not None:
        ph["throat.hydraulic_conductance"] = g_h
    if "throat.hydraulic_conductance" in ph:
        sf = op.algorithms.StokesFlow(network=pn, phase=ph)
        sf.set_value_BC(pores=pin, values=1.0); sf.set_value_BC(pores=pout, values=0.0); sf.run()
        Q = abs(float(sf.rate(pores=pin)[0])); K = Q * mu * span / face
    if g_d is None and "throat.diffusive_size_factors" in pn:
        ph.add_model(propname="throat.diffusive_conductance", model=op.models.physics.diffusive_conductance.generic_diffusive)
    elif g_d is not None:
        ph["throat.diffusive_conductance"] = g_d
    if "throat.diffusive_conductance" in ph:
        fd = op.algorithms.FickianDiffusion(network=pn, phase=ph)
        fd.set_value_BC(pores=pin, values=1.0); fd.set_value_BC(pores=pout, values=0.0); fd.run()
        N = abs(float(fd.rate(pores=pin)[0])); deff = N * span / face   # D0 = 1
        tau = porosity / deff if deff > 0 else np.nan
    return K, tau


def skeleton_graph(void, vx_um, ax, mu):
    """Medial-axis graph: nodes = skeleton junctions/endpoints, edges = skan branches with
    R_h = sum 8 mu dl / (pi r^4) and R_d = sum dl / (pi r^2) along the path (r from the EDT)."""
    import edt
    from skimage.morphology import skeletonize
    from skan import Skeleton
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    pw = [(0, 0)] * 3; pw[ax] = (3, 3)                     # fluid reservoirs so the skeleton reaches both faces
    void = np.pad(void, pw, constant_values=True)
    dt = edt.edt(void.astype(np.uint8)) * vx_um * 1e-6
    sk = skeletonize(void)
    S = Skeleton(sk.astype(bool))
    rows, cols, gh, gd, rmin = [], [], [], [], []
    for i in range(S.n_paths):
        idx = S.path(i)
        co = S.coordinates[idx].astype(int)
        r = np.maximum(dt[co[:, 0], co[:, 1], co[:, 2]], 0.5 * vx_um * 1e-6)
        dl = np.r_[np.linalg.norm(np.diff(co, axis=0), axis=1), 0] * vx_um * 1e-6
        dl = np.where(dl == 0, vx_um * 1e-6 * 0.5, dl)
        Rh = float(np.sum(8 * mu * dl / (np.pi * r ** 4))); Rd = float(np.sum(dl / (np.pi * r ** 2)))
        rows.append(idx[0]); cols.append(idx[-1]); gh.append(1 / Rh); gd.append(1 / Rd); rmin.append(r.min())
    rows, cols = np.array(rows), np.array(cols)
    nodes = np.unique(np.r_[rows, cols]); remap = {n: k for k, n in enumerate(nodes)}
    a_ = np.array([remap[x] for x in rows]); b_ = np.array([remap[x] for x in cols])
    coords = S.coordinates[nodes]
    L = void.shape[ax]; inl = coords[:, ax] <= 3; outl = coords[:, ax] >= L - 4
    porosity = void[tuple(slice(3, -3) if i == ax else slice(None) for i in range(3))].mean()
    if not inl.any() or not outl.any():
        return np.nan, np.nan, len(nodes), np.nan
    from scipy.sparse.csgraph import connected_components
    nn_ = len(nodes)
    adj = coo_matrix((np.ones(len(a_)), (a_, b_)), shape=(nn_, nn_))
    _, comp = connected_components(adj, directed=False)
    good = np.intersect1d(np.unique(comp[inl]), np.unique(comp[outl]))
    keepn = np.isin(comp, good)
    if not keepn.any():
        return 0.0, np.inf, len(nodes), np.nan                # no face-to-face skeleton path
    ke = keepn[a_] & keepn[b_]
    newid = -np.ones(nn_, int); newid[keepn] = np.arange(keepn.sum())
    a_, b_ = newid[a_[ke]], newid[b_[ke]]; gh = list(np.array(gh)[ke]); gd = list(np.array(gd)[ke])
    inl, outl = inl[keepn], outl[keepn]; nodes = nodes[keepn]
    span = (L - 6) * vx_um * 1e-6; face = np.prod([void.shape[i] for i in range(3) if i != ax]) * (vx_um * 1e-6) ** 2
    out = []
    for g in (np.array(gh), np.array(gd)):
        n = len(nodes)
        A = coo_matrix((np.r_[g, g, -g, -g], (np.r_[a_, b_, a_, b_], np.r_[a_, b_, b_, a_])), shape=(n, n)).tocsr()
        fixed = inl | outl; val = np.where(inl, 1.0, 0.0)
        free = ~fixed
        Aff = A[free][:, free]; rhs = -A[free][:, fixed] @ val[fixed]
        p = val.copy()
        if free.any():
            p[free] = spsolve(Aff.tocsc(), rhs)
        flux = A[inl] @ p
        out.append(abs(float(flux.sum())))
    Q, N = out
    pass
    K = Q * mu * span / face
    deff = N * span / face
    return K, (porosity / deff if deff > 0 else np.nan), len(nodes), float(np.median(rmin) * 2e6)


def run_roi(void, vx_um, cfg, log, dns=True):
    import porespy as ps, openpnm as op
    np.random.seed(cfg["seed"])
    ax = cfg["flow_axis"]; mu = cfg["mu_pa_s"]; vx_m = vx_um * 1e-6; por = float(void.mean())
    rows = []
    log(f"  [pnm] snow2 on {void.shape} ..."); t0 = time.time()
    snow = ps.networks.snow2(void, voxel_size=vx_m, boundary_width=cfg["snow2"]["boundary_width"],
                             accuracy=cfg["snow2"]["accuracy"])
    log(f"  [pnm] snow2 done {time.time() - t0:.0f}s, {snow.network['pore.coords'].shape[0]} pores")
    for rep in range(cfg["repeats"]):
        for geo in cfg["geometry_collections"]:
            for arm in ("img", "p1"):
                t = time.time(); log(f"  [pnm] {arm}:{geo} ...")
                try:
                    pn = op.io.network_from_porespy(copy.deepcopy(snow.network))
                    coll = copy.deepcopy(getattr(op.models.collections.geometry, geo))
                    if arm == "img":
                        # image-measured sizes; the collection only supplies conduit shape factors
                        for k in ("pore.seed", "pore.max_size", "pore.diameter", "throat.max_size", "throat.diameter"):
                            coll.pop(k, None)
                        cn = pn["throat.conns"]; xyz = pn["pore.coords"]
                        dist = np.linalg.norm(xyz[cn[:, 0]] - xyz[cn[:, 1]], axis=1)
                        dmin = np.full(pn.Np, np.inf); np.minimum.at(dmin, cn[:, 0], dist); np.minimum.at(dmin, cn[:, 1], dist)
                        pn["pore.diameter"] = np.minimum(pn["pore.inscribed_diameter"], 0.95 * dmin)   # no sphere overlap
                        pdm = pn["pore.diameter"][cn].min(axis=1)
                        pn["throat.diameter"] = np.minimum(pn["throat.inscribed_diameter"], 0.99 * pdm)
                    elif "pore.seed" in coll:
                        coll["pore.seed"]["seed"] = int(cfg["seed"])      # P1 semantics, made reproducible
                    pn.add_model_collection(coll, domain="all")
                    pn.regenerate_models()
                    trim_health(pn, op)
                    K, tau = solve_network(pn, op, void.shape, vx_m, ax, mu, por)
                    td = float(np.median(pn["throat.diameter"]) * 1e6) if "throat.diameter" in pn else np.nan
                    rows.append(dict(variant=f"{arm}:{geo}", repeat=rep, K_m2=K, tau=tau, n_pores=int(pn.Np), throat_d50_um=td,
                                     seconds=round(time.time() - t, 2), error="",
                                     applicable=not geo.endswith("rectangles")))
                except Exception as e:
                    rows.append(dict(variant=f"{arm}:{geo}", repeat=rep, K_m2=np.nan, tau=np.nan, n_pores=0,
                                     seconds=round(time.time() - t, 2), error=f"{type(e).__name__}: {e}"[:300],
                                     applicable=not geo.endswith("rectangles")))
        if dns and rep == 0 and cfg["image_based"].get("diffusive_size_factor_DNS"):
            t = time.time(); log("  [pnm] DNS ...")
            try:
                pn = op.io.network_from_porespy(copy.deepcopy(snow.network))
                pn.add_model_collection(op.models.collections.geometry.spheres_and_cylinders, domain="all")
                pn.regenerate_models()
                sf = ps.networks.diffusive_size_factor_DNS(snow.regions, throat_conns=pn["throat.conns"], voxel_size=vx_m)
                trim_before = pn.Np
                K, tau = solve_network(pn, op, void.shape, vx_m, ax, mu, por, g_h=None, g_d=np.asarray(sf, float))
                try:
                    from p2.transport import tau_axis
                    tref = tau_axis(void, ax, 8)[0]
                except Exception:
                    tref = np.nan
                rows.append(dict(variant="image:diffusive_DNS(+sph_cyl hydraulic)", repeat=rep, K_m2=np.nan, tau=tau,
                                 tau_voxel_ref_same_cube=tref, n_pores=int(trim_before), seconds=round(time.time() - t, 2), error=""))
            except Exception as e:
                rows.append(dict(variant="image:diffusive_DNS(+sph_cyl hydraulic)", repeat=rep, K_m2=np.nan, tau=np.nan,
                                 n_pores=0, seconds=round(time.time() - t, 2), error=f"{type(e).__name__}: {e}"[:300]))
        if cfg["image_based"].get("diffusive_size_factor_AI"):
            try:
                import tensorflow  # noqa: F401
                pn = op.io.network_from_porespy(copy.deepcopy(snow.network))
                sf = ps.networks.diffusive_size_factor_AI(snow.regions, throat_conns=pn["throat.conns"], voxel_size=vx_m)
                pn.add_model_collection(op.models.collections.geometry.spheres_and_cylinders, domain="all"); pn.regenerate_models()
                K, tau = solve_network(pn, op, void.shape, vx_m, ax, mu, por, g_d=np.asarray(sf, float))
                rows.append(dict(variant="image:diffusive_AI", repeat=rep, K_m2=np.nan, tau=tau, n_pores=int(pn.Np), seconds=0, error=""))
            except Exception as e:
                rows.append(dict(variant="image:diffusive_AI", repeat=rep, K_m2=np.nan, tau=np.nan, n_pores=0, seconds=0,
                                 error=f"unavailable: {type(e).__name__}: {e}"[:300]))
        if cfg.get("skeleton_graph"):
            t = time.time(); log("  [pnm] skeleton ...")
            try:
                K, tau, nn, td = skeleton_graph(void, vx_um, ax, mu)
                rows.append(dict(variant="skeleton_graph", repeat=rep, K_m2=K, tau=tau, n_pores=int(nn), throat_d50_um=td,
                                 seconds=round(time.time() - t, 2), error=""))
            except Exception as e:
                rows.append(dict(variant="skeleton_graph", repeat=rep, K_m2=np.nan, tau=np.nan, n_pores=0,
                                 seconds=round(time.time() - t, 2), error=f"{type(e).__name__}: {e}"[:300]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "config", "pnm_compare.yaml"))
    ap.add_argument("--dirs", nargs="*", help="explicit transport output dirs")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dirs = a.dirs or sorted({os.path.dirname(p) for r in a.roots for p in glob.glob(os.path.join(r, "**", "done.json"), recursive=True)})
    for d in dirs:
        if os.path.exists(os.path.join(d, "pnm_compare.csv")):
            continue
        prm = json.load(open(os.path.join(d, "params.json"))); shp = tuple(prm["shape"]); n = int(np.prod(shp))
        solid = np.unpackbits(np.load(os.path.join(d, "solid_packed.npy")))[:n].reshape(shp).astype(bool)
        env = np.unpackbits(np.load(os.path.join(d, "env_packed.npy")))[:n].reshape(shp).astype(bool)
        vx = float(prm["voxel"]); rois = pd.read_csv(os.path.join(d, "roi_metrics.csv")); out = []
        for _, r in rois.iterrows():
            e = int(r.edge_vox); c = min(cfg["cube_vox"], e)
            o = [int(r.z) + (e - c) // 2, int(r.y) + (e - c) // 2, int(r.x) + (e - c) // 2]
            sl = tuple(slice(o[k], o[k] + c) for k in range(3))
            void = ~(solid[sl] | ~env[sl])
            lg = lambda m: print(m, flush=True)
            try:
                rows = run_roi(void, vx, cfg, lg, dns=False)
            except Exception:
                rows = [dict(variant="ALL", repeat=0, error=traceback.format_exc()[-300:])]
            for x in rows:
                x.update(roi=int(r.roi), cube_vox=c, porosity=float(void.mean()))
            if int(r.roi) == 0 and cfg["image_based"].get("diffusive_size_factor_DNS"):
                cd = min(cfg["image_based"].get("dns_cube_vox", 128), e)
                o2 = [int(r.z) + (e - cd) // 2, int(r.y) + (e - cd) // 2, int(r.x) + (e - cd) // 2]
                sl2 = tuple(slice(o2[k], o2[k] + cd) for k in range(3))
                v2 = ~(solid[sl2] | ~env[sl2])
                c2 = dict(cfg, geometry_collections=[], skeleton_graph=False, repeats=1)
                try:
                    r2 = run_roi(v2, vx, c2, lg, dns=True)
                except Exception:
                    r2 = [dict(variant="image:diffusive_DNS(+sph_cyl hydraulic)", repeat=0, error=traceback.format_exc()[-300:])]
                for x in r2:
                    x.update(roi=int(r.roi), cube_vox=cd, porosity=float(v2.mean()))
                rows += r2
            out += rows
        df = pd.DataFrame(out)
        try:
            from p2.datahash import env_versions, git_sha
            df["git_sha"] = git_sha(); df["env"] = json.dumps(env_versions())
        except Exception:
            pass
        df.to_csv(os.path.join(d, "pnm_compare.csv"), index=False)
        print(f"[pnm] {d}: {len(df)} rows", flush=True)


if __name__ == "__main__":
    main()
