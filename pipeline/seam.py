"""seam.py -- intensity step across 96-voxel tile boundaries vs other planes, per axis.
Step at plane i = mean |v[i+1]-v[i]| over voxels where both are in FOV (v != 0). Boundary planes: i+1 = a tile start > 0
(tile starts on the inference grid, shifted by -off for core-cropped pair ROIs)."""
import sys, json, numpy as np, tifffile, torch
sys.path[:0] = ['/workspace/p2v3/sr_final/code']
import sr_final as S

def stats(v, off=0, n_full=None):
    out = {}
    for ax in range(3):
        n = v.shape[ax]; N = n_full[ax] if n_full else n
        st, t = S.starts(N, S.TILE); bnd = {s - off for s in st if s > 0}
        a = np.moveaxis(v, ax, 0)
        d = []
        for i in range(n - 1):
            p, q = a[i], a[i + 1]; m = (p != 0) & (q != 0)
            d.append(float(np.abs(q[m] - p[m]).mean()) if m.sum() > 1000 else np.nan)
        d = np.array(d); isb = np.array([(i + 1) in bnd for i in range(n - 1)])
        ok = ~np.isnan(d); b, o = d[isb & ok], d[~isb & ok]
        out[ax] = dict(n_bnd=int(len(b)), bnd=float(b.mean()), other=float(o.mean()), ratio=float(b.mean() / o.mean()),
                       z=float((b.mean() - o.mean()) / (o.std() / np.sqrt(len(b)))), other_p95=float(np.percentile(o, 95)), bnd_max=float(b.max()))
    return out

def show(name, r):
    print(name, " | ".join(f"ax{a}: bnd {x['bnd']:.4f} other {x['other']:.4f} ratio {x['ratio']:.2f} (z {x['z']:.1f}, n {x['n_bnd']}, bnd max {x['bnd_max']:.4f} vs other p95 {x['other_p95']:.4f})" for a, x in r.items()), flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "file":                     # file [off n0 n1 n2]
        v = tifffile.imread(sys.argv[2]).astype(np.float32)
        off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        nf = [int(x) for x in sys.argv[4:7]] if len(sys.argv) > 6 else None
        show(sys.argv[2], stats(v, off, nf))
    elif mode == "single":                 # single PACKDIR BLOCK CKPT... : SR of one crop block (norm from the whole group), each ckpt alone + ensemble
        pd_, bi, cks = sys.argv[2], int(sys.argv[3]), sys.argv[4:]
        P = json.load(open(f"{pd_}/pack.json")); f = float(P["meta"]["voxel_um"]) / S.HR_VOX
        ups, fovs = [], []
        for i in range(len(P["blocks"])):
            raw = tifffile.imread(f"{pd_}/b{i}_lr.tif").astype(np.float32)
            ups.append(S.upsample(raw, f)); fovs.append(S.upsample((raw > 0).astype(np.float32), f, "nearest") > 0.5)
        lo, hi = S.norm_pts(np.concatenate([u[m] for u, m in zip(ups, fovs)]), np.ones(sum(int(m.sum()) for m in fovs), bool))
        x = (ups[bi] - lo) / (hi - lo); x[~fovs[bi]] = 0
        nets, info = S.load_nets(cks)
        x_st = stats(np.where(fovs[bi], x, 0)); show("trilinear input", x_st)
        for k, n in enumerate(nets):
            s = S.infer([n], x, 1); s[~fovs[bi]] = 0; show(f"single {cks[k].split('/')[-2]}", stats(s))
        s = S.infer(nets, x, 1); s[~fovs[bi]] = 0; show("ensemble", stats(s))

def main2():
    """seam2 PACKDIR BLOCK CKPT...: ensemble, hard cut vs blend, same input."""
    pd_, bi, cks = sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    P = json.load(open(f"{pd_}/pack.json")); f = float(P["meta"]["voxel_um"]) / S.HR_VOX
    ups, fovs = [], []
    for i in range(len(P["blocks"])):
        raw = tifffile.imread(f"{pd_}/b{i}_lr.tif").astype(np.float32)
        ups.append(S.upsample(raw, f)); fovs.append(S.upsample((raw > 0).astype(np.float32), f, "nearest") > 0.5)
    lo, hi = S.norm_pts(np.concatenate([u[m] for u, m in zip(ups, fovs)]), np.ones(sum(int(m.sum()) for m in fovs), bool))
    x = (ups[bi] - lo) / (hi - lo); x[~fovs[bi]] = 0; del ups
    nets, info = S.load_nets(cks)
    c = S.infer(nets, x, 1, blend=0); c[~fovs[bi]] = 0; show("ensemble cut", stats(c))
    b = S.infer(nets, x, 1, blend=16); b[~fovs[bi]] = 0; show("ensemble blend16", stats(b))
    d = np.abs(b - c)[fovs[bi]]; print("blend vs cut: mean |d|", float(d.mean()), "p99", float(np.percentile(d, 99)), "max", float(d.max()))
    th = S.otsu256(S.gblur(c, 2.0)[fovs[bi]][::3]); th2 = S.otsu256(S.gblur(b, 2.0)[fovs[bi]][::3])
    sc = S.gblur(c, 2.0) > th; sb = S.gblur(b, 2.0) > th2
    print("otsu cut/blend", th, th2, "porosity cut/blend", float(1 - sc[fovs[bi]].mean()), float(1 - sb[fovs[bi]].mean()), "seg agree", float((sc == sb)[fovs[bi]].mean()))

if __name__ == "__main__" and sys.argv[1] == "seam2":
    main2()

def plane_steps(v, ax):
    a = np.moveaxis(v, ax, 0); d = []
    for i in range(a.shape[0] - 1):
        p, q = a[i], a[i + 1]; m = (p != 0) & (q != 0)
        d.append(float(np.abs(q[m] - p[m]).mean()) if m.sum() > 1000 else np.nan)
    return np.array(d)

def main3():
    """seam3 PACKDIR BLOCK SHIFT CKPT...: hard-cut ensemble on x and on x[SHIFT:,SHIFT:,SHIFT:] (grid moved by SHIFT);
    excess step at grid-A boundary planes and grid-B boundary planes in both outputs, on the common region."""
    pd_, bi, sh, cks = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    P = json.load(open(f"{pd_}/pack.json")); f = float(P["meta"]["voxel_um"]) / S.HR_VOX
    ups, fovs = [], []
    for i in range(len(P["blocks"])):
        raw = tifffile.imread(f"{pd_}/b{i}_lr.tif").astype(np.float32)
        ups.append(S.upsample(raw, f)); fovs.append(S.upsample((raw > 0).astype(np.float32), f, "nearest") > 0.5)
    lo, hi = S.norm_pts(np.concatenate([u[m] for u, m in zip(ups, fovs)]), np.ones(sum(int(m.sum()) for m in fovs), bool))
    x = (ups[bi] - lo) / (hi - lo); fv = fovs[bi]; x[~fv] = 0; del ups
    nets, info = S.load_nets(cks)
    A = S.infer(nets, x, 1, blend=0); A[~fv] = 0
    B = S.infer(nets, np.ascontiguousarray(x[sh:, sh:, sh:]), 1, blend=0); B[~fv[sh:, sh:, sh:]] = 0
    A = A[sh:, sh:, sh:]                                    # common region, coords of B
    for ax in range(3):
        n = x.shape[ax]
        ga = {s - sh for s in S.starts(n, S.TILE)[0] if s - sh > 0}           # grid A boundaries, B coords
        gb = {s for s in S.starts(n - sh, S.TILE)[0] if s > 0}                # grid B boundaries
        for name, v in (("A", A), ("B", B)):
            d = plane_steps(v, ax); ok = ~np.isnan(d); idx = np.arange(len(d)) + 1
            ia = np.isin(idx, list(ga)) & ok; ib = np.isin(idx, list(gb)) & ok; ot = ok & ~np.isin(idx, list(ga | gb))
            print(f"ax{ax} output {name}: step at gridA planes {d[ia].mean():.4f} (ratio {d[ia].mean()/d[ot].mean():.3f}), "
                  f"at gridB planes {d[ib].mean():.4f} (ratio {d[ib].mean()/d[ot].mean():.3f}), other {d[ot].mean():.4f}", flush=True)
        print(f"ax{ax} per-plane |A-B| mean at gridA planes vs other: "
              f"{np.mean([np.abs(np.moveaxis(A,ax,0)[i]-np.moveaxis(B,ax,0)[i]).mean() for i in sorted(ga) if i < A.shape[ax]]):.4f} vs "
              f"{np.abs(A-B).mean():.4f}", flush=True)

if __name__ == "__main__" and sys.argv[1] == "seam3":
    main3()
