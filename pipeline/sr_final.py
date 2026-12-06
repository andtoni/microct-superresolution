#!/usr/bin/env python3
"""sr_final.py (2026-11-07) -- FINAL P2 SR (mean ensemble of final_s0/s1/s2 it18000) for packed analysis ROIs, on RunPod.

Derived from desktop work/sr_v3_prod/code/sr_v3_prod.py (validated pipeline); every numeric step is the same:
trilinear upsample of the LR block to the 0.981128 um grid (crops) or the aligned_v3c LR (pairs, already on the HR
grid and normalised), two-point class-median normalisation per group (crops), out-of-FOV = 0, tiles 96 + 24 halo
(reflect pad at the volume edge), bf16 autocast, Gaussian sigma 2 (train_sr_v3.blur3) + Otsu-256 pooled per
group/pair + clean-up v3.  Only changes: (1) several --ckpt, outputs averaged voxel-wise in float32 per tile before
segmentation; (2) tiles batched on the GPU (same tiles, same cores); (3) inputs come from a pack dir made on the
desktop (pack.json + per-block LR files) instead of the full crop volumes; outputs go to --out.

Pack dir:
  crops: pack.json {kind:"crops", group, meta, blocks, legacy_masks:[{path,shape}|null], desktop_out}
         b<i>_lr.tif (LR block, original dtype), b<i>_mask.tif (LR crop-envelope block)
  pairs: pack.json {kind:"pairs", pair, val_z0, rois:[pairs_hr roi.json], desktop_out}; LR read from
         --pairs-root/<pair>/{lr,overlap_mask}.tif (aligned_v3c copy on the volume, sha-checked)
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
import numpy as np, tifffile, torch, torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

HR_VOX = 0.981128
PAIR_VX = 0.9696
VMIN_UM3, PAD_MIN_VOX = 1000.0, 10000
TILE, HALO = 96, 24


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_nets(paths):
    from sr_model import SR3DNet
    nets, info = [], []
    for p in paths:
        net = SR3DNet(64, 4, 4)
        s = torch.load(p, map_location="cpu", weights_only=False)
        net.load_state_dict(s["model"], strict=True)
        nets.append(net.eval().cuda()); info.append(dict(path=p, sha256=sha(p), it=int(s.get("it", -1))))
        log("loaded", p, "it", info[-1]["it"], "sha", info[-1]["sha256"][:12])
    return nets, info


def starts(n, t):
    t = min(t, n)
    return list(range(0, n - t, t)) + [n - t], t


BLEND = 16                                     # tiles blended linearly over core +- BLEND (2*BLEND overlap); 0 = hard cut


def ramp(n, z, t, b):
    """1-D weights for the tile with core [z, z+t) over volume coords [z-b, z+t+b) clipped to [0, n)."""
    c = np.arange(max(0, z - b), min(n, z + t + b)) + 0.5
    lo = np.ones_like(c) if z == 0 else np.clip((c - (z - b)) / (2 * b), 0, 1)
    hi = np.ones_like(c) if z + t >= n else np.clip(((z + t + b) - c) / (2 * b), 0, 1)
    return (lo * hi).astype(np.float32), max(0, z - b)


@torch.no_grad()
def infer(nets, x, batch, tile=TILE, halo=HALO, blend=None):
    blend = BLEND if blend is None else blend
    if blend > 0:
        return infer_blend(nets, x, tile, halo, blend)
    return infer_cut(nets, x, batch, tile, halo)


@torch.no_grad()
def infer_blend(nets, x, tile, halo, b):
    """As infer_cut (same tiles, same inputs), but each tile contributes core +- b of its output with linear ramps,
    normalised by the summed weights -> no step at tile boundaries (RCAN channel attention pools per tile)."""
    assert b <= halo
    x = np.ascontiguousarray(x, np.float32)
    xp = np.pad(x, halo, mode="reflect")
    acc = np.zeros_like(x); wsum = np.zeros_like(x)
    (zs, tz), (ys, ty), (xs, tx) = starts(x.shape[0], tile), starts(x.shape[1], tile), starts(x.shape[2], tile)
    for z in zs:
        wz, z0 = ramp(x.shape[0], z, tz, b)
        for y in ys:
            wy, y0 = ramp(x.shape[1], y, ty, b)
            for xx in xs:
                wx, x0 = ramp(x.shape[2], xx, tx, b)
                inp = torch.from_numpy(np.ascontiguousarray(
                    xp[z:z + tz + 2 * halo, y:y + ty + 2 * halo, xx:xx + tx + 2 * halo]))[None, None].cuda()
                o = None
                for net in nets:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        r = net(inp).float()
                    o = r if o is None else o + r
                o = (o / len(nets))[0, 0]
                oz, oy, ox = z0 - (z - halo), y0 - (y - halo), x0 - (xx - halo)
                o = o[oz:oz + len(wz), oy:oy + len(wy), ox:ox + len(wx)].cpu().numpy()
                w = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
                sl = np.s_[z0:z0 + len(wz), y0:y0 + len(wy), x0:x0 + len(wx)]
                acc[sl] += o * w; wsum[sl] += w
    return acc / wsum


@torch.no_grad()
def infer_cut(nets, x, batch, tile=TILE, halo=HALO):
    """x: float32 [D,H,W] normalised on the HR grid -> mean over nets of the model output (float32), same grid."""
    x = np.ascontiguousarray(x, np.float32)
    xp = np.pad(x, halo, mode="reflect")
    out = np.empty_like(x)
    (zs, tz), (ys, ty), (xs, tx) = starts(x.shape[0], tile), starts(x.shape[1], tile), starts(x.shape[2], tile)
    co = [(z, y, xx) for z in zs for y in ys for xx in xs]
    for k in range(0, len(co), batch):
        ch = co[k:k + batch]
        inp = torch.from_numpy(np.stack([xp[z:z + tz + 2 * halo, y:y + ty + 2 * halo, xx:xx + tx + 2 * halo]
                                         for z, y, xx in ch]))[:, None].cuda()
        acc = None
        for net in nets:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(inp).float()
            acc = o if acc is None else acc + o
        acc = (acc / len(nets))[:, 0, halo:halo + tz, halo:halo + ty, halo:halo + tx].cpu().numpy()
        for j, (z, y, xx) in enumerate(ch):
            out[z:z + tz, y:y + ty, xx:xx + tx] = acc[j]
    return out


def gblur(x, sig=2.0):
    import train_sr_v3 as T
    x = np.ascontiguousarray(x, np.float32)
    if x.size <= 300 ** 3:
        t = torch.from_numpy(x)[None, None].cuda()
        r = T.blur3(t, sig)[0, 0].cpu().numpy(); del t; torch.cuda.empty_cache(); return r
    m = int(np.ceil(4 * sig)) + 2; out = np.empty_like(x); step = 128
    for z in range(0, x.shape[0], step):
        a, b = max(0, z - m), min(x.shape[0], z + step + m)
        t = torch.from_numpy(np.ascontiguousarray(x[a:b]))[None, None].cuda()
        r = T.blur3(t, sig)[0, 0].cpu().numpy(); del t
        out[z:min(x.shape[0], z + step)] = r[z - a:z - a + min(step, x.shape[0] - z)]
    torch.cuda.empty_cache(); return out


def otsu256(v):
    h, e = np.histogram(v, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c)
    mt = m[-1]; wb, wf = w, w[-1] - w; ok = (wb > 0) & (wf > 0)
    s = np.zeros_like(c); s[ok] = (mt * wb[ok] / w[-1] - m[ok]) ** 2 / (wb[ok] * wf[ok])
    return float(c[int(np.argmax(s))])


def norm_pts(a, fov):
    v = a[fov][::7]; th = threshold_otsu(v); return float(np.median(v[v < th])), float(np.median(v[v >= th]))


def cleanup(solid, fov, vx):
    il, _ = ndi.label(~fov, structure=np.ones((3, 3, 3))); isz = np.bincount(il.ravel()); isz[0] = 0
    pad = (isz >= PAD_MIN_VOX)[il]; del il
    bz = ndi.binary_dilation(pad, structure=np.ones((3, 3, 3))) if pad.any() else pad
    lab, n = ndi.label(solid, structure=np.ones((3, 3, 3)))
    sz = np.bincount(lab.ravel()); touch = np.zeros(n + 1, bool); touch[np.unique(lab[bz & solid])] = True
    rm = (~touch) & (sz < VMIN_UM3 / vx ** 3); rm[0] = False
    out = solid & ~rm[lab]
    return out, dict(n_components=int(n), n_removed=int(rm.sum()), vox_removed=int(sz[rm].sum()))


def upsample(x, f, mode="trilinear"):
    size = tuple(int(round(s * f)) for s in x.shape)
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None].cuda()
    kw = dict(align_corners=False) if mode == "trilinear" else {}
    y = F.interpolate(t, size=size, mode=mode, **kw)[0, 0].cpu().numpy()
    del t; torch.cuda.empty_cache(); return y


def wtif(p, a):
    tifffile.imwrite(p, a, compression="zlib", bigtiff=a.nbytes > 3e9)


def ckmeta(info, a):
    return dict(checkpoints=info, ensemble="mean" if len(info) > 1 else "single", tile=TILE, halo=HALO, blend=BLEND,
                batch=a.batch, code="sr_final.py", date=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def run_crops(P, a, nets, info):
    g = P["group"]; meta = P["meta"]; blocks = P["blocks"]
    if a.only_blocks is not None:
        blocks = [blocks[i] for i in a.only_blocks]
    vox = float(meta["voxel_um"]); f = vox / HR_VOX
    od = a.out; os.makedirs(od, exist_ok=True)
    ups, fovs = [], []
    for i, b in enumerate(blocks):
        raw = tifffile.imread(f"{a.inp}/b{b['_i']}_lr.tif").astype(np.float32)
        ups.append(upsample(raw, f)); fovs.append(upsample((raw > 0).astype(np.float32), f, "nearest") > 0.5)
    lo, hi = norm_pts(np.concatenate([u[m] for u, m in zip(ups, fovs)]), np.ones(sum(int(m.sum()) for m in fovs), bool))
    log(g, "norm points", lo, hi, "factor", f)
    if a.qual_blocks is not None:              # qualitative: SR of chosen blocks only, no segmentation
        for qi in a.qual_blocks:
            u, fv = ups[qi], fovs[qi]; bi = blocks[qi]["_i"]
            x = (u - lo) / (hi - lo); x[~fv] = 0
            t = time.time(); s = infer(nets, x, a.batch); s[~fv] = 0
            log(g, bi, s.shape, f"SR {time.time() - t:.0f} s")
            raw = tifffile.imread(f"{a.inp}/b{bi}_lr.tif").astype(np.float32)
            nn = (upsample(raw, f, "nearest") - lo) / (hi - lo); nn[~fv] = 0
            bd = f"{od}/{bi}"; os.makedirs(bd, exist_ok=True)
            wtif(f"{bd}/sr.tif", s.astype(np.float16))
            zc, yc, xc = (n // 2 for n in s.shape)       # axis 0 transmural, 1 z (tube axis), 2 arc
            np.savez_compressed(f"{bd}/slices.npz", **{f"{k}_axial": v[:, yc, :] for k, v in
                                (("lr_nn", nn), ("interp", x), ("sr", s), ("fov", fv.astype(np.float32)))},
                                **{f"{k}_long": v[:, :, xc] for k, v in
                                   (("lr_nn", nn), ("interp", x), ("sr", s), ("fov", fv.astype(np.float32)))},
                                norm=np.array([lo, hi]), factor=np.array(f), idx=np.array([yc, xc]))
            json.dump(dict(group=g, block=bi, lr_box={k: v for k, v in blocks[qi].items() if k != "_i"}, factor=f,
                           hr_voxel_um=HR_VOX, lr_voxel_um=vox, norm_points=[lo, hi], qualitative=True,
                           segmentation=None, slices=dict(axial_z_index=yc, long_arc_index=xc), **ckmeta(info, a)),
                      open(f"{bd}/block.json", "w"), indent=1)
        return
    srs = []
    for i, (u, fv) in enumerate(zip(ups, fovs)):
        x = (u - lo) / (hi - lo); x[~fv] = 0
        t = time.time(); s = infer(nets, x, a.batch); s[~fv] = 0
        log(g, i, s.shape, f"SR {time.time() - t:.0f} s ({s.size / (time.time() - t) / 1e6:.2f} Mvox/s), "
                         f"gpu max {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
        srs.append(s)
    del ups
    bl = [gblur(s, 2.0) for s in srs]
    th = otsu256(np.concatenate([b_[m][::3] for b_, m in zip(bl, fovs)]))
    for i, (s, b_, fv, b) in enumerate(zip(srs, bl, fovs, blocks)):
        seg, cs = cleanup(b_ > th, fv, HR_VOX)
        bi = b["_i"]; bd = f"{od}/{bi}"; os.makedirs(bd, exist_ok=True)
        wtif(f"{bd}/sr.tif", s.astype(np.float16)); wtif(f"{bd}/sr_seg.tif", seg.astype(np.uint8))
        lm = P["legacy_masks"][bi]
        if lm is not None and tuple(lm["shape"]) == s.shape:
            mask_src = lm["path"]
        else:
            mk = tifffile.imread(f"{a.inp}/b{bi}_mask.tif").astype(np.float32)
            env = (upsample(mk, f, "nearest") > 0.5) & fv
            wtif(f"{bd}/mask.tif", env.astype(np.uint8)); mask_src = f"{P['desktop_out']}/{bi}/mask.tif"
        bb = {k: v for k, v in b.items() if k != "_i"}
        json.dump(dict(group=g, block=bi, lr_box=bb, factor=f, hr_voxel_um=HR_VOX, lr_voxel_um=vox,
                       thin_axis=(meta.get("thin_axis") or "").strip() or None, geometry=meta.get("geometry"),
                       norm_points=[lo, hi], otsu_sigma2=th, cleanup=cs, mask=mask_src,
                       porosity_fov=float(1 - seg[fv].mean()), sr_tif=f"{a.vol_out}/{bi}/sr.tif (float16, RunPod volume)",
                       **ckmeta(info, a)), open(f"{bd}/block.json", "w"), indent=1)
        log(g, bi, "otsu", round(th, 4), "cleanup", cs, "porosity(fov)", round(float(1 - seg[fv].mean()), 4))


def run_pairs(P, a, nets, info):
    pair = P["pair"]; m = HALO; pd_ = f"{a.pairs_root}/{pair}"
    lr = tifffile.memmap(f"{pd_}/lr.tif", mode="r"); ov = tifffile.memmap(f"{pd_}/overlap_mask.tif", mode="r")
    vs, fovs, rois = [], [], P["rois"]
    for k, r in enumerate(rois):
        z0, y0, x0 = r["core_zyx"]; edge = r["edge"]
        sl = np.s_[z0 - m:z0 + edge + m, y0 - m:y0 + edge + m, x0 - m:x0 + edge + m]
        if os.path.exists(f"{a.inp}/r{k}_lr.tif"):      # float32 crops of desktop aligned_v3c (the validated input)
            fovs.append(tifffile.imread(f"{a.inp}/r{k}_ov.tif") > 0); l = tifffile.imread(f"{a.inp}/r{k}_lr.tif").astype(np.float32)
            log(pair, k, "input: packed float32 aligned_v3c crop")
        else:
            fovs.append(np.asarray(ov[sl]) > 0); l = np.asarray(lr[sl], np.float32)
        t = time.time(); vs.append(infer(nets, l, a.batch)); log(pair, z0, y0, x0, f"SR {time.time() - t:.0f} s")
    edge = rois[0]["edge"]; core = np.s_[m:m + edge, m:m + edge, m:m + edge]
    bl = [gblur(v, 2.0) for v in vs]
    th = otsu256(np.concatenate([b_[core][f_[core]] for b_, f_ in zip(bl, fovs)]))
    for i, (b_, fv, v, r) in enumerate(zip(bl, fovs, vs, rois)):
        seg, cs = cleanup(b_ > th, fv, PAIR_VX)
        bd = f"{a.out}/{i}"; os.makedirs(bd, exist_ok=True)
        wtif(f"{bd}/sr_seg.tif", seg[core].astype(np.uint8)); wtif(f"{bd}/sr.tif", v[core].astype(np.float16))
        wtif(f"{bd}/mask.tif", fv[core].astype(np.uint8))
        por = float(1 - seg[core][fv[core]].mean())
        json.dump(dict(pair=pair, roi=i, core_zyx=r["core_zyx"], edge=edge, context=m, val_z0=r.get("val_z0"),
                       in_holdout=r.get("in_holdout"), scaffold_frac=r.get("scaffold_frac"), voxel_um=PAIR_VX,
                       sr=dict(otsu_sigma2=th, cleanup=cs, porosity=por), hr_interp_from=r.get("_src"),
                       mask=f"{P['desktop_out']}/{i}/mask.tif", **ckmeta(info, a)),
                  open(f"{bd}/roi.json", "w"), indent=1)
        log(pair, i, "otsu", round(th, 6), "porosity", round(por, 6), "cleanup", cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--vol-out", default=None, help="where sr.tif stays (recorded in block.json)")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--pairs-root", default="/workspace/p2v3/pairs")
    ap.add_argument("--only-blocks", type=int, nargs="*", default=None)
    ap.add_argument("--mem-gb", type=float, default=0)
    ap.add_argument("--blend", type=int, default=16, help="tile blend half-width (0 = hard cut, the sr_v3_prod behaviour)")
    ap.add_argument("--qual-blocks", type=int, nargs="*", default=None, help="qualitative SR only for these blocks")
    a = ap.parse_args(); a.vol_out = a.vol_out or a.out
    global BLEND
    BLEND = a.blend
    torch.set_num_threads(8)
    if a.mem_gb:
        torch.cuda.set_per_process_memory_fraction(a.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    P = json.load(open(f"{a.inp}/pack.json"))
    if P["kind"] == "crops":
        for i, b in enumerate(P["blocks"]):
            b["_i"] = i
    nets, info = load_nets(a.ckpt)
    t = time.time()
    (run_crops if P["kind"] == "crops" else run_pairs)(P, a, nets, info)
    log("done", P.get("group") or P.get("pair"), f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
