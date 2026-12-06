#!/usr/bin/env python3
"""train_sr_v3.py (2026-11-07) -- one factor-agnostic 3D SR model (or a direct LR->mask U-Net).

Data: v3 pairs (hr.tif, lr.tif = LR resampled once onto the HR grid, scaffold_mask.tif),
listed in an arm config. Each pair has a factor (2.5 / 4.9 / 7.3), an optional list of
sampling boxes (z0,z1,y0,y1,x0,x1) and the pre-registered spatial z-holdout (val_frac).

Stage A: synthetic pairs made on the GPU from the HR of every training pair:
  HR -> Gaussian PSF (measured sigma per factor) -> area-downsample by the factor ->
  + Gaussian noise (measured sigma) -> trilinear back onto the HR grid.
Stage B: real pairs, with `synth_frac` of every batch still synthetic.
Loss: Charbonnier; on real samples the minimum over integer target shifts within
+-shift_r voxels (per sample), to absorb residual misalignment.
Validation: fixed scaffold-centred patches from the z-holdout: PSNR vs Gaussian-denoised HR
and Dice of (Gaussian s2 + per-pair Otsu) solid vs HR solid, for the model and for its input
(the trilinear baseline). Selection on mean Dice gain.
"""
from __future__ import annotations
import argparse, json, math, os, time
import numpy as np, tifffile, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sr_model import SR3DNet, charbonnier


# ---------------------------------------------------------------- data
class Pair:
    def __init__(self, e, val_frac, patch, need_lr=True):
        self.name, self.arch, self.factor = e["name"], e["arch"], float(e["factor"])
        d = e["dir"]
        # memory-mapped (uncompressed float16 / uint8 tifs on local disk): page cache shared by all ranks
        self.hr = tifffile.memmap(os.path.join(d, "hr.tif"), mode="r")
        self.lr = tifffile.memmap(os.path.join(d, "lr.tif"), mode="r") if need_lr else None
        self.scaf = tifffile.memmap(os.path.join(d, "scaffold_mask.tif"), mode="r")
        D = self.hr.shape[0]
        nv = min(D // 2, max(patch, int(round(D * val_frac))))
        self.val_z, self.train_z = (D - nv, D), (0, max(patch, D - nv - patch))
        self.boxes = e.get("boxes") or [[0, D, 0, self.hr.shape[1], 0, self.hr.shape[2]]]


def _clip_box(b, zr, p, shape):
    z0, z1 = max(b[0], zr[0]), min(b[1], zr[1])
    if z1 - z0 < p or b[3] - b[2] < p or b[5] - b[4] < p:
        return None
    return [z0, z1, b[2], min(b[3], shape[1]), b[4], min(b[5], shape[2])]


class PatchDS(Dataset):
    """Random scaffold-biased patches; mode 'real' returns (lr, hr), mode 'hr' returns a
    larger HR patch (patch + 2*margin) for on-GPU synthesis."""
    def __init__(self, pairs, patch, n, mode, region="train", struct_prob=0.8, min_frac=0.1,
                 margin=0, seed=0, factors=None):
        self.pairs, self.p, self.n, self.mode, self.region = pairs, patch, n, mode, region
        self.factors = factors   # synthetic only: draw each sample's factor from this list instead of the source pair's factor
        self.sp, self.mf, self.m, self.seed = struct_prob, min_frac, margin, seed
        self.rng = np.random.default_rng(seed)
        self.allowed = []
        for pr in pairs:
            zr = pr.train_z if region == "train" else pr.val_z
            bx = [c for c in (_clip_box(b, zr, patch + 2 * margin, pr.hr.shape) for b in pr.boxes) if c]
            self.allowed.append(bx)
        self.idx = [i for i, b in enumerate(self.allowed) if b]
        assert self.idx, "no pair has a usable box in this region"

    def __len__(self):
        return self.n

    def start(self, k):
        pr, bx = self.pairs[k], self.allowed[k]
        q = self.p + 2 * self.m
        want = self.rng.random() < self.sp
        best = None
        for _ in range(30 if want else 1):
            b = bx[int(self.rng.integers(len(bx)))]
            z = int(self.rng.integers(b[0], b[1] - q + 1)); y = int(self.rng.integers(b[2], b[3] - q + 1))
            x = int(self.rng.integers(b[4], b[5] - q + 1))
            if not want:
                return z, y, x
            f = pr.scaf[z:z + q, y:y + q, x:x + q].mean()
            if f >= self.mf:
                return z, y, x
            if best is None or f > best[0]:
                best = (f, (z, y, x))
        return best[1]

    def __getitem__(self, i):
        k = self.idx[int(self.rng.integers(len(self.idx)))]
        pr = self.pairs[k]; z, y, x = self.start(k); q = self.p + 2 * self.m
        sl = np.s_[z:z + q, y:y + q, x:x + q]
        hr = pr.hr[sl].astype(np.float32)
        lr = pr.lr[sl].astype(np.float32) if self.mode == "real" else None
        for ax in range(3):                      # flips on all axes, 90-deg rotations about z only
            if self.rng.random() < 0.5:
                hr = np.flip(hr, ax); lr = None if lr is None else np.flip(lr, ax)
        k90 = int(self.rng.integers(4))
        hr = np.rot90(hr, k90, (1, 2)); lr = None if lr is None else np.rot90(lr, k90, (1, 2))
        out = [torch.from_numpy(np.ascontiguousarray(hr)[None])]
        if lr is not None:
            out.insert(0, torch.from_numpy(np.ascontiguousarray(lr)[None]))
        f = float(self.factors[int(self.rng.integers(len(self.factors)))]) if (self.factors and self.mode == "hr") else pr.factor
        return tuple(out) + (torch.tensor(f),)


def wif(w):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng([info.dataset.seed, w, int(time.time() * 1e3) % 2**31])


def loader(ds, batch, workers):
    return DataLoader(ds, batch_size=batch, num_workers=workers, worker_init_fn=wif,
                      pin_memory=True, persistent_workers=workers > 0, prefetch_factor=4 if workers else None)


# ---------------------------------------------------------------- synthesis on GPU
def gauss1d(sig, dev):
    r = max(1, int(math.ceil(3 * sig))); t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sig) ** 2); return k / k.sum()


def blur3(x, sig):
    if sig <= 0:
        return x
    k = gauss1d(sig, x.device); r = (len(k) - 1) // 2
    for ax in range(3):
        shp = [1, 1, 1, 1, 1]; shp[2 + ax] = len(k)
        pad = [0] * 6; pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shp))
    return x


def synthesize(hr_big, factors, deg, margin, patch):
    """hr_big [B,1,q,q,q] -> (lr on HR grid, hr target) cropped to patch."""
    lrs = []
    for b in range(hr_big.shape[0]):
        f = float(factors[b]); d = deg[f"{f:.1f}"]
        pp = d.get("per_pair") or [d]                      # one measured scan's degradation, jittered +-15 %
        q0 = pp[int(np.random.randint(len(pp)))]; j = lambda v: float(v) * float(np.random.uniform(0.85, 1.15))
        sig, nsig = j(q0["psf_sigma_hr_vox"]), j(q0["noise_sigma"])
        gain, off = j(q0.get("gain", 1.0)), float(q0.get("offset", 0.0)) + float(np.random.uniform(-0.1, 0.1))
        x = blur3(hr_big[b:b + 1], sig)
        q = x.shape[-1]; m = max(4, int(round(q / f)))
        x = F.interpolate(x, size=(m, m, m), mode="area")
        x = x + torch.randn_like(x) * nsig
        x = F.interpolate(x, size=(q, q, q), mode="trilinear", align_corners=False)
        lrs.append(gain * x + off)                          # real-LR intensity scale (measured per scan)
    lr = torch.cat(lrs); s = np.s_[:, :, margin:margin + patch, margin:margin + patch, margin:margin + patch]
    return lr[s].contiguous(), hr_big[s].contiguous()


# ---------------------------------------------------------------- losses
def shift_min_charb(pred, hr, r):
    if r == 0:
        return charbonnier(pred, hr)
    c = slice(r, -r); P = pred[:, :, c, c, c]; best = None
    for dz in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                T = hr[:, :, r + dz:hr.shape[2] - r + dz, r + dy:hr.shape[3] - r + dy, r + dx:hr.shape[4] - r + dx]
                l = torch.sqrt((P - T) ** 2 + 1e-6).mean(dim=(1, 2, 3, 4))
                best = l if best is None else torch.minimum(best, l)
    return best.mean()


def dice_bce(logit, y):
    p = torch.sigmoid(logit); inter = (p * y).sum((2, 3, 4)); den = p.sum((2, 3, 4)) + y.sum((2, 3, 4))
    return F.binary_cross_entropy_with_logits(logit, y) + (1 - (2 * inter + 1) / (den + 1)).mean()


# ---------------------------------------------------------------- baselines (pre-registered, endpoints sec. 7)
class SRCNN3D(nn.Module):
    """Dong et al. 2014 (9-5-5, 64/32 ch) in 3D, residual over the interpolated input."""
    def __init__(self):
        super().__init__()
        self.b = nn.Sequential(nn.Conv3d(1, 64, 9, padding=4), nn.ReLU(True), nn.Conv3d(64, 32, 5, padding=2), nn.ReLU(True),
                               nn.Conv3d(32, 1, 5, padding=2))

    def forward(self, x):
        return x + self.b(x)


class EDSR3D(nn.Module):
    """Lim et al. 2017 (16 residual blocks, 64 ch, no BN, residual scaling 0.1) in 3D, pre-upsampled input."""
    def __init__(self, c=64, n=16):
        super().__init__()
        self.head = nn.Conv3d(1, c, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv3d(c, c, 3, padding=1), nn.ReLU(True), nn.Conv3d(c, c, 3, padding=1)) for _ in range(n)])
        self.body = nn.Conv3d(c, c, 3, padding=1); self.tail = nn.Conv3d(c, 1, 3, padding=1)

    def forward(self, x):
        f = self.head(x); h = f
        for b in self.blocks:
            h = h + 0.1 * b(h)
        return x + self.tail(self.body(h) + f)


# ---------------------------------------------------------------- U-Net (direct LR -> mask arm)
class UNet3D(nn.Module):
    def __init__(self, c=24):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o), nn.LeakyReLU(0.1, True),
                                 nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o), nn.LeakyReLU(0.1, True))
        self.e1, self.e2, self.e3 = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose3d(4 * c, 2 * c, 2, 2), blk(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose3d(2 * c, c, 2, 2), blk(2 * c, c)
        self.out = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(F.max_pool3d(a, 2)); c = self.e3(F.max_pool3d(b, 2))
        b = self.d2(torch.cat([self.u2(c), b], 1)); a = self.d1(torch.cat([self.u1(b), a], 1))
        return self.out(a)


# ---------------------------------------------------------------- validation
def otsu(v):
    h, e = np.histogram(v, 256); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); m = np.cumsum(h * c)
    mt = m[-1]; wb, wf = w, w[-1] - w; ok = (wb > 0) & (wf > 0)
    s = np.zeros_like(c); s[ok] = (mt * wb[ok] / w[-1] - m[ok]) ** 2 / (wb[ok] * wf[ok])
    return c[int(np.argmax(s))]


def gs(x, s):
    return blur3(x, s)


def make_val(pairs, patch, k, seed=123):
    out = []
    for pr in pairs:
        ds = PatchDS([pr], patch, 1, "real", "val", struct_prob=1.0, seed=seed)
        for _ in range(k):
            l, h, _ = ds[0]
            out.append((pr.name, pr.arch, pr.factor, l, h))
    return out


@torch.no_grad()
def validate(net, val, dev, kind):
    net.eval(); per = {}
    for name in sorted({v[0] for v in val}):
        items = [v for v in val if v[0] == name]
        L = torch.stack([v[3] for v in items]).to(dev); H = torch.stack([v[4] for v in items]).to(dev)
        out = []
        for i in range(0, len(L), 4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(net(L[i:i + 4]).float())
        P = torch.cat(out)
        Hs, Ls = gs(H, 2.0), gs(L, 2.0); th_h = otsu(Hs.cpu().numpy().ravel())
        yh = Hs > th_h
        def dice(a, b):
            return float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp_min(1))
        base = dice(Ls > otsu(Ls.cpu().numpy().ravel()), yh)
        if kind == "seg":
            model = dice(P > 0, yh); ps = pb = float("nan")
        else:
            Ps = gs(P, 2.0); model = dice(Ps > otsu(Ps.cpu().numpy().ravel()), yh)
            Hd = gs(H, 1.0)
            def ps_(a):
                return float(10 * torch.log10(1.0 / ((a - Hd) ** 2).mean().clamp_min(1e-12)))
            ps, pb = ps_(P), ps_(L)
        per[name] = dict(arch=items[0][1], factor=items[0][2], dice=model, dice_input=base,
                         psnr_dn=ps, psnr_dn_input=pb)
    net.train()
    gain = float(np.mean([v["dice"] - v["dice_input"] for v in per.values()]))
    return gain, per


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bench", type=int, default=0, help="time N iterations of each stage and exit")
    a = ap.parse_args()
    cfg = json.load(open(a.config)); os.makedirs(a.out, exist_ok=True)
    ws = int(os.environ.get("WORLD_SIZE", "1")); ddp = ws > 1
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        dist.init_process_group("nccl"); rank = dist.get_rank(); loc = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(loc); dev = f"cuda:{loc}"
    else:
        rank, dev = 0, "cuda"
    if os.environ.get("PAIR_ROOT"):
        for e in cfg["pairs"]:
            e["dir"] = os.path.join(os.environ["PAIR_ROOT"], e["name"])
    acc = int(os.environ.get("ACCUM", "1"))
    if acc > 1:   # gradient accumulation: batch/acc per step x acc steps = identical update to the full batch
        cfg["batch"] = max(1, cfg["batch"] // acc); cfg["accum"] = acc
    if ws > 1 and os.environ.get("BATCH_SPLIT"):   # split the global batch across GPUs: optimisation identical to 1 GPU
        cfg["batch"] = max(1, cfg["batch"] // ws); cfg["world_size"] = ws; cfg["batch_split"] = True
    elif ws > 1:   # data parallel: same samples seen as single-GPU (global batch x ws, steps / ws), lr x sqrt(ws)
        for k in ("iters_a", "iters_b"):
            cfg[k] = int(cfg.get(k, 0)) // ws
        cfg["eval_every"] = max(1, cfg.get("eval_every", 2000) // ws); cfg["warmup"] = max(1, cfg.get("warmup", 500) // ws)
        cfg["lr"] = cfg["lr"] * math.sqrt(ws); cfg["world_size"] = ws
    if rank == 0:
        json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"] + 1000 * rank)
    torch.backends.cudnn.benchmark = True
    kind = cfg.get("kind", "sr"); P, B, M = cfg["patch"], cfg["batch"], cfg.get("synth_margin", 8)
    deg = json.load(open(cfg["degradation"])) if cfg.get("iters_a", 0) or cfg.get("synth_frac", 0) else None
    pairs = [Pair(e, cfg["val_frac"], P, need_lr=e.get("real", True)) for e in cfg["pairs"]]
    real = [p for p, e in zip(pairs, cfg["pairs"]) if e.get("real", True)]
    synth_src = [p for p, e in zip(pairs, cfg["pairs"]) if e.get("synth", True)]
    n = 10 ** 7
    W = cfg.get("workers", 8)
    sd = cfg["seed"] + 1000 * rank
    dl_real = iter(loader(PatchDS(real, P, n, "real", seed=sd), B, W)) if real else None
    dl_syn = iter(loader(PatchDS(synth_src, P, n, "hr", margin=M, seed=sd + 7, factors=cfg.get("synth_factors")), B, W)) if deg else None
    val = make_val(real, P, cfg.get("val_patches", 8)) if rank == 0 else None
    arch = cfg.get("model", "rcan")
    net = (UNet3D(cfg.get("unet_c", 24)) if kind == "seg" else SRCNN3D() if arch == "srcnn" else EDSR3D() if arch == "edsr" else
           SR3DNet(cfg.get("channels", 64), cfg.get("groups", 4), cfg.get("blocks", 4))).to(dev)
    CL = not os.environ.get("NO_CHANNELS_LAST")
    if CL:
        net = net.to(memory_format=torch.channels_last_3d)
    tnet = DDP(net, device_ids=[loc]) if ddp else net
    ia, ib = cfg.get("iters_a", 0), cfg["iters_b"]; total = ia + ib
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))
    warm = cfg.get("warmup", 500)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
    ck = os.path.join(a.out, "last.pt"); it0 = 0; best = -1e9
    if cfg.get("init_from") and not os.path.exists(ck):   # fine-tune: start from another run's weights (fresh optimiser)
        net.load_state_dict(torch.load(cfg["init_from"], map_location=dev)["model"]); print(f"[init] weights <- {cfg['init_from']}", flush=True)
    if os.path.exists(ck) and not a.bench:
        s = torch.load(ck, map_location=dev); net.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); it0, best = s["it"], s["best"]; print(f"[resume] it {it0}")
    log = open(os.path.join(a.out, "log.jsonl"), "a") if rank == 0 else None
    sf, r = cfg.get("synth_frac", 0.3), cfg.get("shift_r", 1)

    def batch(stage):
        if stage == "A" or (dl_real is None) or (deg and np.random.random() < sf):
            hb, f = next(dl_syn)
            lr, hr = synthesize(hb.to(dev, non_blocking=True), f, deg, M, P); return lr, hr, False
        lr, hr, f = next(dl_real); return lr.to(dev, non_blocking=True), hr.to(dev, non_blocking=True), True

    net.train(); t0 = time.time(); seen = 0
    for it in range(it0, total):
        stage = "A" if it < ia else "B"
        opt.zero_grad(set_to_none=True)
        for _k in range(acc):
            lr, hr, is_real = batch(stage)
            if cfg.get("target_sigma", 0) > 0:
                hr = blur3(hr, cfg["target_sigma"])
            if CL:
                lr = lr.contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = tnet(lr)
            pred = pred.float()
            if kind == "seg":
                loss = dice_bce(pred, (gs(hr, 2.0) > cfg.get("seg_thresh", 0.5)).float())
            else:
                loss = shift_min_charb(pred, hr, r if is_real else 0)
            (loss / acc).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); seen += 1
        if a.bench and seen == a.bench:
            torch.cuda.synchronize(); dt = time.time() - t0
            print(json.dumps(dict(bench_iters=seen, sec=dt, it_per_s=seen / dt, stage=stage,
                                  max_mem_gb=torch.cuda.max_memory_allocated() / 1e9)), flush=True)
            if stage == "A" and ib and real:
                it0_b = ia; t0 = time.time(); seen = 0
                for _ in range(a.bench):
                    lr, hr, is_real = batch("B"); lr = lr.contiguous(memory_format=torch.channels_last_3d)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = net(lr).float()
                    loss = shift_min_charb(pred, hr, r if is_real else 0) if kind != "seg" else dice_bce(pred, (gs(hr, 2.0) > 0.5).float())
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                torch.cuda.synchronize(); dt = time.time() - t0
                print(json.dumps(dict(bench_iters=a.bench, sec=dt, it_per_s=a.bench / dt, stage="B")), flush=True)
            g, per = validate(net, val, dev, kind); print(json.dumps(dict(val_gain=g)), flush=True)
            return
        if ((it + 1) % cfg.get("eval_every", 2000) == 0 or it + 1 == total) and rank != 0:
            dist.barrier()
        elif (it + 1) % cfg.get("eval_every", 2000) == 0 or it + 1 == total:
            g, per = validate(net, val, dev, kind)
            rec = dict(it=it + 1, stage=stage, loss=float(loss), lr=sched.get_last_lr()[0], val_dice_gain=g,
                       per=per, sec=time.time() - t0)
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps({k: rec[k] for k in ("it", "stage", "loss", "val_dice_gain", "sec")}), flush=True)
            st = dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it + 1, best=max(best, g))
            torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck)
            if g > best:
                best = g; torch.save(dict(model=net.state_dict(), it=it + 1, val=per, cfg=cfg), os.path.join(a.out, "best.pt"))
            if ddp:
                dist.barrier()
        if cfg.get("stop_at") and it + 1 >= int(cfg["stop_at"]):   # identical schedule, stop early at the selected iteration
            break
    if rank == 0:
        open(os.path.join(a.out, "DONE"), "w").write(json.dumps(dict(best_val_dice_gain=best)))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
