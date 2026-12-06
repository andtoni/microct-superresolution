#!/usr/bin/env python3
"""
p2/blind.py -- blinded evaluation on the locked test set (endpoints §11.3).

  pack    --inputs METHOD=path.tif ... --roi NAME --hr hr.tif --mask mask.tif --dir blind/
          copies each method output to blind/coded/<id>.tif (random 8-hex IDs, shuffled order),
          appends METHOD/ROI/ID to blind/key.sealed.json (mode 0400 after writing) and prints its
          SHA-256 for RUNS.jsonl. HR and mask go to blind/ref/<ROI>/.
  score   --dir blind/ --seg-model <seg>  scores every coded volume vs its ROI's HR (PSNR, SSIM,
          Dice of identical ML segmentation, porosity) -> blind/scores.csv + scores.sha256.
          The scorer never reads the key.
  unblind --dir blind/  refuses unless scores.sha256 matches scores.csv; joins the key ->
          blind/scores_unblinded.csv.
"""
from __future__ import annotations
import argparse, hashlib, json, os, secrets, shutil, stat, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()


def pack(a):
    import tifffile
    os.makedirs(os.path.join(a.dir, "coded"), exist_ok=True)
    ref = os.path.join(a.dir, "ref", a.roi); os.makedirs(ref, exist_ok=True)
    shutil.copy(a.hr, os.path.join(ref, "hr.tif"))
    if a.mask:
        shutil.copy(a.mask, os.path.join(ref, "mask.tif"))
    kp = os.path.join(a.dir, "key.sealed.json")
    key = json.load(open(kp)) if os.path.exists(kp) else []
    if os.path.exists(kp):
        os.chmod(kp, stat.S_IRUSR | stat.S_IWUSR)
    items = [x.split("=", 1) for x in a.inputs]
    order = list(range(len(items))); secrets.SystemRandom().shuffle(order)
    for i in order:
        m, p = items[i]
        cid = secrets.token_hex(4)
        tifffile.imwrite(os.path.join(a.dir, "coded", f"{cid}.tif"), tifffile.imread(p).astype(np.float32))
        json.dump(dict(roi=a.roi), open(os.path.join(a.dir, "coded", f"{cid}.json"), "w"))
        key.append(dict(id=cid, method=m, roi=a.roi, source=os.path.abspath(p)))
    json.dump(key, open(kp, "w"), indent=1)
    os.chmod(kp, stat.S_IRUSR)
    print(f"key sha256 {sha(kp)}")


def score(a):
    import glob, tifffile, pandas as pd, torch
    from skimage.metrics import structural_similarity as ssim
    import segment as sg
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "coded", "*.tif"))):
        cid = os.path.basename(f)[:-4]; roi = json.load(open(f[:-4] + ".json"))["roi"]
        hr = tifffile.imread(os.path.join(a.dir, "ref", roi, "hr.tif")).astype(np.float32)
        x = np.clip(tifffile.imread(f).astype(np.float32), 0, 1)
        mse = float(np.mean((x - hr) ** 2)); ps = 10 * np.log10(1 / max(mse, 1e-12))
        sh, _ = sg.segment_ml(hr, a.seg_model); sx, _ = sg.segment_ml(x, a.seg_model)
        dice = float(2 * (sh & sx).sum() / max(sh.sum() + sx.sum(), 1))
        rows.append(dict(id=cid, roi=roi, psnr=ps, ssim=float(ssim(hr, x, data_range=1.0)), dice=dice,
                         porosity=float(1 - sx.mean()), porosity_hr=float(1 - sh.mean())))
        torch.cuda.empty_cache()
    p = os.path.join(a.dir, "scores.csv"); pd.DataFrame(rows).to_csv(p, index=False)
    open(p + ".sha256", "w").write(sha(p) + "\n"); print(f"scores frozen sha256 {sha(p)}")


def unblind(a):
    import pandas as pd
    p = os.path.join(a.dir, "scores.csv")
    if open(p + ".sha256").read().strip() != sha(p):
        sys.exit("scores.csv changed after freezing: refusing to unblind")
    key = pd.DataFrame(json.load(open(os.path.join(a.dir, "key.sealed.json"))))
    pd.read_csv(p).merge(key, on=["id", "roi"]).to_csv(os.path.join(a.dir, "scores_unblinded.csv"), index=False)
    print("unblinded ->", os.path.join(a.dir, "scores_unblinded.csv"))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("--inputs", nargs="+", required=True); p.add_argument("--roi", required=True)
    p.add_argument("--hr", required=True); p.add_argument("--mask"); p.add_argument("--dir", required=True)
    s = sp.add_parser("score"); s.add_argument("--dir", required=True); s.add_argument("--seg-model", required=True)
    u = sp.add_parser("unblind"); u.add_argument("--dir", required=True)
    a = ap.parse_args()
    dict(pack=pack, score=score, unblind=unblind)[a.cmd](a)


if __name__ == "__main__":
    main()
