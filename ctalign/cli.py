"""Command line: ``uv run python -m ctalign --hr HR --lr LR --name NAME --out ROOT``.

Exit status: 0 PASS or REVIEW, 2 FAIL (an ``ALIGN_FAILED`` file is also written), 3 REVIEW
with ``--strict``, 4 memory guard (``--max-mem``) tripped. So ``ctalign ... && prep_pair ...`` never prepares a failed pair.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .api import AlignConfig, align_pair


def build_parser():
    d = AlignConfig()
    ap = argparse.ArgumentParser(prog="ctalign", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hr", required=True, help="HR volume: folder of slices, .tif stack or .npy")
    ap.add_argument("--lr", required=True, help="LR volume (may hold several samples)")
    ap.add_argument("--name", default="pair", help="output subfolder under --out")
    ap.add_argument("--out", default="aligned", help="output root")
    g = ap.add_argument_group("geometry")
    g.add_argument("--hr-voxel", type=float, help="HR voxel size (um); default: from metadata")
    g.add_argument("--lr-voxel", type=float, help="LR voxel size (um); default: from metadata")
    g.add_argument("--hr-zrange", nargs=2, type=int, metavar=("Z0", "Z1"))
    g.add_argument("--lr-zrange", nargs=2, type=int, metavar=("Z0", "Z1"),
                   help="search only these LR slices (e.g. one sample of a stacked mount)")
    g.add_argument("--hr-mask", help="optional HR-grid mask tif (non-zero = usable)")
    g = ap.add_argument_group("coarse search")
    g.add_argument("--rotations", choices=["legacy", "axial", "full"], default=d.rotations)
    g.add_argument("--rot-step", type=float, default=d.rot_step)
    g.add_argument("--no-mirror", action="store_true", help="do not search mirrored poses")
    g.add_argument("--init-from", help="align_meta.json of a sibling sample on the same mount: "
                                       "reuse its rotation and search position only")
    g.add_argument("--coarse-voxels", type=int, default=d.coarse_voxels)
    g.add_argument("--feature", choices=["intensity", "gradient"], default=d.feature)
    g.add_argument("--min-overlap", type=float, default=d.min_overlap)
    g.add_argument("--no-stage-prior", action="store_true",
                   help="ignore scanner stage positions in the sidecar JSONs")
    g.add_argument("--prior-z-um", type=float, help="LR physical z (um) of the HR centre")
    g.add_argument("--prior-tol-um", type=float, default=d.prior_tol_um)
    g = ap.add_argument_group("refinement")
    g.add_argument("--metric", choices=["mi", "ncc"], default=d.metric)
    g.add_argument("--refine", choices=["rigid", "similarity", "affine"], default=d.refine)
    g.add_argument("--starts", type=int, default=d.starts)
    g.add_argument("--restarts", type=int, default=d.restarts)
    g.add_argument("--iters", type=int, default=d.iters)
    g.add_argument("--samples", type=int, default=d.samples_per_level)
    g.add_argument("--max-work-voxels", type=int, default=d.max_work_voxels)
    g.add_argument("--max-scale-dev", type=float, default=d.max_scale_dev)
    g.add_argument("--no-inverse-check", action="store_true")
    g = ap.add_argument_group("run")
    g.add_argument("--seed", type=int, default=d.seed)
    g.add_argument("--workers", type=int, default=d.workers, help="FFT threads (-1 = all)")
    g.add_argument("--reg-threads", type=int, default=d.reg_threads,
                   help="SimpleITK threads (0 = all cores)")
    g.add_argument("--outputs", choices=["full", "qc", "none"], default=d.outputs)
    g.add_argument("--max-mem", default=d.max_mem,
                   help="hard bound on anonymous RSS, e.g. 8G (0 = none); exit 4 if exceeded")
    g.add_argument("--strict", action="store_true", help="exit 3 on REVIEW")
    return ap


def config_from_args(a):
    init = None
    if a.init_from:
        p = a.init_from if a.init_from.endswith(".json") else os.path.join(a.init_from,
                                                                            "align_meta.json")
        m = json.load(open(p))
        M = m.get("hr_to_lr_affine_zyx_um")
        if M is None:
            raise SystemExit(f"{p} has no hr_to_lr_affine_zyx_um (v1 meta); use --rotations legacy")
        import numpy as np
        A = np.asarray(M)[:3, :3]
        init = (A / np.cbrt(abs(np.linalg.det(A)))).tolist()
    return AlignConfig(
        hr_voxel=a.hr_voxel, lr_voxel=a.lr_voxel,
        hr_zrange=tuple(a.hr_zrange) if a.hr_zrange else None,
        lr_zrange=tuple(a.lr_zrange) if a.lr_zrange else None, hr_mask=a.hr_mask,
        rotations=a.rotations, rot_step=a.rot_step, allow_mirror=not a.no_mirror,
        init_rotation=init, coarse_voxels=a.coarse_voxels, feature=a.feature,
        min_overlap=a.min_overlap, stage_prior=not a.no_stage_prior, prior_z_um=a.prior_z_um,
        prior_tol_um=a.prior_tol_um, metric=a.metric, refine=a.refine, starts=a.starts,
        restarts=a.restarts, iters=a.iters, samples_per_level=a.samples,
        max_work_voxels=a.max_work_voxels, max_scale_dev=a.max_scale_dev,
        inverse_check=not a.no_inverse_check, seed=a.seed, workers=a.workers,
        reg_threads=a.reg_threads, max_mem=a.max_mem,
        outputs=a.outputs)


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = config_from_args(a)
    out = os.path.join(a.out, a.name)

    def log(*x):
        print(*x, flush=True)

    from .memguard import MemoryLimitError
    try:
        res = align_pair(a.hr, a.lr, out, cfg, log=log)
    except MemoryLimitError as e:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "ALIGN_FAILED"), "w") as f:
            f.write(f"FAIL: {e}\n")
        print(f"[memguard] FAIL: {e}", flush=True)
        return 4
    if res.verdict == "FAIL":
        return 2
    if res.verdict == "REVIEW" and a.strict:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
