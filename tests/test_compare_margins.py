"""compare_modalities margins: 'log' must not clip K at 1e-12 m^2 (laser K ~1e-13), and 'rel' must test each unit
against its own reference (test/ref - 1 within +-margin), not 10 % of the pooled reference mean.
Run: .venv/bin/python tests/test_compare_margins.py"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare import compare_modalities


def _long(ref, test, metric):
    s = [f"s{i}" for i in range(len(ref))]
    return pd.DataFrame(dict(sample=s * 2, modality=["hr"] * len(ref) + ["sr"] * len(ref), metric=metric,
                             value=list(ref) + list(test)))


def test_log_mode_no_clip_below_1e12():
    ref = np.array([3e-13, 5e-13, 9e-13, 2e-12])
    test = ref * 10.0                                  # exactly +1 decade everywhere
    r = compare_modalities(_long(ref, test, "K"), ref="hr", tests=("sr",), margins={"K": (0.5, "log")}).iloc[0]
    assert abs(r.mean_diff - 1.0) < 1e-9, r.mean_diff  # clipping at 1e-12 gave a smaller difference
    assert not r.equivalent


def test_rel_mode_per_unit_margin():
    ref = np.array([10.0, 12.0, 80.0, 82.0])           # one large unit dominates the pooled mean (46)
    test = ref * np.array([1.30, 1.28, 1.01, 0.99])    # small units are 28-30 % off
    r = compare_modalities(_long(ref, test, "d50"), ref="hr", tests=("sr",), margins={"d50": (0.10, "rel")}).iloc[0]
    assert not r.equivalent                            # pooled margin (4.6 um) passed this
    assert abs(r.mean_diff - np.mean([0.30, 0.28, 0.01, -0.01])) < 1e-9
    ok = compare_modalities(_long(ref, ref * 1.02, "d50"), ref="hr", tests=("sr",), margins={"d50": (0.10, "rel")}).iloc[0]
    assert ok.equivalent and abs(ok.mean_diff - 0.02) < 1e-9


if __name__ == "__main__":
    test_log_mode_no_clip_below_1e12(); test_rel_mode_per_unit_margin(); print("ok")
