"""ctalign -- robust HR/LR micro-CT alignment for paired super-resolution data.

Public API::

    from ctalign import AlignConfig, align_pair
    result = align_pair("hr_folder", "lr_folder", out_dir="aligned/sample", config=AlignConfig())
    result.verdict, result.hr_to_lr  # 'PASS'|'REVIEW'|'FAIL', 4x4 affine (z,y,x, micrometres)

See ``docs/ctalign.md`` for the method, outputs and failure flags.
"""
from .api import AlignConfig, AlignResult, align_pair

__all__ = ["AlignConfig", "AlignResult", "align_pair"]
__version__ = "2.0.0"
