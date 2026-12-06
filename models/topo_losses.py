"""topo_losses.py - differentiable structure/biology-aware loss terms for 3D SR (PyTorch).

All terms act on a soft occupancy p in [0,1] (p = void probability), obtained from the SR
intensity by a frozen differentiable segmenter (here: a calibrated sigmoid around the HR Otsu
level; in training: the frozen MONAI segmenter).

- porosity_loss          : |mean p_sr - mean p_hr|
- soft_cldice            : Shit et al. 2021 (CVPR), soft skeleton via min/max pooling
- soft_euler             : Euler characteristic of the union of closed voxels with
                           soft occupancy; vertex/edge/face occupied = 1 - prod(1 - p)
                           over incident voxels (exact for binary p).
- granulometry           : soft morphological opening spectrum with cubic structuring elements
                           of half-width r (erode = -maxpool(-p), dilate = maxpool); the
                           opened fraction versus r is a differentiable accessible-porosity-
                           versus-cell-size curve. Loss = L1 between SR and HR spectra.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def soft_erode(p):
    p1 = -F.max_pool3d(-p, (3, 1, 1), 1, (1, 0, 0))
    p2 = -F.max_pool3d(-p, (1, 3, 1), 1, (0, 1, 0))
    p3 = -F.max_pool3d(-p, (1, 1, 3), 1, (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def soft_dilate(p):
    return F.max_pool3d(p, 3, 1, 1)


def soft_skel(p, iters=10):
    p1 = soft_dilate(soft_erode(p))
    skel = F.relu(p - p1)
    for _ in range(iters):
        p = soft_erode(p)
        p1 = soft_dilate(soft_erode(p))
        d = F.relu(p - p1)
        skel = skel + F.relu(d - skel * d)
    return skel


def soft_cldice(p_pred, p_true, iters=10, eps=1e-6):
    sp, st = soft_skel(p_pred, iters), soft_skel(p_true, iters)
    tprec = ((sp * p_true).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * p_pred).sum() + eps) / (st.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


def porosity_loss(p_pred, p_true):
    return (p_pred.mean() - p_true.mean()).abs()


def _any_occupied(p, k):
    """1 - prod(1-p) over k x k x k windows (stride 1), computed in log space."""
    lq = torch.log((1.0 - p).clamp_min(1e-6))
    s = F.avg_pool3d(lq, k, 1, 0) * (k[0] * k[1] * k[2])
    return 1.0 - torch.exp(s)


def soft_euler(p):
    """Euler characteristic (26-connected foreground, closed-cube union) of soft occupancy p
    [B,1,D,H,W]. Pads with zeros so boundary cells count. Returns [B]."""
    q = F.pad(p, (1, 1, 1, 1, 1, 1))
    V = _any_occupied(q, (2, 2, 2)).sum((1, 2, 3, 4))
    E = (_any_occupied(q, (2, 2, 1)).sum((1, 2, 3, 4)) + _any_occupied(q, (2, 1, 2)).sum((1, 2, 3, 4))
         + _any_occupied(q, (1, 2, 2)).sum((1, 2, 3, 4)))
    Fc = (_any_occupied(q, (2, 1, 1)).sum((1, 2, 3, 4)) + _any_occupied(q, (1, 2, 1)).sum((1, 2, 3, 4))
          + _any_occupied(q, (1, 1, 2)).sum((1, 2, 3, 4)))
    Cc = q.sum((1, 2, 3, 4))
    return V - E + Fc - Cc


def euler_density_loss(p_pred, p_true):
    n = p_true[0, 0].numel()
    return ((soft_euler(p_pred) - soft_euler(p_true)) / n * 1e3).abs().mean()


def soft_open(p, r):
    q = p
    for _ in range(r):
        q = soft_erode(q)
    for _ in range(r):
        q = -soft_erode(-q)          # same (cross / octahedral) structuring element
    return q


def granulometry(p, radii=(1, 2, 3, 4, 6)):
    return torch.stack([soft_open(p, r).mean() for r in radii])


def granulometry_loss(p_pred, p_true, radii=(1, 2, 3, 4, 6)):
    return (granulometry(p_pred, radii) - granulometry(p_true, radii)).abs().mean()
