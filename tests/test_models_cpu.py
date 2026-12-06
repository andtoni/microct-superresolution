"""CPU forward/backward smoke tests on synthetic 3D volumes (no real data or weights)."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sr_model import SR3DNet
from models.topo_losses import porosity_loss, soft_cldice, soft_euler


def test_sr3dnet_forward_backward_cpu():
    torch.manual_seed(0)
    model = SR3DNet(channels=8, n_groups=1, n_blocks=1)
    x = torch.randn(1, 1, 16, 16, 16, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_topology_losses_differentiable_cpu():
    torch.manual_seed(1)
    logits = torch.randn(1, 1, 12, 12, 12, requires_grad=True)
    pred = torch.sigmoid(logits)
    target = (torch.rand(1, 1, 12, 12, 12) > 0.5).float()

    l_por = porosity_loss(pred, target)
    l_cld = soft_cldice(pred, target, iters=2)
    l_eul = (soft_euler(pred) - soft_euler(target)).abs().mean()

    total = l_por + l_cld + l_eul
    assert torch.isfinite(total)
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
