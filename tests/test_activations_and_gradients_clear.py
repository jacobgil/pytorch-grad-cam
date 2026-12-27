import torch
import torch.nn as nn

from pytorch_grad_cam.activations_and_gradients import ActivationsAndGradients


def test_clear_detaches_non_views_and_skips_views():
    layer = nn.Identity()
    ag = ActivationsAndGradients(layer, [layer], reshape_transform=None, detach=False)

    base = torch.randn(2, 4, requires_grad=True)
    non_view_act = base * 2
    view_act = non_view_act.view(1, 2, 4)
    non_view_grad = base + 1
    view_grad = non_view_grad.expand(1, 2, 4)

    assert not non_view_act._is_view()
    assert view_act._is_view()
    assert not non_view_grad._is_view()
    assert view_grad._is_view()

    ag.activations = [non_view_act, view_act]
    ag.gradients = [non_view_grad, view_grad]

    ag.clear()

    assert ag.activations == []
    assert ag.gradients == []
    assert non_view_act.grad_fn is None
    assert not non_view_act.requires_grad
    assert non_view_grad.grad_fn is None
    assert not non_view_grad.requires_grad

    ag.release()
    assert ag.handles == []


def test_release_handles_second_order_gradient_views():
    class _PoolHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, 1)

        def forward(self, x):
            return self.fc(self.pool(torch.tanh(self.conv(x))).flatten(1))

    model = _PoolHead().eval()
    ag = ActivationsAndGradients(model, [model.conv], reshape_transform=None, detach=False)
    x = torch.randn(1, 3, 8, 8, requires_grad=True)
    out = ag(x)
    torch.autograd.grad(out.sum(), x, retain_graph=True, create_graph=True)

    assert len(ag.activations) == 1
    assert len(ag.gradients) == 1

    ag.release()
    assert ag.activations == []
    assert ag.gradients == []
    assert ag.handles == []
