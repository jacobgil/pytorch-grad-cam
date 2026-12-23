"""Regression tests for FinerCAM:

1. Supports the `with FinerCAM(...) as cam:` protocol used by cam.py (K3).
2. Does not IndexError on models with fewer than 4 output classes (K8).
3. References self.base_cam._htcore (single underscore) so name-mangling does
   not break HPU users (K10 — static check since no HPU hardware in CI).
4. Accepts `aug_smooth` like the other methods, since cam.py always passes it.
"""

import inspect

import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import FinerCAM, GradCAM
from pytorch_grad_cam.utils.model_targets import FinerWeightedTarget


def _cnn(num_classes: int) -> nn.Module:
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, num_classes)

        def forward(self, x):
            return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))

    m = M()
    m.eval()
    return m


def test_finercam_supports_context_manager():
    model = _cnn(10)
    with FinerCAM(model=model, target_layers=[model.conv]) as cam:
        assert cam is not None


def test_finercam_runs_on_binary_classifier_without_index_error():
    model = _cnn(2)
    x = torch.randn(1, 3, 16, 16)
    with FinerCAM(model=model, target_layers=[model.conv]) as cam:
        out = cam(input_tensor=x, targets=None)
    assert out.shape == (1, 16, 16)


def test_finercam_runs_on_ternary_classifier_without_index_error():
    model = _cnn(3)
    x = torch.randn(1, 3, 16, 16)
    with FinerCAM(model=model, target_layers=[model.conv]) as cam:
        out = cam(input_tensor=x, targets=None)
    assert out.shape == (1, 16, 16)


def test_finercam_htcore_is_single_underscore():
    """Guard against re-introducing the name-mangled `__htcore` attribute."""
    src = inspect.getsource(FinerCAM)
    assert "self.base_cam.__htcore" not in src, (
        "FinerCAM must not reference self.base_cam.__htcore (name-mangled)"
    )
    assert "self.base_cam._htcore" in src, "FinerCAM should call into _htcore"


@pytest.mark.parametrize("aug_smooth", [False, True])
@pytest.mark.parametrize("eigen_smooth", [False, True])
def test_finercam_smoothing_matches_the_base_method(aug_smooth, eigen_smooth):
    """With the same explicit targets, FinerCAM is just its base method."""
    torch.manual_seed(0)
    model = _cnn(10)
    x = torch.randn(2, 3, 16, 24)
    targets = [FinerWeightedTarget(0, [1, 2, 3], 1), FinerWeightedTarget(4, [5, 6], 1)]
    kwargs = dict(input_tensor=x, targets=targets, aug_smooth=aug_smooth, eigen_smooth=eigen_smooth)

    with GradCAM(model=model, target_layers=[model.conv]) as cam:
        expected = cam(**kwargs)
    with FinerCAM(model=model, target_layers=[model.conv]) as cam:
        out = cam(**kwargs)

    assert expected.max() > 0
    assert out.shape == (2, 16, 24)
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_finercam_aug_smooth_keeps_the_finercam_arguments():
    torch.manual_seed(0)
    model = _cnn(10)
    x = torch.randn(1, 3, 16, 16)
    seen = []

    with FinerCAM(model=model, target_layers=[model.conv]) as cam:
        forward = cam.forward

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return forward(*args, **kwargs)

        cam.forward = spy
        cam(x, aug_smooth=True, alpha=0.5, comparison_categories=[1, 2])
        assert len(seen) == len(cam.base_cam.tta_transforms)

    assert all(k == {"alpha": 0.5, "comparison_categories": [1, 2]} for k in seen)
