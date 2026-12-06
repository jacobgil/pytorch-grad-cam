"""When ShapleyCAM's Hessian-vector product is present, and when it is not.

Issue #582 shows that a ReLU network can make the product all zeros, so
ShapleyCAM weights collapse to Grad-CAM. These tests add the missing half:
a smooth activation downstream of the target layer must apply the
``-0.5 * HVP`` correction. They also cover the target used by a one-logit
classifier whose last block is followed only by pooling and a linear head.
In that geometry the product is absent even if the block itself uses SiLU.
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.testing import assert_close

from pytorch_grad_cam import GradCAM, ShapleyCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def _fixed_input() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(1, 3, 8, 8, generator=generator)


def _assign_fixed_conv_and_linear(conv: nn.Conv2d, linear: nn.Linear) -> None:
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        conv.weight.copy_(torch.randn(conv.weight.shape, generator=generator) * 0.2)
        conv.bias.fill_(1.25)
        linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator) * 0.2)
        linear.bias.zero_()


class _DownstreamActivationNet(nn.Module):
    """Hook ``conv``. The chosen activation still sits between it and the score."""

    def __init__(self, activation: str):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)
        _assign_fixed_conv_and_linear(self.conv, self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        if self.activation == "relu":
            features = F.relu(features)
        elif self.activation == "leaky_relu":
            features = F.leaky_relu(features, negative_slope=0.1)
        elif self.activation == "tanh":
            features = torch.tanh(features)
        elif self.activation == "silu":
            features = F.silu(features)
        else:
            raise ValueError(self.activation)
        return self.fc(self.pool(features).flatten(1))


class _LastBlock(nn.Module):
    def __init__(self, activation: str):
        super().__init__()
        self.activation = activation
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv(x)
        if self.activation == "relu":
            return F.relu(features)
        if self.activation == "silu":
            return F.silu(features)
        raise ValueError(self.activation)


class _LastBlockThenLinearHead(nn.Module):
    """Hook ``block``. Pooling, dropout, and a one-logit linear layer follow it."""

    def __init__(self, activation: str):
        super().__init__()
        self.block = _LastBlock(activation)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(4, 1)
        _assign_fixed_conv_and_linear(self.block.conv, self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.block(x)).flatten(1)
        return self.fc(self.dropout(features))


def _weights(model: nn.Module, layer: nn.Module, cam_cls):
    captured = {}
    original = cam_cls.get_cam_weights

    def wrapped(self, input_tensor, target_layer, target_category, activations, grads):
        if cam_cls is ShapleyCAM:
            hvp = torch.autograd.grad(
                outputs=grads,
                inputs=activations,
                grad_outputs=activations,
                retain_graph=True,
                allow_unused=True,
            )[0]
            captured["hvp"] = None if hvp is None else hvp.detach().cpu().clone()
            captured["grads"] = grads.detach().cpu().clone()
        weights = original(
            self, input_tensor, target_layer, target_category, activations, grads
        )
        captured["weights"] = torch.tensor(weights)
        return weights

    cam_cls.get_cam_weights = wrapped
    try:
        model.eval()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with cam_cls(model, [layer]) as cam:
                cam(input_tensor=_fixed_input(), targets=[ClassifierOutputTarget(0)])
        captured["warned"] = any(
            "second-order term is absent" in str(item.message) for item in caught
        )
    finally:
        cam_cls.get_cam_weights = original
    return captured


def _pair(model_factory, layer_name: str):
    grad_model = model_factory()
    shapley_model = model_factory()
    grad = _weights(grad_model, getattr(grad_model, layer_name), GradCAM)
    shapley = _weights(shapley_model, getattr(shapley_model, layer_name), ShapleyCAM)
    return grad, shapley


def test_downstream_relu_and_leaky_relu_match_gradcam():
    images = _fixed_input()
    for activation in ("relu", "leaky_relu"):
        probe = _DownstreamActivationNet(activation).eval()
        with torch.no_grad():
            preactivation = probe.conv(images)
        assert preactivation.abs().min() > 1e-2

        grad, shapley = _pair(lambda activation=activation: _DownstreamActivationNet(activation), "conv")
        assert shapley["hvp"] is not None
        assert shapley["hvp"].abs().max().item() == 0.0
        assert shapley["warned"]
        assert not grad["warned"]
        assert_close(shapley["weights"], grad["weights"])


def test_downstream_tanh_and_silu_apply_half_hvp_correction():
    for activation in ("tanh", "silu"):
        grad, shapley = _pair(
            lambda activation=activation: _DownstreamActivationNet(activation), "conv"
        )
        hvp = shapley["hvp"]
        assert hvp is not None
        assert hvp.abs().max().item() > 0.0
        assert not shapley["warned"]

        expected = (shapley["grads"] - 0.5 * hvp).mean(dim=(2, 3))
        assert_close(shapley["weights"], expected)
        assert (shapley["weights"] - grad["weights"]).abs().max().item() > 1e-6


def test_last_block_before_linear_head_has_no_second_order_term():
    """The hooked tensor is already past SiLU or ReLU, and the head is linear."""

    for activation in ("relu", "silu"):
        grad, shapley = _pair(
            lambda activation=activation: _LastBlockThenLinearHead(activation),
            "block",
        )
        assert shapley["hvp"] is None
        assert shapley["warned"]
        assert_close(shapley["weights"], grad["weights"])
