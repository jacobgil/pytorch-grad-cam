"""ShapleyCAM with a ``reshape_transform``, as needed for ViT or Swin layers.

ShapleyCAM keeps the hooked activations attached to the graph, so they are
stored in the layout the layer produced, for example batch x tokens x channels.
The transform has to be applied to them before they are multiplied with the
channel weights, like it is for every other CAM method.
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import GradCAM, ShapleyCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

GRID = 4
CHANNELS = 6


def _tokens_to_image(tokens: torch.Tensor) -> torch.Tensor:
    return tokens.reshape(tokens.size(0), GRID, GRID, tokens.size(2)).permute(0, 3, 1, 2)


class _Block(nn.Module):
    """Returns batch x tokens x channels, or batch x channels x height x width."""

    def __init__(self, channels_first: bool):
        super().__init__()
        self.channels_first = channels_first
        self.linear = nn.Linear(CHANNELS, CHANNELS)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.linear(tokens)
        if self.channels_first:
            # Not a view, so that releasing the CAM can detach it in place.
            return _tokens_to_image(tokens).contiguous()
        return tokens


class _TokenNet(nn.Module):
    """The same function for both layouts of the hooked ``block`` output."""

    def __init__(self, channels_first: bool):
        super().__init__()
        self.channels_first = channels_first
        self.embed = nn.Conv2d(3, CHANNELS, kernel_size=4, stride=4)
        self.block = _Block(channels_first)
        self.fc = nn.Linear(CHANNELS, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(x).flatten(2).transpose(1, 2)
        # A smooth activation after the hooked layer keeps the
        # Hessian-vector product of ShapleyCAM from vanishing.
        features = torch.tanh(self.block(tokens))
        if not self.channels_first:
            features = _tokens_to_image(features)
        return self.fc(features.mean(dim=(2, 3)))


def _run(cam_method, channels_first: bool) -> np.ndarray:
    torch.manual_seed(0)
    model = _TokenNet(channels_first).eval()
    input_tensor = torch.rand(2, 3, GRID * 4, GRID * 4)
    targets = [ClassifierOutputTarget(0), ClassifierOutputTarget(2)]
    reshape_transform = None if channels_first else _tokens_to_image
    cam = cam_method(model, [model.block], reshape_transform=reshape_transform)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grayscale_cam = cam(input_tensor, targets)
    cam.activations_and_grads.release()
    return grayscale_cam


@pytest.mark.parametrize("cam_method", [GradCAM, ShapleyCAM])
def test_reshape_transform_matches_channels_first_layer(cam_method):
    expected = _run(cam_method, channels_first=True)
    actual = _run(cam_method, channels_first=False)

    assert actual.shape == (2, GRID * 4, GRID * 4)
    assert expected.max() > 0
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_shapley_cam_with_reshape_transform_differs_from_grad_cam():
    # Guards the comparison above: the second-order term must be in play.
    shapley = _run(ShapleyCAM, channels_first=False)
    grad_cam = _run(GradCAM, channels_first=False)
    assert not np.allclose(shapley, grad_cam, atol=1e-4)
