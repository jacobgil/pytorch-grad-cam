import numpy as np
import pytest
import torch
import torch.nn as nn
import torchvision

from pytorch_grad_cam import FullGrad
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class TwoConvNet(nn.Module):
    """The forward pass is always first -> second, only the order in which the
    layers are defined changes."""

    def __init__(self, define_second_first=False, unused_layer=False):
        super().__init__()
        if define_second_first:
            self.second = nn.Conv2d(6, 6, kernel_size=3, padding=1)
            self.first = nn.Conv2d(3, 6, kernel_size=3, padding=1)
        else:
            self.first = nn.Conv2d(3, 6, kernel_size=3, padding=1)
            if unused_layer:
                self.unused = nn.Conv2d(6, 6, kernel_size=1)
            self.second = nn.Conv2d(6, 6, kernel_size=3, padding=1)
        self.fc = nn.Linear(6, 3)

    def forward(self, x):
        x = torch.relu(self.first(x))
        x = torch.relu(self.second(x))
        return self.fc(x.mean(dim=(2, 3)))


def run_fullgrad(model, input_tensor):
    targets = [ClassifierOutputTarget(1)] * input_tensor.shape[0]
    with FullGrad(model, []) as cam:
        return cam(input_tensor=input_tensor, targets=targets)


@pytest.mark.parametrize("variant", [
    {"define_second_first": True},
    {"unused_layer": True},
])
def test_fullgrad_does_not_depend_on_layer_definition(variant):
    torch.manual_seed(0)
    reference = TwoConvNet().eval()
    # Biases of very different size, so that a mix-up is clearly visible.
    with torch.no_grad():
        reference.first.bias.copy_(torch.linspace(0.1, 5, 6))
        reference.second.bias.copy_(torch.linspace(1, 0.1, 6))
    model = TwoConvNet(**variant).eval()
    model.load_state_dict(reference.state_dict(), strict=False)
    input_tensor = torch.rand(2, 3, 16, 16)
    assert torch.equal(model(input_tensor), reference(input_tensor))

    np.testing.assert_allclose(run_fullgrad(model, input_tensor),
                               run_fullgrad(reference, input_tensor),
                               atol=1e-6)


def test_fullgrad_inception_v3_with_auxiliary_classifier():
    # https://github.com/jacobgil/pytorch-grad-cam/issues/371
    torch.manual_seed(0)
    model = torchvision.models.inception_v3(
        weights=None, aux_logits=True, init_weights=False).eval()
    cam = run_fullgrad(model, torch.rand(1, 3, 128, 128))
    assert cam.shape == (1, 128, 128)
    assert np.all(np.isfinite(cam))
