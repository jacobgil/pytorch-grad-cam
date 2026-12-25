import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import AblationCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class _TwoChannelModel(nn.Module):
    """Class 0 reads channel 0 and class 1 reads channel 1."""

    def __init__(self, bias):
        super().__init__()
        self.features = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            self.features.weight.copy_(torch.eye(2).view(2, 2, 1, 1))
        self.bias = bias

    def forward(self, x):
        return self.features(x).mean(dim=(2, 3)) + self.bias


@pytest.mark.parametrize("bias", [1.0, -5.0])
def test_important_channel_is_highlighted_for_any_score_sign(bias):
    input_tensor = torch.zeros(1, 2, 8, 8)
    input_tensor[0, 0, :, :4] = 1
    input_tensor[0, 1, :, 4:] = 1
    model = _TwoChannelModel(bias)
    if bias < 0:
        assert model(input_tensor)[0, 0].item() < 0

    with AblationCAM(model=model, target_layers=[model.features]) as cam:
        grayscale_cam = cam(input_tensor, [ClassifierOutputTarget(0)])

    assert grayscale_cam[0, :, :4].min() > 0.99
    assert grayscale_cam[0, :, 4:].max() < 0.01
