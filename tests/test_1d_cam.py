import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import (
    FEM,
    AblationCAM,
    EigenCAM,
    EigenGradCAM,
    GradCAM,
    GradCAMElementWise,
    GradCAMPlusPlus,
    HiResCAM,
    KPCA_CAM,
    LayerCAM,
    ScoreCAM,
    ShapleyCAM,
    XGradCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

torch.manual_seed(0)


class Tiny1DConvNet(nn.Module):
    def __init__(self, kernel_size=3, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(1, 4, kernel_size=kernel_size, stride=stride, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


@pytest.mark.parametrize("cam_cls", [
    GradCAM, HiResCAM, GradCAMElementWise, GradCAMPlusPlus, XGradCAM,
    LayerCAM, EigenCAM, EigenGradCAM, KPCA_CAM, FEM, ShapleyCAM,
    ScoreCAM, AblationCAM])
@pytest.mark.parametrize("stride", [1, 2])
def test_cam_methods_support_1d_conv_layers(cam_cls, stride):
    model = Tiny1DConvNet(stride=stride).eval()
    input_tensor = torch.randn(2, 1, 50)

    with cam_cls(model, [model.conv]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)

    assert grayscale_cam.shape == (2, 50)
    assert np.all(np.isfinite(grayscale_cam))


def test_grad_cam_1d_highlights_the_part_of_the_signal_the_class_uses():
    # The class 0 logit is the mean of relu(x), so only the bump contributes.
    model = Tiny1DConvNet().eval()
    model.conv = nn.Conv1d(1, 1, kernel_size=1, bias=False)
    model.fc = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.conv.weight.fill_(1.0)
        model.fc.weight.copy_(torch.tensor([[1.0], [-1.0]]))

    input_tensor = torch.zeros(1, 1, 50)
    input_tensor[..., 30:35] = 1.0
    expected = np.zeros(50, dtype=np.float32)
    expected[30:35] = 1.0

    with GradCAM(model, [model.conv]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)

    np.testing.assert_allclose(grayscale_cam[0], expected, atol=1e-3)


class TwoLayer1DConvNet(nn.Module):
    def __init__(self, in_channels=2, channels=2, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, stride=stride, bias=False)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, 2, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


@pytest.mark.parametrize("cam_cls", [ScoreCAM, AblationCAM])
def test_score_and_ablation_cam_1d_localize_the_relevant_channel(cam_cls):
    # Two bumps on separate channels, class 0 only uses channel 1.
    model = TwoLayer1DConvNet().eval()
    with torch.no_grad():
        model.conv1.weight.copy_(torch.eye(2).unsqueeze(-1))
        model.conv2.weight.copy_(torch.eye(2).unsqueeze(-1))
        model.fc.weight.copy_(torch.tensor([[0.0, 50.0], [0.0, -50.0]]))

    input_tensor = torch.zeros(1, 2, 50)
    input_tensor[0, 0, 10:15] = 1.0
    input_tensor[0, 1, 30:35] = 1.0

    with cam_cls(model, [model.conv2]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)

    assert grayscale_cam.shape == (1, 50)
    assert grayscale_cam[0, 30:35].mean() > 0.98
    assert grayscale_cam[0, 10:15].mean() < 0.02


def test_ablation_cam_1d_batch_size_and_ratio():
    torch.manual_seed(0)
    model = TwoLayer1DConvNet(in_channels=2, channels=4, stride=2).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.abs_()
    input_tensor = torch.rand(2, 2, 50) + 0.1

    with AblationCAM(model, [model.conv2], batch_size=1) as cam:
        cam_b1 = cam(input_tensor=input_tensor, targets=None)
    with AblationCAM(model, [model.conv2], batch_size=3) as cam:
        cam_b3 = cam(input_tensor=input_tensor, targets=None)
    np.testing.assert_allclose(cam_b3, cam_b1, atol=1e-5)

    with AblationCAM(model, [model.conv2], batch_size=2, ratio_channels_to_ablate=0.25) as cam:
        cam_ratio = cam(input_tensor=input_tensor, targets=None)
    assert cam_ratio.shape == (2, 50)
    assert np.all(np.isfinite(cam_ratio))


@pytest.mark.parametrize("cam_cls", [GradCAM, ScoreCAM, AblationCAM, EigenCAM])
def test_aug_smooth_1d_averages_over_flipped_and_scaled_signals(cam_cls):
    model = Tiny1DConvNet().eval()
    input_tensor = torch.randn(2, 1, 50)
    targets = [ClassifierOutputTarget(0), ClassifierOutputTarget(1)]

    with cam_cls(model, [model.conv]) as cam:
        smoothed = cam(input_tensor=input_tensor, targets=targets, aug_smooth=True)
        expected = []
        for factor in [0.9, 1.0, 1.1]:
            expected.append(cam(input_tensor=input_tensor * factor, targets=targets))
            flipped = cam(input_tensor=input_tensor.flip(-1) * factor, targets=targets)
            expected.append(flipped[:, ::-1])

    np.testing.assert_allclose(smoothed, np.mean(expected, axis=0), atol=1e-5)
