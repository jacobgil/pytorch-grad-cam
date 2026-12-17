import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import (
    FEM,
    AblationCAM,
    EigenCAM,
    EigenGradCAM,
    FullGrad,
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
    ScoreCAM, AblationCAM, FullGrad])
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


@pytest.mark.parametrize("length", [50, 6])
def test_fullgrad_1d_skips_flat_batchnorm_and_supports_eigen_smooth(length):
    class Conv1dWithBatchNormNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(2, 4, kernel_size=3, stride=2, padding=1)
            self.bn_conv = nn.BatchNorm1d(4)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc1 = nn.Linear(4, 4)
            self.bn_fc = nn.BatchNorm1d(4)
            self.fc2 = nn.Linear(4, 2)

        def forward(self, x):
            x = torch.relu(self.bn_conv(self.conv(x)))
            x = self.pool(x).flatten(1)
            x = torch.relu(self.bn_fc(self.fc1(x)))
            return self.fc2(x)

    torch.manual_seed(0)
    model = Conv1dWithBatchNormNet().eval()
    input_tensor = torch.randn(2, 2, length)

    for eigen_smooth in (False, True):
        with FullGrad(model, []) as cam:
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=None,
                eigen_smooth=eigen_smooth,
            )
        assert grayscale_cam.shape == (2, length)
        assert np.all(np.isfinite(grayscale_cam))


@pytest.mark.parametrize("use_batchnorm", [False, True])
def test_fullgrad_1d_uses_conv_and_batchnorm_bias_gradients(use_batchnorm):
    # Input is 0 on [30:35] and -2 elsewhere, so input * grad is 0 everywhere
    # and only the conv or batchnorm bias term localizes the active region.
    class BiasOnly1DNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(1, 1, kernel_size=1, bias=not use_batchnorm)
            self.bn = nn.BatchNorm1d(1) if use_batchnorm else nn.Identity()
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(1, 2, bias=False)

        def forward(self, x):
            x = torch.relu(self.bn(self.conv(x)))
            return self.fc(self.pool(x).flatten(1))

    model = BiasOnly1DNet().eval()
    with torch.no_grad():
        model.conv.weight.fill_(1.0)
        if use_batchnorm:
            model.bn.weight.fill_(1.0)
            model.bn.bias.fill_(0.0)
            model.bn.running_mean.fill_(-1.0)
            model.bn.running_var.fill_(1.0)
        else:
            model.conv.bias.fill_(1.0)
        model.fc.weight.copy_(torch.tensor([[1.0], [-1.0]]))

    input_tensor = torch.full((1, 1, 50), -2.0)
    input_tensor[..., 30:35] = 0.0
    expected = np.zeros(50, dtype=np.float32)
    expected[30:35] = 1.0

    with FullGrad(model, []) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)

    np.testing.assert_allclose(grayscale_cam[0], expected, atol=1e-3)
