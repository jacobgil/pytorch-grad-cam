import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import KPCA_CAM
from pytorch_grad_cam.utils.svd_on_activations import get_2d_projection_kernel


@pytest.mark.parametrize("kernel", ["sigmoid", "linear", "rbf", "cosine"])
def test_kernel_projection_is_positive_on_an_object_filling_most_of_the_frame(kernel):
    rng = np.random.default_rng(0)
    activations = (rng.random((16, 14, 14)) * 0.05).astype(np.float32)
    inside = np.zeros((14, 14), dtype=bool)
    inside[1:13, 1:11] = True
    activations[:, inside] += rng.random((16, 1)).astype(np.float32)

    projection = get_2d_projection_kernel(activations[None], kernel)[0]

    assert projection[inside].min() > projection[~inside].max()


def test_kpca_cam_highlights_an_object_filling_most_of_the_frame():
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 16, 1)
    with torch.no_grad():
        conv.weight.uniform_(0, 0.5)
        conv.bias.zero_()
    model = nn.Sequential(conv, nn.ReLU()).eval()
    input_tensor = torch.rand(1, 3, 24, 32) * 0.05
    input_tensor[:, :, 2:22, 2:26] += 1

    with KPCA_CAM(model, [model[1]]) as cam:
        result = cam(input_tensor)[0]

    assert result[2:22, 2:26].min() > result[:2].max()
