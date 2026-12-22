import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_grad_cam import ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def _normalize(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


class _RecordWeights(ScoreCAM):
    def get_cam_weights(self, *args):
        self.weights = super().get_cam_weights(*args)
        return self.weights


def test_score_cam_supports_3d_volumes():
    torch.manual_seed(0)
    conv = nn.Conv3d(1, 4, 3, stride=2, padding=1)
    model = nn.Sequential(conv, nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(4, 3)).eval()
    input_tensor = torch.rand(2, 1, 5, 7, 9)
    categories = [0, 2]

    # Score-CAM: mask the input with every upsampled activation map, and weight
    # the maps by the softmax of the resulting scores.
    expected = []
    with torch.no_grad():
        for volume, category in zip(input_tensor, categories):
            activations = model[:2](volume[None])
            masks = F.interpolate(activations, size=volume.shape[1:], mode="trilinear", align_corners=True)[0]
            scores = torch.stack(
                [model(volume[None] * _normalize(mask))[0, category] for mask in masks])
            expected.append(torch.softmax(scores, 0))

    with _RecordWeights(model, [model[1]]) as cam:
        result = cam(input_tensor, [ClassifierOutputTarget(c) for c in categories])

    assert result.shape == (2, 5, 7, 9)
    np.testing.assert_allclose(cam.weights, torch.stack(expected).numpy(), atol=1e-5)
