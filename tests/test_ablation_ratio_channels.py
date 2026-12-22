import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import AblationCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class _RecordWeights(AblationCAM):
    def get_cam_weights(self, *args):
        self.weights = super().get_cam_weights(*args)
        return self.weights


@pytest.mark.parametrize("ratio", [0.6, 0.75, 0.9])
def test_every_channel_keeps_its_ablation_weight_above_half_ratio(ratio):
    """Above 0.5 the highest and lowest ranked channels cover all of the channels."""
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 20, 3, padding=1)
    fc = nn.Linear(20, 5)
    model = nn.Sequential(conv, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), fc).eval()
    input_tensor = torch.rand(2, 3, 16, 24)
    categories = [1, 2]

    # Ablation-CAM weights, one channel at a time: (y - y_without_k) / y
    with torch.no_grad():
        activations = torch.relu(conv(input_tensor))
        expected = []
        for image, category in zip(activations, categories):
            score = fc(image.mean(dim=(1, 2)))[category]
            drops = []
            for channel in range(image.shape[0]):
                ablated = image.clone()
                ablated[channel] = 0
                drops.append((score - fc(ablated.mean(dim=(1, 2)))[category]) / score)
            expected.append(torch.stack(drops))

    with _RecordWeights(model, [model[1]], ratio_channels_to_ablate=ratio) as cam:
        cam(input_tensor, [ClassifierOutputTarget(c) for c in categories])

    np.testing.assert_allclose(cam.weights, torch.stack(expected).numpy(), atol=1e-5)
