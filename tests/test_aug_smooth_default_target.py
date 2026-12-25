"""``aug_smooth=True`` with ``targets=None`` explains one class per image.

The highest scoring class has to be picked once, from the original image. If it
is picked again for every augmented image, the averaged CAM mixes different
classes whenever an augmentation changes the prediction.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import EigenCAM, GradCAM, HiResCAM, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class _LeftRightNet(nn.Module):
    """Class 0 looks for channel 0 on the left, class 1 for channel 1 there."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 2, kernel_size=1, bias=False)
        self.conv.weight.data = torch.eye(2)[:, :, None, None]

    def forward(self, x):
        features = self.conv(x)
        return features[..., : x.size(-1) // 2].mean(dim=(2, 3))


def _images():
    # Channel 0 is bright on the left and channel 1 on the right, so a
    # horizontal flip changes the prediction. The second image is the reverse.
    image = torch.zeros(2, 8, 8)
    image[0, 1:4, 0:3] = 1.0
    image[1, 4:7, 5:8] = 1.0
    return torch.stack([image, image.flip(0)])


def test_the_flip_changes_the_prediction():
    model = _LeftRightNet().eval()
    images = _images()
    assert model(images).argmax(dim=1).tolist() == [0, 1]
    assert model(images.flip(-1)).argmax(dim=1).tolist() == [1, 0]


@pytest.mark.parametrize("cam_method", [GradCAM, HiResCAM, ScoreCAM])
@pytest.mark.parametrize("eigen_smooth", [False, True])
def test_aug_smooth_uses_the_class_predicted_for_the_original_image(cam_method, eigen_smooth):
    model = _LeftRightNet().eval()
    images = _images()
    targets = [ClassifierOutputTarget(0), ClassifierOutputTarget(1)]
    with cam_method(model=model, target_layers=[model.conv]) as cam:
        expected = cam(images, targets=targets, aug_smooth=True, eigen_smooth=eigen_smooth)
        actual = cam(images, aug_smooth=True, eigen_smooth=eigen_smooth)

    assert expected.max() > 0
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_methods_without_targets_do_not_run_the_model_again():
    model = _LeftRightNet().eval()
    calls = []
    model.register_forward_hook(lambda *args: calls.append(1))
    with EigenCAM(model=model, target_layers=[model.conv]) as cam:
        cam(_images(), aug_smooth=True)
        assert len(calls) == len(cam.tta_transforms)
