import numpy as np
import pytest
import torch

from pytorch_grad_cam.metrics.perturbation_confidence import RemoveLeastRelevantFirst, RemoveMostRelevantFirst


def _keep_mask(image, mask):
    return mask


def _cam_with_zeros(zero_fraction, size=20):
    """A CAM whose lowest `zero_fraction` of pixels are exactly zero, as left by the ReLU."""
    values = np.linspace(0.0, 1.0, size * size)
    values[: int(zero_fraction * size * size)] = 0.0
    return torch.from_numpy(np.random.default_rng(0).permutation(values).reshape(size, size).astype(np.float32))


@pytest.mark.parametrize("method", [RemoveMostRelevantFirst, RemoveLeastRelevantFirst])
@pytest.mark.parametrize("zero_fraction", [0.0, 0.5, 0.85])
@pytest.mark.parametrize("percentile", [10, 30, 50, 70, 90])
def test_removed_fraction_does_not_depend_on_ties(method, zero_fraction, percentile):
    cam = _cam_with_zeros(zero_fraction)
    image = torch.zeros(1, *cam.shape)
    kept = method(percentile, _keep_mask)(image, cam)
    assert kept.mean().item() == pytest.approx(percentile / 100, abs=1 / cam.numel())


@pytest.mark.parametrize("zero_fraction", [0.5, 0.85])
def test_ties_only_reorder_equal_pixels(zero_fraction):
    cam = _cam_with_zeros(zero_fraction)
    image = torch.zeros(1, *cam.shape)
    # Most relevant first keeps the least relevant pixels: every kept pixel is
    # at most as relevant as every removed pixel.
    kept = RemoveMostRelevantFirst(30, _keep_mask)(image, cam).bool()
    assert cam[kept].max() <= cam[~kept].min()
    kept = RemoveLeastRelevantFirst(30, _keep_mask)(image, cam).bool()
    assert cam[kept].min() >= cam[~kept].max()
