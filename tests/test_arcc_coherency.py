import numpy as np
import pytest
import torch

from pytorch_grad_cam.metrics.arcc import Coherency, batch_pearson_coherency


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_pearson_preserves_low_contrast_similarity(dtype):
    cam = np.array([[0, 1], [2, 3]], dtype=dtype) * 1e-5
    batch = np.stack([cam, cam, cam])
    other = np.stack([cam, cam[::-1, ::-1], np.zeros_like(cam)])

    with np.errstate(divide="raise", invalid="raise"):
        actual = batch_pearson_coherency(batch, other)

    np.testing.assert_allclose(actual, [1, -1, 0], atol=1e-6)


def test_single_pixel_has_the_same_fallback_as_a_constant_map():
    maps = np.ones((2, 1, 1), dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(batch_pearson_coherency(maps, maps), [0, 0])


def test_pearson_centers_the_smallest_nonzero_contrast():
    tiny = np.array([[[0.0, np.nextafter(0.0, 1.0)]]])
    descending = np.array([[[1.0, 0.0]]])
    np.testing.assert_allclose(batch_pearson_coherency(tiny, descending), [-1.0])


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int16])
def test_pearson_accepts_binary_masks(dtype):
    mask = np.array([[[0, 1], [1, 0]]], dtype=dtype)
    for other in (mask, mask.astype(np.float32)):
        result = batch_pearson_coherency(mask, other)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, [1])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_pearson_on_read_only_strided_maps(dtype):
    maps = np.array([[[0, 1, 0], [1, 0, 1]]], dtype=dtype)
    other = np.array([[[1, 1, 0], [1, 0, 0]]], dtype=dtype)
    maps.setflags(write=False)
    other.setflags(write=False)
    result = batch_pearson_coherency(maps.transpose(0, 2, 1), other.transpose(0, 2, 1))
    assert result.dtype == dtype
    np.testing.assert_allclose(result, [1 / 3], atol=np.finfo(dtype).eps)


def test_coherency_preserves_the_order_of_two_explanations():
    cam = np.array([[0, 1], [0, 1]], dtype=np.float32)
    maps = np.stack([cam, cam])

    def masked_maps(input_tensor, targets):
        return np.stack([cam * 1e-10, np.array([[0, 1], [0, 0]], dtype=np.float32)])

    scores = Coherency()(torch.ones(2, 1, 2, 2), maps, [], None, masked_maps)
    np.testing.assert_allclose(scores, [1, (1 + 1 / np.sqrt(3)) / 2], atol=1e-6)
    assert scores[0] > scores[1]
