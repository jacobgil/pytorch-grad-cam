import numpy as np
import pytest
import torch
from scipy.sparse import isspmatrix_csc

from pytorch_grad_cam.metrics.perturbation_confidence import RemoveLeastRelevantFirst, RemoveMostRelevantFirst
from pytorch_grad_cam.metrics.road import (
    NoisyLinearImputer,
    ROADCombined,
    ROADLeastRelevantFirst,
    ROADMostRelevantFirst,
    neighbors_weights,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


devices = ["cpu"]
if torch.cuda.is_available():
    devices.append("cuda")
if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    devices.append("mps")


@pytest.fixture(autouse=True)
def preserve_cpu_rng():
    # Noise and tie-breaking in these tests use only the CPU generator.
    with torch.random.fork_rng(devices=[]):
        yield


@pytest.mark.parametrize("shape", [(1, 1), (0, 3), (3, 0), (4, 5)])
def test_no_missing_pixels_return_independent_copy(shape):
    image = torch.ones(3, *shape, dtype=torch.float64, requires_grad=True)
    result = NoisyLinearImputer()(image, torch.ones(shape))
    torch.testing.assert_close(result, image)
    if image.numel():
        assert result.data_ptr() != image.data_ptr()


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (4, 5)])
def test_all_missing_pixels_use_zero_prior_plus_noise(shape):
    image = torch.ones(3, *shape, dtype=torch.float64)
    mask = torch.zeros(shape)
    torch.testing.assert_close(NoisyLinearImputer(noise=0)(image, mask), torch.zeros_like(image))
    torch.default_generator.manual_seed(1234)
    noisy = NoisyLinearImputer(noise=0.1)(image, mask)
    torch.default_generator.manual_seed(1234)
    torch.testing.assert_close(noisy, NoisyLinearImputer(noise=0.1)(-image, mask))
    assert noisy.isfinite().all() and noisy.count_nonzero() > 0


@pytest.mark.parametrize("mask", [torch.zeros(1, 1), torch.ones(1, 1), torch.ones(4, 2)])
def test_spatial_mismatch_is_rejected_before_fast_paths(mask):
    image = torch.ones(1, 2, 4)
    with pytest.raises(ValueError, match="spatial dimensions"):
        NoisyLinearImputer()(image, mask)
    with pytest.raises(ValueError, match="spatial dimensions"):
        NoisyLinearImputer.setup_sparse_system(mask.numpy(), image.numpy(), neighbors_weights)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("channels,missing", [(1, 1), (1, 2), (3, 1), (4, 2)])
def test_impute_strip_preserves_tensor_properties(device, dtype, channels, missing):
    if device == "mps" and dtype == torch.float64:
        pytest.skip("MPS has no float64 tensors")
    if device == "mps" and dtype == torch.bfloat16 and not torch.backends.mps.is_macos_or_newer(14, 0):
        pytest.skip("MPS bfloat16 requires macOS 14")
    # Strided inputs with distinct channel boundaries and a known linear solution.
    expected = torch.arange(channels * 4, dtype=dtype, device=device).reshape(channels, 1, 4)
    image = expected.repeat_interleave(2, dim=2)[:, :, ::2]
    mask = torch.ones((1, 8), dtype=dtype, device=device)[:, ::2]
    mask[:, 1:1 + missing] = 0
    image[:, :, 1:1 + missing] = -1
    original = image.clone()
    result = NoisyLinearImputer(noise=0)(image.requires_grad_(), mask.requires_grad_())
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(image, original)


def test_sparse_system_boundary_weights_and_channel_order():
    image = np.array([[[6., 0., 0., 12.]], [[18., 0., 0., 24.]]])
    mask = np.array([[1, 0, 0, 1]])
    matrix, rhs = NoisyLinearImputer.setup_sparse_system(mask, image, neighbors_weights)
    assert isspmatrix_csc(matrix)
    np.testing.assert_allclose(matrix.toarray(), np.array([[-2, 1], [1, -2]]) / 6, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(rhs, [[-1, -3], [-2, -4]])


def test_one_shot_stencil_works_for_assembly_and_repeated_imputations():
    image = torch.tensor([[[2., 0., 4.]]])
    mask = torch.tensor([[1, 0, 1]])
    weights = [((0, -1), 0.5), ((0, 1), 0.5)]
    matrix, rhs = NoisyLinearImputer.setup_sparse_system(
        mask=mask.numpy(), img=image.numpy(), neighbors_weights=iter(weights))
    np.testing.assert_array_equal(matrix.toarray(), [[-1.]])
    np.testing.assert_array_equal(rhs, [[-3.]])
    impute = NoisyLinearImputer(noise=0, weighting=iter(weights))
    for _ in range(2):
        torch.testing.assert_close(impute(image, mask), torch.tensor([[[2., 3., 4.]]]))


@pytest.mark.parametrize("weights,scale", [
    ([((0, -1), 1.), ((0, 1), 1.)], 1.),
    ([((0, -1), 0.25), ((0, -1), 0.25), ((0, 1), 0.5)], 0.5),
])
def test_coupled_pixels_use_total_weight_per_offset(weights, scale):
    image = torch.ones(1, 1, 4)
    mask = torch.tensor([[1, 0, 0, 1]])
    matrix, rhs = NoisyLinearImputer.setup_sparse_system(mask.numpy(), image.numpy(), weights)
    np.testing.assert_array_equal(matrix.toarray(), np.array([[-2, 1], [1, -2]]) * scale)
    np.testing.assert_array_equal(rhs, np.full((2, 1), -scale))
    torch.testing.assert_close(NoisyLinearImputer(0, weights)(image, mask), image)


def test_unnormalized_checkerboard_uses_only_in_bounds_weights():
    weights = [((0, -1), 1.), ((0, 1), 1.), ((-1, 0), 1.), ((1, 0), 1.)]
    image = torch.ones(1, 3, 3)
    mask = torch.tensor([[1, 0, 1], [0, 1, 0], [1, 0, 1]])
    matrix, rhs = NoisyLinearImputer.setup_sparse_system(mask.numpy(), image.numpy(), weights)
    np.testing.assert_array_equal(matrix.toarray(), -3 * np.eye(4))
    np.testing.assert_array_equal(rhs, np.full((4, 1), -3.))
    torch.testing.assert_close(NoisyLinearImputer(0, weights)(image, mask), image)


def test_custom_stencil_can_leave_only_one_component_unobserved():
    image = torch.tensor([[[1., 2., 3.], [4., 5., 8.]]])
    mask = torch.tensor([[0, 0, 0], [1, 0, 1]])
    horizontal = [((0, -1), 0.5), ((0, 1), 0.5)]
    result = NoisyLinearImputer(noise=0, weighting=horizontal)(image, mask)
    torch.testing.assert_close(result, torch.tensor([[[0., 0., 0.], [4., 6., 8.]]]))


def test_directed_stencil_follows_neighbors_towards_observations():
    image = torch.tensor([[[1., 2., 3., 4., 5.]]])
    mask = torch.tensor([[0, 0, 1, 0, 0]])
    result = NoisyLinearImputer(noise=0, weighting=[((0, 1), 1.)])(image, mask)
    torch.testing.assert_close(result, torch.tensor([[[3., 3., 3., 0., 0.]]]))


def test_signed_stencil_does_not_assume_nonnegative_inverse():
    weights = [(np.array([0, -1]), -1.), (np.array([0, 1]), 2.)]
    image = torch.tensor([[[1., 0., 0., 4.]]])
    mask = torch.tensor([[1, 0, 0, 1]])
    expected = torch.tensor([[[1., 5., 3., 4.]]])
    torch.testing.assert_close(NoisyLinearImputer(0, weights)(image, mask), expected)


def test_reverse_reachability_respects_both_bounds_of_long_offsets():
    weights = [((-1, -2), 0.5), ((0, -1), 0.5)]
    mask = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]])
    impute = NoisyLinearImputer(0, weights)
    np.testing.assert_array_equal(impute._anchored_pixels(mask.bool().numpy()),
                                  [[True, True, True, True], [False, False, True, True]])
    expected = torch.tensor([[[1., 1., 1., 1.], [0., 0., 0.5, 0.75]]])
    torch.testing.assert_close(impute(torch.ones_like(expected), mask), expected, atol=0, rtol=0)


@pytest.mark.parametrize("left,missing", [(0.1, 18), (0.125, 21)])
def test_extreme_bias_preserves_constant_boundary(left, missing):
    image = torch.ones(1, 1, missing + 1)
    mask = torch.zeros(1, missing + 1)
    mask[:, 0] = 1
    impute = NoisyLinearImputer(0, [((0, -1), left), ((0, 1), 1 - left)])
    torch.testing.assert_close(impute(image, mask), image, atol=0, rtol=0)


# At length 17, float64 LU can return a finite answer with a tiny residual
# despite a relative error of more than 10 percent.
@pytest.mark.parametrize("left,missing", [(0.1, 17), (0.1, 18), (0.125, 21)])
def test_unreliable_nonconstant_solve_warns_and_uses_zero_prior(left, missing):
    image = torch.ones(1, 2, missing + 1, dtype=torch.float64)
    image[:, 1, 0] = -2
    mask = torch.zeros(2, missing + 1)
    mask[:, 0] = 1
    impute = NoisyLinearImputer(0, [((0, -1), left), ((0, 1), 1 - left)])
    with pytest.warns(RuntimeWarning, match="ill-conditioned ROAD"):
        result = impute(image, mask)
    torch.testing.assert_close(result, image * mask)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bfloat16_least_first_preserves_distinct_small_values(seed):
    cam = torch.tensor([[0.0001, 0.0002, 0.0003, 0.0004]], dtype=torch.bfloat16)
    torch.default_generator.manual_seed(seed)
    kept = RemoveLeastRelevantFirst(50, lambda image, mask: mask)(torch.ones(1, 1, 4), cam)
    torch.testing.assert_close(kept, torch.tensor([[0., 0., 1., 1.]]))


def test_tie_breaking_supports_bfloat16_default_dtype():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        kept = RemoveMostRelevantFirst(50, lambda image, mask: mask)(torch.ones(1, 1, 4), torch.ones(1, 4))
        assert kept.dtype == torch.float32
        assert kept.sum().item() == 2
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("method", [RemoveMostRelevantFirst, RemoveLeastRelevantFirst])
@pytest.mark.parametrize("percentile,keep", [(0, 0.), (100, 1.)])
@pytest.mark.parametrize("width", [1, 4])
def test_percentile_endpoints_select_none_or_all(method, percentile, keep, width):
    cam = torch.arange(width, dtype=torch.float32).reshape(1, width)
    kept = method(percentile, lambda image, mask: mask)(torch.ones(1, 1, width), cam)
    torch.testing.assert_close(kept, torch.full_like(cam, keep))


@pytest.mark.parametrize("metric_cls,expected", [
    (ROADMostRelevantFirst, [1., 2., 2., 2.]),
    (ROADLeastRelevantFirst, [5., 5., 5., 8.]),
])
@pytest.mark.parametrize("percentile", [50, "auto"])
@pytest.mark.parametrize("return_diff", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_road_score_and_visualization(metric_cls, expected, percentile, return_diff, dtype):
    images = torch.tensor([[[[1., 2., 5., 8.]]]], dtype=dtype).repeat(2, 1, 1, 1).requires_grad_()
    cams = torch.tensor([[[0., 0., 1., 1.]]], dtype=dtype).repeat(2, 1, 1).requires_grad_()
    targets = [ClassifierOutputTarget(0), ClassifierOutputTarget(3)]
    metric = metric_cls(percentile=percentile)
    metric.perturbation.imputer.noise = 0
    scores, perturbed = metric(images, cams, targets, torch.nn.Flatten(),
                               return_visualization=True, return_diff=return_diff)
    torch.testing.assert_close(perturbed, images.new_tensor(expected).expand_as(images))
    expected_scores = np.array([expected[0], expected[-1]])
    np.testing.assert_allclose(scores, expected_scores - [1, 8] if return_diff else expected_scores, atol=1e-6)


@pytest.mark.parametrize("percentile", [0, 100, "auto"])
def test_road_empty_spatial_dimension(percentile):
    images = torch.empty(1, 1, 0, 3)
    cams = np.empty((1, 0, 3), dtype=np.float32)
    scores, perturbed = ROADMostRelevantFirst(percentile)(
        images, cams, [torch.sum], torch.nn.Flatten(), return_visualization=True)
    torch.testing.assert_close(perturbed, images)
    np.testing.assert_array_equal(scores, [0.])


def test_road_combined_averages_both_orders_including_endpoints():
    images = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2).requires_grad_()
    cams = np.tile(np.array([[0., 0.25], [0.5, 1.]], dtype=np.float32), (2, 1, 1))
    targets = [ClassifierOutputTarget(0), ClassifierOutputTarget(11)]
    args = (images, cams, targets, torch.nn.Flatten())
    percentiles = [0, 1, 50, 99, 100]
    torch.default_generator.manual_seed(1234)
    result = ROADCombined(percentiles)(*args)
    torch.default_generator.manual_seed(1234)
    least = np.mean([ROADLeastRelevantFirst(p)(*args) for p in percentiles], axis=0)
    most = np.mean([ROADMostRelevantFirst(p)(*args) for p in percentiles], axis=0)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, (least - most) / 2)
