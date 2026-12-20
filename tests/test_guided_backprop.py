import numpy as np
import pytest
import torch
import torchvision

from pytorch_grad_cam import GuidedBackpropReLUModel


def _gb_model():
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None)
    return GuidedBackpropReLUModel(model=model, device="cpu")


def test_guided_backprop_single_image_shape():
    gb_model = _gb_model()
    input_tensor = torch.randn(1, 3, 64, 64)
    gb = gb_model(input_tensor, target_category=None)
    assert gb.shape == (64, 64, 3)


def test_guided_backprop_repeated_calls_do_not_accumulate():
    gb_model = _gb_model()
    input_tensor = torch.randn(1, 3, 64, 64)

    first = gb_model(input_tensor, target_category=3)
    first_copy = first.copy()
    second = gb_model(input_tensor, target_category=3)

    assert np.allclose(first, first_copy)
    assert np.allclose(first, second)
    assert input_tensor.grad is None
    assert not input_tensor.requires_grad


def test_guided_backprop_non_leaf_input():
    gb_model = _gb_model()
    input_tensor = torch.randn(1, 3, 64, 64)
    non_leaf = input_tensor * torch.ones(1, requires_grad=True)

    gb = gb_model(non_leaf, target_category=3)
    expected = gb_model(input_tensor, target_category=3)
    assert np.allclose(gb, expected)


def test_guided_backprop_batch():
    gb_model = _gb_model()
    input_tensor = torch.randn(2, 3, 64, 64)

    gb = gb_model(input_tensor, target_category=[3, 5])
    assert gb.shape == (2, 64, 64, 3)
    for i, category in enumerate([3, 5]):
        expected = gb_model(input_tensor[i:i + 1], target_category=category)
        assert np.allclose(gb[i], expected, atol=1e-6)

    gb = gb_model(input_tensor, target_category=None)
    assert gb.shape == (2, 64, 64, 3)


@pytest.mark.parametrize("invalid_target", [False, True])
def test_guided_backprop_restores_original_relus(invalid_target):
    shared = torch.nn.ReLU()
    inplace = torch.nn.ReLU(inplace=True)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 1, 1, bias=False),
        inplace,
        torch.nn.Sequential(shared, shared),
        torch.nn.Flatten(),
        torch.nn.Linear(2, 1, bias=False),
    )
    with torch.no_grad():
        model[0].weight.fill_(1)
        model[-1].weight.copy_(torch.tensor([[1., -1.]]))

    guided = GuidedBackpropReLUModel(model)
    image = torch.ones(1, 1, 1, 2)
    calls = []
    handle = shared.register_forward_hook(lambda *args: calls.append(1))
    try:
        if invalid_target:
            with pytest.raises(IndexError):
                guided(image, target_category=1)
        else:
            # Guided backprop suppresses the negative gradient.
            result = guided(image, target_category=0)
            np.testing.assert_array_equal(result.reshape(-1), [1., 0.])

        assert model[1] is inplace
        assert model[2][0] is model[2][1] is shared
        calls.clear()
        image.requires_grad_()
        model(image).sum().backward()
        assert len(calls) == 2
        torch.testing.assert_close(image.grad, torch.tensor([[[[1., -1.]]]]))
    finally:
        handle.remove()
