import pytest
import torch
import torchvision

from pytorch_grad_cam import GradCAM, ShapleyCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


@pytest.mark.parametrize("cam_method", [ShapleyCAM, GradCAM])
def test_with_block_releases_hooks_when_gradients_are_views(cam_method):
    # The gradient of layer4[-1] flows back through the global average pool,
    # so ShapleyCAM (detach=False) stores it as an expanded view.
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None).eval()
    target_layer = model.layer4[-1]

    with cam_method(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=torch.randn(2, 3, 64, 64),
                            targets=[ClassifierOutputTarget(1),
                                     ClassifierOutputTarget(2)])

    assert grayscale_cam.shape == (2, 64, 64)
    assert len(target_layer._forward_hooks) == 0
    assert cam.activations_and_grads.activations == []
    assert cam.activations_and_grads.gradients == []


def test_release_removes_hooks_without_a_with_block():
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None).eval()
    target_layer = model.layer4[-1]

    cam = ShapleyCAM(model=model, target_layers=[target_layer])
    cam(input_tensor=torch.randn(1, 3, 64, 64),
        targets=[ClassifierOutputTarget(1)])
    cam.activations_and_grads.release()

    assert len(target_layer._forward_hooks) == 0
