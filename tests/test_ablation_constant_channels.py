import numpy as np

from pytorch_grad_cam.ablation_layer import AblationLayer


def test_constant_activations_do_not_outrank_signal():
    layer = AblationLayer()
    activations = np.zeros((3, 2, 2), dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        assert not layer.objectiveness_mask_from_svd(activations).any()
        activations[1, 0, 0] = 1
        indices = layer.activations_to_be_ablated(activations, 0.5)
    assert indices[0] == 1
