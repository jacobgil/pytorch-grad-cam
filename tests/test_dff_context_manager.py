import torch

from pytorch_grad_cam import DeepFeatureFactorization


def test_dff_works_as_a_context_manager():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.ReLU(),
    )
    target_layer = model[1]

    with DeepFeatureFactorization(model=model, target_layer=target_layer) as dff:
        concepts, explanations = dff(torch.rand(1, 3, 8, 8), n_components=2)
        assert len(target_layer._forward_hooks) > 0

    assert concepts.shape == (4, 2)
    assert explanations[0].shape == (2, 8, 8)
    # Leaving the block removes the hooks from the model.
    assert len(target_layer._forward_hooks) == 0
