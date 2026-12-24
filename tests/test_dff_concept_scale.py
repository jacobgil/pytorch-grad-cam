import numpy as np
import pytest
import torch

from pytorch_grad_cam import DeepFeatureFactorization
from pytorch_grad_cam.feature_factorization.deep_feature_factorization import dff


@pytest.mark.parametrize("activation_scale", [0.1, 1.0, 10.0])
def test_dff_concepts_are_activations_the_classifier_can_score(activation_scale):
    # Two parts of the image, each with its own feature vector, on a negative background.
    features = activation_scale * torch.tensor([[6.0, 1.0, 0.0, 3.0],
                                                [0.0, 2.0, 5.0, 1.0]])
    model = torch.nn.Conv2d(2, 4, kernel_size=1)
    model.weight.data = features.t()[:, :, None, None].clone()
    model.bias.data.fill_(-activation_scale)
    features = features - activation_scale
    classifier = torch.nn.Linear(4, 3)
    classifier.weight.data = torch.eye(3, 4) / activation_scale
    classifier.bias.data.zero_()

    parts = torch.zeros(1, 2, 8, 12)
    parts[0, 0, 1:4, 1:5] = 1
    parts[0, 1, 5:7, 6:11] = 1

    factorization = DeepFeatureFactorization(model, model, computation_on_concepts=classifier)
    concepts, explanations, scores = factorization(parts, n_components=2)

    # The parts do not overlap, so every concept has to be the feature vector of
    # its part, with the same score.
    order = np.argsort([heatmap[2, 2] for heatmap in explanations[0]])[::-1]
    np.testing.assert_allclose(concepts[:, order].T, features.numpy(),
                               atol=0.02 * activation_scale)
    np.testing.assert_allclose(scores[order], classifier(features).detach().numpy(), atol=0.02)


def test_dff_heatmaps_have_a_maximum_of_one():
    activations = np.random.RandomState(0).rand(2, 4, 5, 6)
    concepts, explanations = dff(activations, n_components=3)
    np.testing.assert_allclose(explanations.max(axis=(0, 2, 3)), 1)


def test_dff_without_any_activation():
    concepts, explanations = dff(np.zeros((1, 4, 5, 6)), n_components=3)
    assert np.isfinite(concepts).all()
    assert np.isfinite(explanations).all()
