from typing import Callable, List, Optional, Tuple
import warnings

from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import numpy as np

_ABSENT_SECOND_ORDER_WARNING = (
    "ShapleyCAM second-order term is absent, so these weights match Grad-CAM. "
    "That happens when the score is piecewise-linear in the hooked activations: "
    "ReLU or LeakyReLU still sits after the target layer, or the activation is "
    "already inside the hooked block and only a linear head remains. A smooth "
    "activation such as tanh or SiLU changes the weights only when it sits "
    "after the target layer."
)

"""
Weights the activation maps using the gradient and Hessian-Vector product.
This method (https://arxiv.org/abs/2501.06261) reinterpret CAM methods (include GradCAM, HiResCAM and the original CAM) from a Shapley value perspective.
"""
class ShapleyCAM(BaseCAM):
    def __init__(self, model, target_layers,
                 reshape_transform=None):
        super(
            ShapleyCAM,
            self).__init__(
            model = model,
            target_layers = target_layers,
            reshape_transform = reshape_transform,
            compute_input_gradient = True,
            uses_gradients = True,
            detach = False)

    def get_cam_weights(self,
                        input_tensor,
                        target_layer,
                        target_category,
                        activations,
                        grads):
        
        hvp = torch.autograd.grad(
            outputs=grads,
            inputs=activations,
            grad_outputs=activations,
            retain_graph=False,
            allow_unused=True
        )[0]
        # print(torch.max(hvp[0]).item())  # check if hvp is not all zeros
        if hvp is None:
            hvp = torch.tensor(0).to(self.device)
        else:
            if self.activations_and_grads.reshape_transform is not None:
                hvp = self.activations_and_grads.reshape_transform(hvp)

        # None and an all-zero tensor are the same user-visible failure.
        # Checking only hvp.abs().max() misses the None case and raises.
        if torch.count_nonzero(hvp) == 0:
            warnings.warn(_ABSENT_SECOND_ORDER_WARNING, UserWarning, stacklevel=2)

        if self.activations_and_grads.reshape_transform is not None:
            activations = self.activations_and_grads.reshape_transform(activations)
            grads = self.activations_and_grads.reshape_transform(grads)

        weight = (grads  - 0.5 * hvp).detach().cpu().numpy()
        # 1D signal
        if len(activations.shape) == 3:
            weight = np.mean(weight, axis=2)
            return weight
        # 2D image
        elif len(activations.shape) == 4:
            weight = np.mean(weight, axis=(2, 3))
            return weight
        # 3D image
        elif len(activations.shape) == 5:
            weight = np.mean(weight, axis=(2, 3, 4))
            return weight
        else:
            raise ValueError("Invalid grads shape."
                             "Shape of grads should be 3 (1D signal), 4 (2D image) or 5 (3D image).")
