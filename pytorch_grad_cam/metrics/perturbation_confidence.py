import torch
from typing import List, Callable

import numpy as np
import cv2


class PerturbationConfidenceMetric:
    def __init__(self, perturbation):
        self.perturbation = perturbation

    def __call__(self, input_tensor: torch.Tensor,
                 cams: np.ndarray,
                 targets: List[Callable],
                 model: torch.nn.Module,
                 return_visualization=False,
                 return_diff=True):

        def get_scores(tensors):
            with torch.no_grad():
                outputs = model(tensors)
                # NumPy cannot represent bfloat16. Scores are returned as float32.
                return np.float32([target(output).detach().float().cpu().numpy()
                                   for target, output in zip(targets, outputs)])

        if return_diff:
            scores = get_scores(input_tensor)

        batch_size = input_tensor.size(0)
        perturbated_tensors = []
        for i in range(batch_size):
            cam = torch.as_tensor(cams[i], device="cpu")
            tensor = self.perturbation(input_tensor[i, ...].cpu(),
                                       cam)
            tensor = tensor.to(input_tensor.device)
            perturbated_tensors.append(tensor.unsqueeze(0))
        perturbated_tensors = torch.cat(perturbated_tensors)

        scores_after_imputation = get_scores(perturbated_tensors)

        if return_diff:
            result = scores_after_imputation - scores
        else:
            result = scores_after_imputation

        if return_visualization:
            return result, perturbated_tensors
        else:
            return result


class RemoveMostRelevantFirst:
    def __init__(self, percentile, imputer):
        self.percentile = percentile
        self.imputer = imputer

    def __call__(self, input_tensor, mask):
        imputer = self.imputer
        if not mask.numel():
            return imputer(input_tensor, mask)
        # A strict rank threshold would still remove the maximum at 100.
        if self.percentile == 100:
            return imputer(input_tensor, torch.ones_like(mask, dtype=torch.float32))
        values = mask.detach().cpu()
        if values.dtype == torch.bfloat16:
            values = values.float()
        if self.percentile != 'auto':
            # Threshold the pixel ranks instead of the raw values, so that the
            # requested fraction of pixels is removed even when the CAM has many
            # equal values (e.g. the zeros left by the ReLU). Ties are broken at
            # random, as in the reference ROAD implementation.
            values = values.numpy().ravel()
            tie_breaker = torch.rand(values.shape[0], device="cpu", dtype=torch.float32).numpy()
            ranks = np.empty(values.shape[0])
            ranks[np.lexsort((tie_breaker, values))] = np.arange(values.shape[0])
            ranks = ranks.reshape(mask.shape)
            threshold = np.percentile(ranks, self.percentile)
            binary_mask = np.float32(ranks < threshold)
        else:
            _, binary_mask = cv2.threshold(
                np.uint8((values * 255).numpy()), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            binary_mask = np.float32(binary_mask)

        binary_mask = torch.from_numpy(binary_mask)
        binary_mask = binary_mask.to(mask.device)
        return imputer(input_tensor, binary_mask)


class RemoveLeastRelevantFirst(RemoveMostRelevantFirst):
    def __init__(self, percentile, imputer):
        super(RemoveLeastRelevantFirst, self).__init__(percentile, imputer)

    def __call__(self, input_tensor, mask):
        # Inverting small CAM values in low precision can turn distinct ranks into ties.
        if mask.dtype in (torch.float16, torch.bfloat16):
            mask = mask.float()
        return super(RemoveLeastRelevantFirst, self).__call__(
            input_tensor, 1 - mask)


class AveragerAcrossThresholds:
    def __init__(
        self,
        imputer,
        percentiles=[
            10,
            20,
            30,
            40,
            50,
            60,
            70,
            80,
            90]):
        self.imputer = imputer
        self.percentiles = percentiles

    def __call__(self,
                 input_tensor: torch.Tensor,
                 cams: np.ndarray,
                 targets: List[Callable],
                 model: torch.nn.Module):
        scores = []
        for percentile in self.percentiles:
            imputer = self.imputer(percentile)
            scores.append(imputer(input_tensor, cams, targets, model))
        return np.mean(np.float32(scores), axis=0)
