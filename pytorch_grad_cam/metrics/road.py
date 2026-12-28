# A Consistent and Efficient Evaluation Strategy for Attribution Methods
# https://arxiv.org/abs/2202.00449
# Taken from https://raw.githubusercontent.com/tleemann/road_evaluation/main/imputations.py
# MIT License

# Copyright (c) 2022 Tobias Leemann

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import warnings
from collections import deque
from typing import Callable, Iterable, List, Tuple

import numpy as np
import torch
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from pytorch_grad_cam.metrics.perturbation_confidence import PerturbationConfidenceMetric, \
    AveragerAcrossThresholds, \
    RemoveMostRelevantFirst, \
    RemoveLeastRelevantFirst

# The weights of the surrounding pixels
neighbors_weights = [((1, 1), 1 / 12),
                     ((0, 1), 1 / 6),
                     ((-1, 1), 1 / 12),
                     ((1, -1), 1 / 12),
                     ((0, -1), 1 / 6),
                     ((-1, -1), 1 / 12),
                     ((1, 0), 1 / 6),
                     ((-1, 0), 1 / 6)]
_DEFAULT_STENCIL = tuple(neighbors_weights)


class NoisyLinearImputer:
    def __init__(self,
                 noise: float = 0.01,
                 weighting: Iterable[Tuple[Tuple[int, int], float]] = neighbors_weights):
        """
                Noisy linear imputation.
                noise: magnitude of noise to add (absolute, set to 0 for no noise)
                weighting: Weights of the neighboring pixels in the computation.
                Iterable of ((dy, dx), weight) pairs. Weights need not sum to one.
        """
        self.noise = noise
        self.weighting = list(self._stencil(weighting).items())

    @staticmethod
    def _check_shape(mask, img):
        if len(mask.shape) != 2 or len(img.shape) != 3 or mask.shape != img.shape[-2:]:
            raise ValueError("Expected a (H, W) mask and a (C, H, W) image with matching spatial dimensions")

    @staticmethod
    def _stencil(neighbors_weights):
        """Combine parallel edges. Self edges cancel out of the Laplacian."""
        weights = {}
        for (dy, dx), weight in neighbors_weights:
            if (dy or dx) and weight:
                weights[dy, dx] = weights.get((dy, dx), 0.) + weight
        return {offset: w for offset, w in weights.items() if w}

    @staticmethod
    def add_offset_to_indices(indices, offset, mask_shape):
        """ Add the corresponding offset to the indices.
    Return new indices plus a valid bit-vector. """
        cord1 = indices % mask_shape[1]
        cord0 = indices // mask_shape[1]
        cord0 += offset[0]
        cord1 += offset[1]
        valid = ((cord0 < 0) | (cord1 < 0) |
                 (cord0 >= mask_shape[0]) |
                 (cord1 >= mask_shape[1]))
        return ~valid, indices + offset[0] * mask_shape[1] + offset[1]

    @staticmethod
    def setup_sparse_system(mask, img, neighbors_weights):
        """Build the CSC system for a binary (H, W) mask and a (C, H, W) image.

        The N zero pixels are numbered in row-major order. Return A of shape
        (N, N) and b of shape (N, C), with one right-hand side per channel.
        Use A.tolil() if mutable row lists are needed.
        """
        NoisyLinearImputer._check_shape(mask, img)
        neighbors_weights = list(neighbors_weights)
        height, width = mask.shape
        missing = np.flatnonzero(mask == 0)
        n = missing.size
        channels = img.shape[0]
        if not n:
            return csc_matrix((0, 0)), np.empty((0, channels))

        weights = NoisyLinearImputer._stencil(neighbors_weights)
        standard = tuple(weights.items()) == _DEFAULT_STENCIL
        if standard:
            # Keep the original summation order for bitwise compatibility:
            # start with the stencil total and remove out-of-bounds weights.
            diagonal = np.full(n, -sum(weights.values()))
        else:
            # Accumulate in bounds directly to avoid cancellation at borders.
            weights = {(dy, dx): w for (dy, dx), w in weights.items()
                       if abs(dy) < height and abs(dx) < width}
            diagonal = np.zeros(n)

        # Encode known pixels by their positive image index and unknowns by
        # their negative equation index (both one-based). Zero is the border.
        slots = {offset: i for i, offset in enumerate(sorted([*weights, (0, 0)]))}
        pad_y = max(abs(dy) for dy, _ in slots)
        pad_x = max(abs(dx) for _, dx in slots)
        ids = np.arange(1, mask.size + 1, dtype=np.int32)
        equations = np.arange(n, dtype=np.int32)
        ids[missing] = -equations - 1
        padded = np.pad(ids.reshape(mask.shape), ((pad_y, pad_y), (pad_x, pad_x)))
        stride = padded.shape[1]
        y, x = np.divmod(missing, width)
        centers = (y + pad_y) * stride + x + pad_x

        values = np.zeros((channels, mask.size + 1), dtype=img.dtype)
        values[:, 1:] = img.reshape(channels, -1)
        b = np.zeros((channels, n))
        # Rows of this table are sorted neighbor lists, one per equation.
        # For a symmetric stencil they are also the columns of the system.
        indices = np.zeros((n, len(slots)), dtype=np.int32)
        for (dy, dx), weight in weights.items():
            neighbor = padded.ravel()[centers + (dy * stride + dx)]
            indices[:, slots[dy, dx]] = neighbor
            if standard:
                np.add(diagonal, weight, where=neighbor == 0, out=diagonal)
            else:
                np.subtract(diagonal, weight, where=neighbor != 0, out=diagonal)
            # Clipping maps missing and out-of-bounds neighbors to zero.
            known = np.maximum(neighbor, 0, dtype=np.intp)
            for channel, rhs in zip(values, b):
                rhs -= weight * channel[known]

        # Only negative IDs are variables. Give unused slots zero weight
        # and a valid placeholder index, then compact them in one CSC pass.
        data = (indices < 0) * np.array([weights.get(key, 0.) for key in slots], dtype=float)
        data[:, slots[0, 0]] = diagonal
        indices[:, slots[0, 0]] = -equations - 1
        np.minimum(indices, -1, out=indices)
        np.subtract(-1, indices, out=indices)
        indptr = np.arange(0, indices.size + 1, len(slots), dtype=np.int32)
        matrix = csc_matrix((data.ravel(), indices.ravel(), indptr), shape=(n, n))
        matrix.eliminate_zeros()
        if any(weights.get((-dy, -dx)) != w for (dy, dx), w in weights.items()):
            matrix = matrix.T.tocsc()
        return matrix, b.T

    def _anchored_pixels(self, known):
        """Find pixels that can reach an observation under a custom stencil."""
        height, width = known.shape
        anchored = known.copy()
        queue = deque(np.argwhere(known).tolist())
        while queue:
            y, x = queue.popleft()
            # A pixel p depends on p + offset, so visit its predecessors.
            for (dy, dx), _ in self.weighting:
                row, col = y - dy, x - dx
                if 0 <= row < height and 0 <= col < width and not anchored[row, col]:
                    anchored[row, col] = True
                    queue.append((row, col))
        return anchored

    @staticmethod
    def _solve(matrix, rhs, check_condition=False):
        """Use the zero prior, with a warning, if the solve is unreliable."""
        # For nonnegative stencils, B = diag(A)^-1 A = I - P has a
        # nonnegative inverse. Solving B t = 1 alongside the image gives
        # ||B^-1||_inf = max(t), even when a tiny residual hides large error.
        system_rhs = np.column_stack((rhs, matrix.diagonal())) if check_condition else rhs
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                result = spsolve(matrix, system_rhs).reshape(system_rhs.shape)
            except MatrixRankWarning:
                result = None
        if result is not None and np.isfinite(result).all():
            if not check_condition:
                return result
            steps = result[:, -1]
            # ||B||_inf <= 2. Reject nonpositive estimates or a potential
            # loss of percent-level accuracy from float64 roundoff.
            if steps.min() > 0 and 2 * np.finfo(float).eps * steps.max() < 0.01:
                return result[:, :-1]
        warnings.warn("Singular or ill-conditioned ROAD system, using the zero prior",
                      RuntimeWarning, stacklevel=3)
        return np.zeros_like(rhs)

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        """Impute a (C, H, W) image without modifying it. Mask values > 0.5 are known.

        Unreachable pixels use a zero prior before noise. A singular or non-finite
        solve also falls back to this prior with a warning. For nonnegative custom
        weights we additionally check for severe ill-conditioning.
        """
        self._check_shape(mask, img)
        known = (mask.detach() > 0.5).cpu().numpy()
        missing = np.flatnonzero(~known)
        if not missing.size:
            return img.clone()
        if missing.size == known.size:
            # With no boundary values the Laplacian has a constant nullspace.
            return self.noise * torch.randn_like(img) if self.noise else torch.zeros_like(img)

        image = img.detach().cpu()
        if image.dtype in (torch.float16, torch.bfloat16):
            image = image.float()
        image = image.numpy()
        matrix, rhs = self.setup_sparse_system(known, image, self.weighting)
        # The standard stencil connects the whole rectangular grid, including
        # one-pixel strips. Custom stencils can leave components unobserved.
        if tuple(self.weighting) == _DEFAULT_STENCIL:
            solution = self._solve(matrix, rhs)
        else:
            anchored = self._anchored_pixels(known).ravel()[missing]
            solution = np.zeros_like(rhs)
            observed = image[:, known]
            if anchored.all() and np.all(observed == observed[:, :1]):
                # The unique extension of constant boundary data is constant,
                # even for strongly biased walks where LU loses all precision.
                solution[:] = observed[:, 0]
            elif anchored.any():
                submatrix = matrix[:, anchored][anchored, :]
                nonnegative = all(w >= 0 for _, w in self.weighting)
                solution[anchored] = self._solve(submatrix, rhs[anchored], check_condition=nonnegative)

        values = torch.from_numpy(solution).to(img).t()
        if self.noise:
            values = values + self.noise * torch.randn_like(values)
        result = img.reshape(img.shape[0], -1).clone()
        result[:, torch.from_numpy(missing).to(img.device)] = values
        return result.reshape_as(img)


class ROADMostRelevantFirst(PerturbationConfidenceMetric):
    def __init__(self, percentile=80):
        super(ROADMostRelevantFirst, self).__init__(
            RemoveMostRelevantFirst(percentile, NoisyLinearImputer()))


class ROADLeastRelevantFirst(PerturbationConfidenceMetric):
    def __init__(self, percentile=20):
        super(ROADLeastRelevantFirst, self).__init__(
            RemoveLeastRelevantFirst(percentile, NoisyLinearImputer()))


class ROADMostRelevantFirstAverage(AveragerAcrossThresholds):
    def __init__(self, percentiles=[10, 20, 30, 40, 50, 60, 70, 80, 90]):
        super(ROADMostRelevantFirstAverage, self).__init__(
            ROADMostRelevantFirst, percentiles)


class ROADLeastRelevantFirstAverage(AveragerAcrossThresholds):
    def __init__(self, percentiles=[10, 20, 30, 40, 50, 60, 70, 80, 90]):
        super(ROADLeastRelevantFirstAverage, self).__init__(
            ROADLeastRelevantFirst, percentiles)


class ROADCombined:
    def __init__(self, percentiles=[10, 20, 30, 40, 50, 60, 70, 80, 90]):
        self.percentiles = percentiles
        self.morf_averager = ROADMostRelevantFirstAverage(percentiles)
        self.lerf_averager = ROADLeastRelevantFirstAverage(percentiles)

    def __call__(self,
                 input_tensor: torch.Tensor,
                 cams: np.ndarray,
                 targets: List[Callable],
                 model: torch.nn.Module):

        scores_lerf = self.lerf_averager(input_tensor, cams, targets, model)
        scores_morf = self.morf_averager(input_tensor, cams, targets, model)
        return (scores_lerf - scores_morf) / 2
