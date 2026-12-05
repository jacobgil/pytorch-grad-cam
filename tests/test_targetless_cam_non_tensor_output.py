import pytest
import torch
import torch.nn as nn

from pytorch_grad_cam import EigenCAM, FEM, GradCAM, KPCA_CAM


class MultiOutputCNN(nn.Module):
    def __init__(self, output_kind: str):
        super().__init__()
        self.output_kind = output_kind
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 5)

    def forward(self, x):
        feat = torch.relu(self.conv(x))
        logits = self.fc(self.pool(feat).flatten(1))
        if self.output_kind == "list":
            return [logits, feat]
        if self.output_kind == "tuple":
            return (logits, feat)
        if self.output_kind == "dict":
            return {"out": logits, "feat": feat}
        return logits


@pytest.mark.parametrize("cam_cls", [EigenCAM, FEM, KPCA_CAM])
@pytest.mark.parametrize("output_kind", ["list", "tuple", "dict"])
def test_targetless_cam_accepts_non_tensor_model_outputs(cam_cls, output_kind):
    model = MultiOutputCNN(output_kind).eval()
    x = torch.randn(2, 3, 8, 8)
    with cam_cls(model=model, target_layers=[model.conv]) as cam:
        out_default = cam(x)
        out_none = cam(x, targets=None)
    assert out_default.shape == (2, 8, 8)
    assert out_none.shape == (2, 8, 8)


def test_eigencam_aug_smooth_accepts_list_output():
    model = MultiOutputCNN("list").eval()
    x = torch.randn(1, 3, 8, 8)
    with EigenCAM(model=model, target_layers=[model.conv]) as cam:
        out = cam(x, aug_smooth=True)
    assert out.shape == (1, 8, 8)


@pytest.mark.parametrize("output_kind", ["list", "tuple"])
def test_gradcam_without_targets_raises_type_error_on_non_tensor(output_kind):
    model = MultiOutputCNN(output_kind).eval()
    x = torch.randn(1, 3, 8, 8)
    with GradCAM(model=model, target_layers=[model.conv]) as cam:
        with pytest.raises(TypeError, match="torch.Tensor"):
            cam(x, targets=None)


def test_gradcam_defaults_targets_to_none():
    model = MultiOutputCNN("tensor").eval()
    x = torch.randn(1, 3, 8, 8)
    with GradCAM(model=model, target_layers=[model.conv]) as cam:
        out = cam(x)
    assert out.shape == (1, 8, 8)
