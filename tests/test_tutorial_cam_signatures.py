"""Regression test: tutorial CAM calls must match current BaseCAM signatures.

Verifies that code cells and fenced Python snippets in ``tutorials/*.ipynb``
do not pass removed keyword arguments such as ``use_cuda`` to CAM classes
(jacobgil/pytorch-grad-cam#491).
"""
import ast
import inspect
import json
import re
from pathlib import Path

import numpy as np
import torch

import pytorch_grad_cam as pgc
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

REPO_ROOT = Path(__file__).resolve().parent.parent
TUTORIALS_DIR = REPO_ROOT / "tutorials"
FENCED_PYTHON_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)

CAM_CLASSES = {
    name: getattr(pgc, name)
    for name in dir(pgc)
    if isinstance(getattr(pgc, name), type) and issubclass(getattr(pgc, name), BaseCAM)
}


def _extract_python_snippets(notebook_path: Path):
    """Yield (location_label, source_code, is_code_cell) tuples from a notebook."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb.get("cells", [])):
        raw_source = "".join(cell.get("source", []))
        cell_type = cell.get("cell_type")
        if cell_type == "code":
            lines = [
                line for line in raw_source.splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            yield f"{notebook_path.name} cell {idx}", "\n".join(lines), True
        elif cell_type == "markdown":
            for match_idx, match in enumerate(FENCED_PYTHON_RE.finditer(raw_source)):
                yield (
                    f"{notebook_path.name} cell {idx} block {match_idx}",
                    match.group(1).expandtabs(4),
                    False,
                )


def _check_cam_call(node: ast.Call, location: str) -> None:
    """Validate that an AST Call to a CAM class binds to its __init__ signature."""
    if not isinstance(node.func, ast.Name) or node.func.id not in CAM_CLASSES:
        return
    cls = CAM_CLASSES[node.func.id]
    sig = inspect.signature(cls.__init__)
    pos_args = [object() for arg in node.args if not isinstance(arg, ast.Starred)]
    kw_args = {
        kw.arg: object()
        for kw in node.keywords
        if kw.arg is not None
    }
    has_starred = any(isinstance(arg, ast.Starred) for arg in node.args) or any(
        kw.arg is None for kw in node.keywords
    )
    try:
        if has_starred:
            sig.bind_partial(None, *pos_args, **kw_args)
        else:
            sig.bind(None, *pos_args, **kw_args)
    except TypeError as exc:
        raise AssertionError(
            f"{location}: invalid {cls.__name__} constructor call: {exc}"
        ) from exc


def test_tutorial_notebooks_cam_constructor_signatures():
    notebooks = sorted(TUTORIALS_DIR.glob("*.ipynb"))
    assert notebooks, f"No tutorial notebooks found in {TUTORIALS_DIR}"

    checked_calls = 0
    for notebook_path in notebooks:
        for location, snippet, is_code_cell in _extract_python_snippets(notebook_path):
            if not snippet.strip():
                continue
            try:
                tree = ast.parse(snippet, filename=location)
            except SyntaxError:
                if is_code_cell:
                    raise
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in CAM_CLASSES:
                        _check_cam_call(node, location)
                        checked_calls += 1

    assert checked_calls > 0


def test_tutorial_markdown_cam_constructor_signatures():
    markdown_files = sorted(TUTORIALS_DIR.glob("*.md"))
    checked_calls = 0
    for md_path in markdown_files:
        text = md_path.read_text(encoding="utf-8")
        for match_idx, match in enumerate(FENCED_PYTHON_RE.finditer(text)):
            snippet = match.group(1).expandtabs(4)
            location = f"{md_path.name} block {match_idx}"
            try:
                tree = ast.parse(snippet, filename=location)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in CAM_CLASSES:
                        _check_cam_call(node, location)
                        checked_calls += 1

    assert checked_calls > 0


def test_semantic_segmentation_gradcam_without_use_cuda():
    class _SegModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 2, kernel_size=3, padding=1)

        def forward(self, x):
            return {"out": self.conv(x)}

    class _SegmentationModelOutputWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model(x)["out"]

    wrapped = _SegmentationModelOutputWrapper(_SegModel()).eval()
    input_tensor = torch.randn(1, 3, 16, 16)
    mask = np.ones((16, 16), dtype=np.float32)
    targets = [SemanticSegmentationTarget(1, mask)]
    with GradCAM(model=wrapped, target_layers=[wrapped.model.conv]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    assert grayscale_cam.shape == (16, 16)
    assert np.isfinite(grayscale_cam).all()
