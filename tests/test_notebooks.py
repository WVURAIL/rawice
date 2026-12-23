"""The notebooks need data that is not here, so check what can be checked without it."""

import ast
import json
from pathlib import Path

import pytest

import rawice

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


def test_there_are_notebooks():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_uses_names_that_rawice_has(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    lines = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    ).splitlines()
    tree = ast.parse("\n".join(line for line in lines if not line.startswith("%")))

    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "rawice"
        for node in ast.walk(tree)
    )
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    helpers = {name for name in used if name.startswith(("check_", "inspect_", "get_"))}
    known = set(dir(rawice)) | set(dir(rawice.raw_acq)) | set(dir(rawice.analyse_maser))
    known |= set(dir(rawice.raw_acq._CheckInput)) | set(dir(rawice.raw_acq._CheckIceboard))
    assert helpers <= known
