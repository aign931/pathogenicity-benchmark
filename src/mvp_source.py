"""Load the study's external MVP dependency from a local, pinned source file."""

import ast
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from types import ModuleType


# ShenLab/missense, code/models.py, as recorded in the original checkout.
REVISION = "0dda09cf841374e6a1fdff7c1c170daf95ebaeaa"
SOURCE_SHA256 = "acc6294a981ba0cc821f3c6b9377f22c94c4626f5c60409e88c2c85afa30c7b4"


@lru_cache(maxsize=1)
def load_mvp():
    """Return the upstream class with Python 3 and Keras 2 compatibility."""
    source = os.environ.get("PB_MVP_SOURCE")
    if not source or not Path(source).expanduser().is_file():
        raise FileNotFoundError(
            "Set PB_MVP_SOURCE to code/models.py from ShenLab/missense at "
            + REVISION + ". See REPRODUCIBILITY.md."
        )
    path = Path(source).expanduser().resolve()
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected MVP source. Obtain the unmodified file at " + REVISION)

    # The archived environment is Python 3.7. Only convert Python 2 print syntax.
    from lib2to3.refactor import RefactoringTool
    converter = RefactoringTool(["lib2to3.fixes.fix_print"])
    converted = str(converter.refactor_string(raw.decode("utf-8") + "\n", str(path)))
    tree = ast.parse(converted, filename=str(path))
    # The optional display helpers are unnecessary for training and inference.
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module == "IPython.display")]
    # The pinned implementation uses a single sum-mode Keras 1 merge.
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "merge"]
    if len(calls) != 1 or len(calls[0].keywords) != 1:
        raise ValueError("Unexpected MVP merge operation")
    mode = calls[0].keywords[0]
    if mode.arg != "mode" or ast.literal_eval(mode.value) != "sum":
        raise ValueError("Expected sum-mode residual addition")
    calls[0].func.id = "_residual_add"
    calls[0].keywords = []
    from keras.layers import add
    module = ModuleType("study_mvp_external")
    module.__file__ = str(path)
    module._residual_add = add
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module.CNN_Model
