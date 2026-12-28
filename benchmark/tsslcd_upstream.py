"""The TSS-LCD authors' model code, imported from the ``third_party/TSS-LCD`` submodule.

The submodule needs our small patch, which makes the number of receivers a parameter; see ``third_party/tss-lcd-patch/README.md``.
"""
import inspect
import sys
from pathlib import Path

_FOLDER = Path(__file__).resolve().parents[1] / "third_party" / "TSS-LCD"
_HELP = "see third_party/tss-lcd-patch/README.md"
if not (_FOLDER / "Context2CondNew.py").exists():
    raise ImportError(f"{_FOLDER} is empty: run `git submodule update --init` ({_HELP})")
if str(_FOLDER) not in sys.path:
    sys.path.insert(0, str(_FOLDER))

from Context2CondNew import ContextTransformerAE  # noqa: E402
from F2Cnet import FutureAutoencoder  # noqa: E402
from NoiseNet import DiffusionModel, inference  # noqa: E402

if "n_locations" not in inspect.signature(ContextTransformerAE.__init__).parameters:
    raise ImportError(f"n_locations.patch is not applied to {_FOLDER} ({_HELP})")

__all__ = ["ContextTransformerAE", "FutureAutoencoder", "DiffusionModel", "inference"]
