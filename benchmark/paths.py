"""Where the code finds the repository and keeps large downloads.

``SPECTRUM_WORK_DIR`` holds pretrained models and separately installed libraries. It defaults to ``work/`` in the repository. On a
cluster, the repository must be at the same path on each node.
"""
import os
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
WORK_DIR = os.environ.get("SPECTRUM_WORK_DIR", os.path.join(REPO_ROOT, "work"))
