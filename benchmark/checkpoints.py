"""Load the released model weights (the ``.pt`` files; TSS-LCD has its own format, see ``benchmark/tsslcd.py``).

    from benchmark.checkpoints import load_checkpoint
    model, checkpoint = load_checkpoint("checkpoints/15min/600_800/2d-direct/revin-mlp/1h/seed-42.pt")

The model takes normalized inputs shaped (batch, lookback, bins), with one bin for the 1D models, or (batch, lookback, bins, height, width) for the 4D models. Normalize
with ``checkpoint["normalization"]``. OFA, Time-LLM, MOMENT, and TimeRAN need the packages in ``requirements/``, and download their public
backbone from Hugging Face. For TimeRAN, also pass the path of the authors' ``TimeRAN_small.pth``.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from benchmark.model_factory import build_model


class _ClosenessOnly(nn.Module):
    """STS-PredNet with the calling convention of the other map models."""

    def __init__(self, network: nn.Module, lookback: int) -> None:
        super().__init__()
        self.network, self.lookback = network, lookback

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(closeness_seq=x[:, -self.lookback:]).unsqueeze(1)


def load_checkpoint(path: str | Path, *, timeran_weights: str | Path | None = None,
                    device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from the checkpoint's own configuration; returns (model in eval mode, checkpoint dictionary)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    name, config = checkpoint["model_name"], copy.deepcopy(checkpoint["config"])
    bins = len(checkpoint["frequencies_mhz"])
    grid = config.get("data", {}).get("map", {}).get("grid")
    if grid:                                                                    # 4D: a map
        height, width = int(grid["height"]), int(grid["width"])
        shape = (1, height, width, bins)
    elif checkpoint["normalization"]["mean_dbm"].ndim == 2:                     # 1D: one bin at a time
        shape = (1, 1)
    else:                                                                       # 2D: the whole band
        shape = (1, bins)

    if name == "stsprednet":
        from benchmark.stsprednet.network import STSPredNet
        from benchmark.stsprednet.train import build_map_model_config

        model_config = build_map_model_config(config, bins, height, width)
        branches = model_config["branches"]
        network = STSPredNet(model_config)
        network.load_state_dict(checkpoint["model_state_dict"], strict=True)
        only_closeness = not (branches["use_period"] or branches["use_trend"])
        model = _ClosenessOnly(network, int(branches["lc"])) if only_closeness else network
        return model.to(device).eval(), checkpoint

    section = config[name]["model"]
    if section.get("backbone_init") == "timeran":
        if timeran_weights is None:
            raise ValueError("this checkpoint needs timeran_weights, the path of the TimeRAN authors' TimeRAN_small.pth")
        section["timeran_checkpoint_path"] = str(timeran_weights)
    model = build_model(name, config, np.empty(shape, dtype=np.float32))
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    missing = set(result.missing_keys) - set(checkpoint["omitted_tensors"])     # omitted tensors come from the public backbone
    if missing or result.unexpected_keys:
        raise ValueError(f"{path}: missing {sorted(missing)[:3]}, unexpected {result.unexpected_keys[:3]}")
    return model.to(device).eval(), checkpoint
