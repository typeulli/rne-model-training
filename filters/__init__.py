"""Post-filters on an agent's fields: fit once with the solver's truth, then applied to its output.

    from filters import FilteredAgent, load_filter
    agent = FilteredAgent(build_agent(...), load_filter(Path("checkpoints/filters/<filter>.pt"), device))
    fields = agent.fields_at(times)

:mod:`filters.fourier` holds the Fourier-domain filters, ``filters/fit.py`` fits them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .fourier import KINDS, FourierFilter


def load_filter(path: Path, device: torch.device | str = "cpu") -> FourierFilter:
    """A filter written by ``filters/fit.py``."""
    return FourierFilter.from_state(torch.load(path, map_location="cpu", weights_only=True), device=device)


class FilteredAgent:
    """An agent whose ``fields_at`` passes through a post-filter; everything else is the agent's."""

    def __init__(self, agent, post: FourierFilter) -> None:
        self.agent, self.post = agent, post

    def fields_at(self, times) -> Tensor:
        times = np.asarray(times, dtype=float)
        return self.post(times, self.agent.fields_at(times))

    def __getattr__(self, name: str):
        return getattr(self.agent, name)


__all__ = ["KINDS", "FilteredAgent", "FourierFilter", "load_filter"]
