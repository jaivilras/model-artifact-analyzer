"""User-defined classes, as found in real projects.

A model that pickles one of these is benign, but no scanner can know that from
the file: loading it imports and runs this module. They exist to measure what
each tool says about classes it has never seen.
"""

from __future__ import annotations

from typing import Any

import torch
from sklearn.base import BaseEstimator, TransformerMixin


class TinyNet(torch.nn.Module):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(12, 8), torch.nn.ReLU())
        self.head = torch.nn.Linear(8, 2)

    def forward(self, x: Any) -> Any:
        return self.head(self.body(x))


class ClipTransformer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    def __init__(self, low: float = -3.0, high: float = 3.0) -> None:
        self.low = low
        self.high = high

    def fit(self, x: Any, y: Any = None) -> ClipTransformer:
        return self

    def transform(self, x: Any) -> Any:
        return x.clip(self.low, self.high)
