"""Time-based validation (rolling-origin backtest).

NEVER split time series randomly. A random split lets the model "see the
future" (train on June, test on May) and gives fake, too-good scores.

Instead we pretend we stood at a past date (the cut-off), trained on
everything before it, and forecast the next 4 weeks. We repeat this for
3 cut-offs, each 4 weeks apart:

  weeks:  |============ train ============|-- test --|
  fold 1: |=========================|test|
  fold 2: |=============================|test|
  fold 3: |=================================|test|   <- most recent
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Fold:
    number: int
    cutoff: int          # last week_idx we are allowed to see
    test_start: int
    test_end: int


def make_folds(last_hist_week: int, n_folds: int, horizon: int, step: int) -> list[Fold]:
    folds = []
    for i in range(n_folds):
        cutoff = last_hist_week - horizon - i * step
        folds.append(Fold(number=n_folds - i, cutoff=cutoff, test_start=cutoff + 1, test_end=cutoff + horizon))
    return sorted(folds, key=lambda f: f.cutoff)
