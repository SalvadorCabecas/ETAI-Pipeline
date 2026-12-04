"""
Splits for data with dates: train on the past, validate on the block after it, and leave a gap
as long as the label's horizon, so no training label is built from days in the validation block.
"""
import numpy as np
import pandas as pd


class DateSplits:
    """
    Time-ordered cross-validation on dates, usable wherever sklearn expects a `cv`.

    The sorted unique dates are cut into `n_splits + 1` consecutive blocks. Fold i validates on
    block i + 1 and trains on every row dated before (start of that block - `gap_days`). The rows
    don't need to be sorted, and there can be several rows per date: each row is matched to its
    date through the index of `X`, so the same object also works on a subset of the rows (the
    inner folds of nested CV).
    """

    def __init__(self, dates: pd.Series, n_splits: int = 5, gap_days: int = 0):
        self.dates = pd.to_datetime(dates)
        self.n_splits = n_splits
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index].to_numpy()
        blocks = np.array_split(np.unique(dates), self.n_splits + 1)
        gap = np.timedelta64(self.gap_days, "D")
        for block in blocks[1:]:
            start, end = block[0], block[-1]
            train_idx = np.where(dates < start - gap)[0]
            val_idx = np.where((dates >= start) & (dates <= end))[0]
            if len(train_idx) == 0:
                raise ValueError("A fold has no training rows: lower n_splits or gap_days.")
            yield train_idx, val_idx


def time_dev_test_split(X, y, extras, dates: pd.Series, test_size: float, gap_days: int = 0):
    """
    The locked test set is the most recent `test_size` share of the dates; the development set
    is everything dated before (start of the test period - `gap_days`). The rows in the gap are
    left out of both, because their labels look into the test period. Same return order as
    `split_dev_test`.
    """
    dates = pd.to_datetime(dates).loc[X.index]
    unique = np.sort(dates.unique())
    test_start = unique[int(np.floor(len(unique) * (1 - test_size)))]
    dev = dates < test_start - np.timedelta64(gap_days, "D")
    test = dates >= test_start
    pick = lambda frame, mask: None if frame is None else frame.loc[mask[mask].index]
    return (X.loc[dev], X.loc[test], y.loc[dev], y.loc[test], pick(extras, dev), pick(extras, test))
