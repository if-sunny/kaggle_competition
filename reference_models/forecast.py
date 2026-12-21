"""按日期、门店和品类对齐比赛数据，按提交模板的编号顺序写出预测。"""

import argparse

import hashlib

import json

from dataclasses import dataclass

from pathlib import Path

import numpy as np

import pandas as pd

METHODS = ("weekday", "tcn", "tcn_promo")

@dataclass
class Panel:
    dates: np.ndarray
    sales: np.ndarray
    promos: np.ndarray
    stores: np.ndarray
    families: np.ndarray
    test_start: int
    test_ids: np.ndarray
    test_days: np.ndarray
    test_series: np.ndarray
    sample_ids: np.ndarray
    train_rows: int

    @property
    def horizon(self):
        return len(self.dates) - self.test_start

    @property
    def store_codes(self):
        return np.repeat(np.arange(len(self.stores)), len(self.families))

    @property
    def family_codes(self):
        return np.tile(np.arange(len(self.families)), len(self.stores))

def load_panel(data_dir):
    """缺失销量与真实零销量分别保留。"""
    columns = ["id", "date", "store_nbr", "family", "onpromotion"]
    dtypes = {"id": "int64", "store_nbr": "int32", "family": "category", "onpromotion": "float32"}
    train = pd.read_csv(data_dir / "train.csv", usecols=columns + ["sales"],
                        dtype={**dtypes, "sales": "float32"}, parse_dates=["date"])
    test = pd.read_csv(data_dir / "test.csv", usecols=columns, dtype=dtypes, parse_dates=["date"])
    sample = pd.read_csv(data_dir / "sample_submission.csv", usecols=["id"], dtype={"id": "int64"})
    if not train["id"].is_unique or not test["id"].is_unique or not sample["id"].is_unique:
        raise ValueError("Duplicate row ID")
    if len(test) != len(sample) or not sample["id"].isin(test["id"]).all():
        raise ValueError("Test IDs and sample submission IDs differ")
    if train["date"].max() + pd.Timedelta(days=1) != test["date"].min():
        raise ValueError("Expected the competition test to start the day after training ends")
    dates = pd.date_range(train["date"].min(), test["date"].max()).to_numpy(dtype="datetime64[D]")
    test_start = int((np.datetime64(test["date"].min(), "D") - dates[0]).astype(int))
    stores = np.union1d(train["store_nbr"].unique(), test["store_nbr"].unique())
    families = np.union1d(train["family"].unique().astype(str), test["family"].unique().astype(str))
    shape = (len(dates), len(stores) * len(families))
    sales = np.full(shape, np.nan, dtype=np.float32)
    promos = np.zeros(shape, dtype=np.float32)

    def grid_indices(frame):
        days = (frame["date"].to_numpy(dtype="datetime64[D]") - dates[0]).astype(int)
        store = pd.Categorical(frame["store_nbr"], categories=stores).codes.astype(int)
        family = pd.Categorical(frame["family"], categories=families).codes.astype(int)
        series = store * len(families) + family
        if pd.Index(days * shape[1] + series).has_duplicates:
            raise ValueError("Duplicate store/family/date row")
        counts = frame["onpromotion"].to_numpy()
        if not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError("Invalid scheduled promotion count")
        promos[days, series] = counts
        return days, series

    train_days, train_series = grid_indices(train)
    values = train["sales"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Training sales must be finite and nonnegative")
    sales[train_days, train_series] = values
    test_days, test_series = grid_indices(test)
    if len(test) != (len(dates) - test_start) * shape[1]:
        raise ValueError("Test rows must cover the daily forecast grid")
    return Panel(dates, sales, promos, stores, families, test_start, test["id"].to_numpy(),
                 test_days - test_start, test_series, sample["id"].to_numpy(), len(train))

def write_submission(panel, forecast, path):
    values = pd.Series(forecast[panel.test_days, panel.test_series], index=panel.test_ids)
    result = pd.DataFrame({"id": panel.sample_ids, "sales": values.loc[panel.sample_ids].to_numpy()})
    if not np.isfinite(result["sales"]).all() or (result["sales"] < 0).any():
        raise ValueError("Invalid submission values")
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)