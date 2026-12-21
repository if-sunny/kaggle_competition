"""检查比赛原表并生成分析副本，原始 CSV 和训练缓存只读。"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "store-sales-time-series-forecasting"
OUT = ROOT / "outputs-analysis"
KEYS = ["date", "store_nbr", "family"]
FILES = [
    "train",
    "test",
    "stores",
    "transactions",
    "holidays_events",
    "oil",
    "sample_submission",
]


def save(frame, name):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "tables" / (name + ".csv"), index=False, encoding="utf-8-sig")


def load():
    tables, audit = {}, []
    for name in FILES:
        frame = pd.read_csv(
            DATA / (name + ".csv"),
            parse_dates=[] if name in ("stores", "sample_submission") else ["date"],
        )
        tables[name] = frame
        missing = frame.isna().sum()
        audit.append(
            dict(
                table=name,
                rows=len(frame),
                columns=len(frame.columns),
                missing=int(missing.sum()),
                missing_fields=",".join(missing[missing > 0].index),
                exact_duplicates=frame.duplicated().sum(),
            )
        )
    audit = pd.DataFrame(audit)
    save(audit, "质量检查")
    train, test = tables["train"], tables["test"]
    checks = []
    for name, df in (("train", train), ("test", test)):
        metrics = df[["onpromotion"] + (["sales"] if name == "train" else [])]
        checks.append(
            dict(
                table=name,
                repeated_id=df.id.duplicated().sum(),
                repeated_key=df.duplicated(KEYS).sum(),
                empty_key=df[KEYS + ["id"]].isna().any(axis=1).sum(),
                invalid_values=((~np.isfinite(metrics)) | (metrics < 0))
                .any(axis=1)
                .sum(),
            )
        )
    checks = pd.DataFrame(checks)
    save(checks, "主键与数值检查")
    if checks.iloc[:, 1:].to_numpy().any():
        raise ValueError("销售表含重复键或无效值，请查阅主键与数值检查表。")
    ids = tables["sample_submission"].id
    if (
        not ids.is_unique
        or set(ids) != set(test.id)
        or set(train.id).intersection(test.id)
    ):
        raise ValueError("训练集、测试集或提交模板编号异常。")
    dates = pd.date_range(train.date.min(), train.date.max())
    width = train.store_nbr.nunique() * train.family.nunique()
    if test.date.min() != dates[-1] + pd.Timedelta(days=1) or len(test) != 16 * width:
        raise ValueError("测试集起始日期或规模异常。")
    daily = (
        train.groupby("date")
        .agg(rows=("id", "size"), sales=("sales", "sum"))
        .reindex(dates)
    )
    daily["rows"] = daily.rows.fillna(0).astype(int)
    daily["missing_rows"] = width - daily.rows
    # 缺失日期仍为 NaN，避免误报全店零销量。
    save(daily.rename_axis("date").reset_index(), "日期完整性")
    oil = tables["oil"].set_index("date").dcoilwtico.sort_index()
    index = pd.date_range(dates[0], test.date.max())
    price = pd.DataFrame(
        {"observed": oil.reindex(index), "in_csv": index.isin(oil.index)}, index=index
    )
    price["filled"] = price.observed.ffill()
    save(price.rename_axis("date").reset_index(), "每日油价")
    return tables, audit, daily, price


def promotions(tables, file=None):
    """以正式实验保存的五种子估计替换模型输入，其他字段保持原值。"""
    import sys

    sys.path.insert(0, str(ROOT))
    from neural_refit import prepare, cache_root, DATA

    config = prepare()
    from forecast import load_panel
    from promotion_schedule import unusual_schedule
    from deep_schedule import isolated_blanks

    panel = load_panel(DATA)
    path = (
        file
        or ROOT / "outputs-schedule" / cache_root(panel, config).name / "promotions.npy"
    )
    if not path.exists():
        raise FileNotFoundError(
            "找不到促销修复缓存，请先运行 schedule_experiment.py 或指定 --promotions 路径。"
        )
    values = np.load(path, allow_pickle=False)
    raw = panel.promos.reshape(len(panel.dates), len(panel.stores), -1)
    if (
        values.shape != panel.promos[panel.test_start :].shape
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("促销缓存维度或数值不正确。")
    frame = tables["test"].sort_values(KEYS).copy()
    if not np.array_equal(
        frame.onpromotion.to_numpy(), raw[panel.test_start :].ravel()
    ):
        raise ValueError("测试数据顺序与面板不一致。")
    flags = np.zeros_like(raw[panel.test_start :], dtype=bool)
    for lead, day in enumerate(range(panel.test_start, len(raw))):
        if unusual_schedule(raw, day):
            flags[lead] = True
        else:
            flags[lead, isolated_blanks(raw, day, len(raw))] = True
    frame["flagged"] = flags.ravel()
    frame["repaired"] = values.ravel()
    frame["changed"] = frame.repaired != frame.onpromotion
    if (frame.changed & ~frame.flagged).any():
        raise ValueError("非异常区域出现修改，请核对缓存版本。")
    save(frame[frame.flagged], "促销异常明细")
    return frame


if __name__ == "__main__":
    load()
    print("数据检查完成", OUT / "tables")
