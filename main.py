"""Train and validate Favorita sales forecasts, then write a Kaggle submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor


ROOT = Path(__file__).resolve().parent
KEYS = ["store_nbr", "family"]
CATEGORIES = KEYS + ["cluster", "type", "city", "state"]
SEED = 42


def read_inputs(directory):
    for filename in ("train", "test", "stores", "oil", "holidays_events", "sample_submission"):
        if not (directory / f"{filename}.csv").is_file():
            raise FileNotFoundError(f"Missing {filename}.csv in {directory}. Set --data-dir.")

    def load_sales(name):
        return pd.read_csv(
            directory / f"{name}.csv",
            parse_dates=["date"],
            dtype={"id": "int32", "store_nbr": "int16", "onpromotion": "float32", "sales": "float32"},
        )

    train, test = load_sales("train"), load_sales("test")
    stores = pd.read_csv(directory / "stores.csv")
    oil = pd.read_csv(directory / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(directory / "holidays_events.csv", parse_dates=["date"])
    sample = pd.read_csv(directory / "sample_submission.csv", usecols=["id"])
    return train, test, stores, oil, holidays, sample


def build_features(train, future, stores, oil, holidays):
    horizon = (future.date.max() - train.date.max()).days
    if not 1 <= horizon <= 16 or future.date.min() != train.date.max() + pd.Timedelta(days=1):
        raise ValueError("Forecast dates must immediately follow training and span at most 16 days.")

    # Ignore any observed future sales, including actuals supplied during backtesting.
    rows = pd.concat([train, future.drop(columns="sales", errors="ignore")], ignore_index=True)
    index_columns = ["date", *KEYS]
    rows = rows.set_index(index_columns).sort_index()
    dates = pd.date_range(rows.index.levels[0].min(), rows.index.levels[0].max())
    if len(dates) < 365:
        raise ValueError("At least a year of history is needed.")
    # Calendar reindexing keeps lag 21 equal to 21 days even across missing dates.
    history = np.log1p(rows.sales.unstack(KEYS)).reindex(dates).astype("float32")
    times = dates.get_indexer(rows.index.get_level_values("date"))
    series = history.columns.get_indexer(rows.index.droplevel("date"))
    features = {}

    def add(name, wide):
        features[name] = wide.to_numpy(dtype=np.float32, copy=False)[times, series]

    for lag in (16, 17, 18, 19, 20, 21, 22, 23, 28, 35, 42, 49, 56, 63, 84, 112, 182, 364, 365):
        add(f"lag_{lag}", history.shift(lag))
    available = history.shift(16)
    for window in (7, 14, 28, 56, 112):
        rolling = available.rolling(window, min_periods=1)
        add(f"mean_{window}", rolling.mean())
        if window in (14, 28, 56):
            add(f"std_{window}", rolling.std())
    add("peak_28", available.rolling(28, min_periods=1).max())
    prior = history.shift(21)
    for lag in (7, 14, 21):
        prior = prior.fillna(history.shift(21 + lag))
    same_weekday = sum(history.shift(lag).fillna(prior) for lag in (21, 28, 35, 42)) / 4
    add("weekday_baseline", same_weekday.fillna(available.rolling(28, min_periods=1).mean()))

    rows = pd.concat([rows, pd.DataFrame(features, index=rows.index)], axis=1).reset_index()
    del history, features, available, prior, same_weekday
    rows = rows.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    calendar = rows.date.dt
    rows["day_index"] = (rows.date - dates[0]).dt.days.astype("int16")
    rows["weekday"] = calendar.dayofweek.astype("int8")
    rows["monthday"] = calendar.day.astype("int8")
    rows["month"] = calendar.month.astype("int8")
    rows["year"] = calendar.year.astype("int16")
    rows["month_end"] = calendar.days_in_month.sub(calendar.day).astype("int8")
    rows["payday"] = (calendar.is_month_end | calendar.day.eq(15)).astype("int8")

    daily_oil = oil.set_index("date").dcoilwtico.reindex(dates).ffill()
    rows["oil"] = rows.date.map(daily_oil).astype("float32")
    rows["oil_mean_14"] = rows.date.map(daily_oil.rolling(14, min_periods=1).mean()).astype("float32")

    holidays = holidays.loc[~holidays.transferred].copy()
    holidays.loc[holidays.type.isin(["Transfer", "Additional", "Bridge"]), "type"] = "Holiday"
    for locale, area in [("National", None), ("Regional", "state"), ("Local", "city")]:
        scoped = holidays.loc[holidays.locale.eq(locale)]
        for event in ("Holiday", "Event", "Work Day"):
            event_days = scoped.loc[scoped.type.eq(event)]
            offsets = (-1, 0, 1) if event == "Holiday" else (0,)
            for offset in offsets:
                event_dates = event_days.date + pd.Timedelta(days=offset)
                if area is None:
                    flag = rows.date.isin(event_dates)
                else:
                    date_areas = pd.MultiIndex.from_arrays([rows.date, rows[area]])
                    flag = date_areas.isin(pd.MultiIndex.from_arrays([event_dates, event_days.locale_name]))
                rows[f"{locale}_{event.replace(' ', '_')}_{offset:+d}"] = np.asarray(flag, dtype=np.int8)

    rows["promo_store"] = rows.groupby(["date", "store_nbr"]).onpromotion.transform("sum")
    rows["promo_family"] = rows.groupby(["date", "family"]).onpromotion.transform("mean")
    for column in CATEGORIES:
        rows[column] = pd.Categorical(rows[column]).codes.astype("int16")
    return rows


def rmsle(actual, predicted_log):
    return float(np.sqrt(np.mean((np.log1p(actual) - predicted_log) ** 2)))


def forecasts(train, future, auxiliary, args):
    rows = build_features(train, future, *auxiliary)
    first_day = train.date.max() - pd.Timedelta(days=args.history_days - 1)
    train_mask = rows.sales.notna() & rows.date.ge(first_day) & rows.date.ge(rows.date.min() + pd.Timedelta(days=84))
    future_mask = rows.date.gt(train.date.max())
    excluded = {"id", "sales", "date"}
    if args.no_promo:
        excluded.update(["onpromotion", "promo_store", "promo_family"])
    columns = [column for column in rows if column not in excluded]
    x_train, x_future = rows.loc[train_mask, columns], rows.loc[future_mask, columns]
    y = np.log1p(rows.loc[train_mask, "sales"])
    prediction_rows = rows.loc[future_mask, ["id", "date"]].copy()
    predictions = {"baseline": x_future.weekday_baseline.fillna(0).to_numpy()}
    del rows
    if y.empty:
        raise ValueError("No eligible training rows after applying the history window.")
    if args.model in ("lgbm", "ensemble"):
        print(f"Training LightGBM on {len(y):,} rows", flush=True)
        lgbm = LGBMRegressor(
            n_estimators=args.iterations, learning_rate=0.045, num_leaves=127,
            min_child_samples=80, colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            reg_lambda=1.0, n_jobs=args.threads, random_state=SEED, verbosity=-1,
            deterministic=True, force_col_wise=True,
        )
        residual = y - x_train.weekday_baseline.fillna(0)
        lgbm.fit(x_train, residual, categorical_feature=CATEGORIES)
        predictions["lightgbm"] = np.maximum(predictions["baseline"] + lgbm.predict(x_future), 0)
        del lgbm
    if args.model in ("catboost", "ensemble"):
        print(f"Training CatBoost on {len(y):,} rows", flush=True)
        cat = CatBoostRegressor(
            iterations=args.iterations, depth=8, learning_rate=0.075, l2_leaf_reg=5,
            loss_function="RMSE", thread_count=args.threads, random_seed=SEED,
            verbose=False, allow_writing_files=False,
        )
        # Integer category codes are stable within this feature table. Ordered source
        # rows keep CatBoost's categorical processing in chronological order.
        cat.set_params(has_time=True)
        cat.fit(x_train, y, cat_features=CATEGORIES)
        predictions["catboost"] = np.maximum(cat.predict(x_future), 0)
    if args.model == "ensemble":
        predictions["ensemble"] = (predictions["lightgbm"] + predictions["catboost"]) / 2
    for model, values in predictions.items():
        prediction_rows[model] = values
    return prediction_rows


def save_validation(train, auxiliary, args):
    metrics = []
    predictions = []
    for fold in range(args.folds, 0, -1):
        cutoff = train.date.max() - pd.Timedelta(days=16 * fold)
        past = train.loc[train.date.le(cutoff)]
        holdout = train.loc[train.date.gt(cutoff) & train.date.le(cutoff + pd.Timedelta(days=16))]
        print(f"Backtest: {(cutoff + pd.Timedelta(days=1)).date()} to {holdout.date.max().date()}", flush=True)
        result = forecasts(past, holdout, auxiliary, args).merge(
            holdout[["id", "store_nbr", "family", "sales"]], on="id", validate="one_to_one",
        )
        model_columns = result.columns.difference(["id", "date", "store_nbr", "family", "sales"])
        for model in model_columns:
            score = rmsle(result.sales, result[model])
            print(f"  {model}: {score:.5f}", flush=True)
            metrics.append({"validation_end": holdout.date.max().date(), "model": model, "rmsle": score})
            result[f"pred_{model}"] = np.expm1(result.pop(model))
        predictions.append(result)
    if predictions:
        pd.DataFrame(metrics).to_csv(args.output_dir / "validation_scores.csv", index=False)
        pd.concat(predictions).to_csv(args.output_dir / "validation_predictions.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "store-sales-time-series-forecasting")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", choices=["baseline", "lgbm", "catboost", "ensemble"], default="ensemble")
    parser.add_argument("--history-days", type=int, default=660)
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--no-promo", action="store_true", help="Exclude all promotion features for an ablation.")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if min(args.history_days, args.iterations, args.threads) <= 0 or not 0 <= args.folds <= 6:
        parser.error("History, iterations and threads must be positive, with folds between zero and six.")
    if args.validate_only and not args.folds:
        parser.error("--validate-only requires at least one fold.")

    train, test, stores, oil, holidays, sample = read_inputs(args.data_dir)
    auxiliary = stores, oil, holidays
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_validation(train, auxiliary, args)
    if args.validate_only:
        return

    print("Fitting on competition training data", flush=True)
    result = forecasts(train, test, auxiliary, args)
    name = {"lgbm": "lightgbm"}.get(args.model, args.model)
    result["sales"] = np.expm1(result[name])
    submission = sample.merge(result[["id", "sales"]], on="id", how="left", validate="one_to_one")
    if len(submission) != len(test) or set(sample.id) != set(test.id):
        raise ValueError("Sample submission IDs do not match test.csv.")
    if not (np.isfinite(submission.sales) & submission.sales.ge(0)).all():
        raise ValueError("Submission contains missing, infinite, or negative sales.")
    path = args.output_dir / "submission.csv"
    submission.to_csv(path, index=False)
    print(f"Wrote {path} ({len(submission):,} predictions)", flush=True)


if __name__ == "__main__":
    main()
