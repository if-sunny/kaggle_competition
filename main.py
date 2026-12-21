"""训练并回测门店销量预测模型，生成 Kaggle 提交文件。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor


ROOT = Path(__file__).resolve().parent
KEYS = ["store_nbr", "family"]
CATEGORIES = KEYS + ["cluster", "type", "city", "state"]
SEED = 42


def read_inputs(directory):
    for filename in ("train", "test", "stores", "oil", "holidays_events", "sample_submission"):
        if not (directory / f"{filename}.csv").is_file():
            raise FileNotFoundError(f"{directory} 缺少 {filename}.csv，请用 --data-dir 指定数据目录。")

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


def repair_promotion_schedule(rows, dates, cutoff):
    """根据已知排期修复预测期的异常促销记录。"""
    stores = rows.index.get_level_values("store_nbr").unique()
    families = rows.index.get_level_values("family").unique()
    columns = pd.MultiIndex.from_product([stores, families], names=KEYS)
    values = rows.onpromotion.unstack(KEYS).reindex(index=dates, columns=columns)
    raw = values.to_numpy(dtype=np.float32).reshape(len(dates), len(stores), len(families))
    observed_days = np.isfinite(raw).all(axis=(1, 2))
    totals = np.nansum(raw, axis=(1, 2))
    spread = np.log1p(raw[observed_days]).std(axis=1).mean(axis=1)
    daily_spread = np.full(len(dates), np.nan, dtype=np.float32)
    daily_spread[observed_days] = spread
    store_active = np.nansum(raw, axis=2) > 0
    repaired = raw.copy()

    for day in range(cutoff + 1, len(dates)):
        if not observed_days[day]:
            continue
        history = day - 7 * np.arange(1, 9)
        history = history[history >= 0]
        history = history[observed_days[history]]
        whole_day = False
        if len(history) >= 4:
            typical_total = np.median(totals[history])
            typical_spread = np.median(daily_spread[history])
            whole_day = (typical_total > 0 and totals[day] > 1.45 * typical_total
                         and daily_spread[day] < 0.65 * typical_spread)

        flagged = np.full(len(stores), whole_day, dtype=bool)
        if not whole_day and day + 1 < len(dates) and observed_days[day - 1] and observed_days[day + 1]:
            inactive = ~store_active[day]
            if 0 < inactive.sum() <= 4 and len(stores) >= 10:
                flagged = inactive & store_active[day - 1] & store_active[day + 1]
        neighbors = day + np.array([-14, -7, 7, 14])
        neighbors = neighbors[(neighbors >= 0) & (neighbors < len(dates))]
        neighbors = neighbors[observed_days[neighbors]]
        if flagged.any() and len(neighbors):
            repaired[day, flagged] = np.median(raw[neighbors][:, flagged, :], axis=0)
            print(f"{dates[day].date()} 修复 {flagged.sum()} 家门店的促销排期"
                  f"（{'全链异常' if whole_day else '单店孤立缺失'}）", flush=True)

    day_index = dates.get_indexer(rows.index.get_level_values("date"))
    series_index = columns.get_indexer(rows.index.droplevel("date"))
    return repaired.reshape(len(dates), len(columns))[day_index, series_index]


def build_features(
    train, future, stores, oil, holidays, origin_features=False, transactions=None,
    rossmann_features=False, retail_context=False, repair_promotions=False, store_activity_model=False,
):
    horizon = (future.date.max() - train.date.max()).days
    if not 1 <= horizon <= 16 or future.date.min() != train.date.max() + pd.Timedelta(days=1):
        raise ValueError("预测期须紧接训练期，且最多为 16 天。")

    # 移除预测期真实销量，防止回测时泄漏标签。
    rows = pd.concat([train, future.drop(columns="sales", errors="ignore")], ignore_index=True)
    index_columns = ["date", *KEYS]
    rows = rows.set_index(index_columns).sort_index()
    dates = pd.date_range(rows.index.levels[0].min(), rows.index.levels[0].max())
    if len(dates) < 365:
        raise ValueError("需要至少一年的历史数据。")
    if repair_promotions:
        rows["onpromotion"] = repair_promotion_schedule(rows, dates, dates.get_loc(train.date.max()))
    if store_activity_model:
        rows["store_promo_families"] = rows.onpromotion.gt(0).groupby(
            level=["date", "store_nbr"],
        ).transform("sum")
    # 补齐自然日，确保有缺失日期时仍按实际天数计算滞后。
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

    if origin_features:
        cutoff = dates.get_loc(train.date.max())
        # 从截止日向前划分连续的 16 天窗口，窗口内的样本共用预测起点。
        lead = (times - cutoff - 1) % 16 + 1
        origin = times - lead
        valid_origin = origin >= 0
        safe_origin = np.maximum(origin, 0)

        def add_at_origin(name, wide):
            values = wide.to_numpy(dtype=np.float32, copy=False)[safe_origin, series]
            values[~valid_origin] = np.nan
            features[name] = values

        features["horizon"] = lead.astype("int8")
        for lag in (0, 1, 2, 6, 13):
            add_at_origin(f"origin_lag_{lag}", history.shift(lag))
        for window in (3, 7, 14, 28, 56):
            add_at_origin(f"origin_mean_{window}", history.rolling(window, min_periods=1).mean())
        zero_days = history.eq(0).where(history.notna())
        add_at_origin("origin_zero_share_56", zero_days.rolling(56, min_periods=1).mean())
        # 选用截止日之前最近的同星期记录，第 1 天滞后 7 天，第 16 天滞后 21 天。
        weekday_lag = ((lead + 6) // 7) * 7
        oldest = times - weekday_lag - 21
        weekday_stats = np.zeros((4, len(times)), dtype=np.float32)
        source = history.to_numpy(copy=False)
        for index in range(4):
            weekday_stats[index] = source[np.maximum(times - weekday_lag - 7 * index, 0), series]
        nearest = weekday_stats[0].copy()
        nearest[times < weekday_lag] = np.nan
        features["origin_same_weekday"] = nearest
        weekday_stats = np.where(np.isfinite(weekday_stats), weekday_stats, nearest)
        weekday_mean = weekday_stats.mean(axis=0)
        weekday_mean[oldest < 0] = np.nan
        features["origin_same_weekday_mean"] = weekday_mean

        if transactions is not None:
            # 预测期交易量未知，只统计预测起点以前的记录。
            store_ids = rows.index.get_level_values("store_nbr")
            counts = transactions.pivot(index="date", columns="store_nbr", values="transactions")
            counts = np.log1p(counts.reindex(index=dates, columns=store_ids.unique()))
            store_index = counts.columns.get_indexer(store_ids)
            mean_7 = counts.rolling(7, min_periods=3).mean()
            mean_28 = counts.rolling(28, min_periods=7).mean()
            traffic = {
                "transactions_last": counts,
                "transactions_mean_7": mean_7,
                "transactions_trend": mean_7 - mean_28,
            }
            for name, values in traffic.items():
                observed = values.to_numpy(dtype=np.float32)[safe_origin, store_index]
                observed[~valid_origin] = np.nan
                features[name] = observed
            features["origin_sales_trend"] = features["origin_mean_7"] - features["origin_mean_28"]
            annual_phase = rows.index.get_level_values("date").dayofyear.to_numpy() * (2 * np.pi / 365.25)
            for harmonic in (1, 2, 3):
                features[f"annual_sin_{harmonic}"] = np.sin(harmonic * annual_phase).astype("float32")
                features[f"annual_cos_{harmonic}"] = np.cos(harmonic * annual_phase).astype("float32")

        if retail_context:
            store_sales = history.T.groupby(level="store_nbr").max().T
            opened = store_sales.gt(0).where(store_sales.notna())
            store_index = opened.columns.get_indexer(rows.index.get_level_values("store_nbr"))
            family_index = history.columns.get_level_values("store_nbr")
            open_by_series = opened.reindex(columns=family_index).to_numpy(dtype=np.float32)
            demand = history.where(open_by_series == 1)
            by_family = demand.T.groupby(level="family").mean().T
            category_index = by_family.columns.get_indexer(rows.index.get_level_values("family"))

            summaries = {
                "store_activity_28": (opened, store_index, 28),
                "store_activity_84": (opened, store_index, 84),
                "family_active_store_sales_7": (by_family, category_index, 7),
                "family_active_store_sales_28": (by_family, category_index, 28),
            }
            for name, (values, indices, window) in summaries.items():
                rolling = values.rolling(window, min_periods=1).mean().to_numpy(dtype=np.float32)
                observed = rolling[safe_origin, indices]
                observed[~valid_origin] = np.nan
                features[name] = observed
            add_at_origin("series_sales_when_store_active", demand.rolling(28, min_periods=1).mean())
            active_sales = demand.gt(0).where(demand.notna())
            add_at_origin("series_positive_share_when_store_active", active_sales.rolling(28, min_periods=1).mean())

        if rossmann_features:
            promotions = rows.onpromotion.unstack(KEYS).reindex(index=dates, columns=history.columns)
            promo = promotions.to_numpy(dtype=np.float32, copy=False)
            target_promo = promo[times, series] > 0
            matched_sum = np.zeros(len(rows), dtype=np.float32)
            matched_days = np.zeros(len(rows), dtype=np.int8)
            for lag in range(7, 57, 7):
                indices = np.maximum(times - lag, 0)
                past_sales = source[indices, series]
                past_promo = promo[indices, series]
                eligible = (
                    (lag >= lead) & (times >= lag) & np.isfinite(past_sales)
                    & np.isfinite(past_promo) & ((past_promo > 0) == target_promo)
                )
                matched_sum += np.where(eligible, past_sales, 0)
                matched_days += eligible
            # 匹配样本越少，估计值越靠近同星期均值。
            features["promo_weekday_sales"] = (matched_sum + 2 * weekday_mean) / (matched_days + 2)
            features["promo_weekday_matches"] = matched_days
            for offset in (-1, 1):
                neighbors = np.clip(times + offset, 0, len(dates) - 1)
                values = promo[neighbors, series].copy()
                unavailable = (
                    (lead + offset > 16) | (times + offset < 0) | (times + offset >= len(dates))
                )
                values[unavailable] = np.nan
                features[f"promo_offset_{offset:+d}"] = values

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


def predict_store_activity(rows, train_mask, future_mask, args):
    keys = ["date", "store_nbr"]
    eligible = rows.loc[train_mask | future_mask]
    # 预测窗口的真实销量已移除，对应的日销量合计为空。
    daily_sales = eligible.groupby(keys).sales.max()
    daily = eligible.drop_duplicates(keys).set_index(keys, drop=False)
    observed = daily_sales.notna()
    active = daily_sales.loc[observed].gt(0).astype("int8")
    if active.empty:
        raise ValueError("没有可用于训练营业状态分类器的门店日记录。")
    categories = ["store_nbr", "cluster", "type", "city", "state"]
    features = categories + [
        "weekday", "monthday", "month", "month_end", "payday", "horizon",
        "store_activity_28", "store_activity_84",
    ]
    features.extend(column for column in daily if column.startswith(("National_", "Regional_", "Local_")))
    if not args.no_promo:
        features.extend(["promo_store", "store_promo_families"])
    daily_features = daily[features]
    forecast_features = daily_features.loc[daily_sales.index[~observed]]
    forecast_index = pd.MultiIndex.from_frame(rows.loc[future_mask, keys])
    if active.nunique() < 2:
        probability = pd.Series(float(active.mean()), index=forecast_features.index)
    else:
        print(f"使用 {len(active):,} 条门店日记录训练营业状态分类器，"
              f"其中 {int(active.eq(0).sum()):,} 条无销量。", flush=True)
        classifier = LGBMClassifier(
            n_estimators=160, learning_rate=0.04, num_leaves=15, min_child_samples=40,
            reg_lambda=5, n_jobs=args.threads, random_state=SEED,
            verbosity=-1, deterministic=True, force_col_wise=True,
        )
        classifier.fit(daily_features.loc[active.index], active, categorical_feature=categories)
        probability = pd.Series(
            classifier.predict_proba(forecast_features)[:, 1], index=forecast_features.index,
        )
    probabilities = probability.reindex(forecast_index).to_numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("预测记录中缺少门店营业概率。")
    return daily_sales, probabilities


def forecasts(train, future, auxiliary, args):
    stores, oil, holidays, transactions = auxiliary
    if args.model == "neural":
        from experiments.demand import forecast_panel
        return forecast_panel(train, future, stores, holidays, args, repair_promotion_schedule)
    rows = build_features(
        train, future, stores, oil, holidays,
        origin_features=args.origin_features, transactions=transactions,
        rossmann_features=args.rossmann_features and not args.no_promo,
        retail_context=args.retail_context,
        repair_promotions=args.repair_promotions,
        store_activity_model=args.store_activity_model,
    )
    first_day = train.date.max() - pd.Timedelta(days=args.history_days - 1)
    train_mask = rows.sales.notna() & rows.date.ge(first_day) & rows.date.ge(rows.date.min() + pd.Timedelta(days=84))
    future_mask = rows.date.gt(train.date.max())
    excluded = {"id", "sales", "date", "store_promo_families"}
    if args.no_promo:
        excluded.update(["onpromotion", "promo_store", "promo_family"])
    if args.store_activity_model:
        daily_sales, activity = predict_store_activity(rows, train_mask, future_mask, args)
        training_index = pd.MultiIndex.from_frame(rows.loc[train_mask, ["date", "store_nbr"]])
        train_mask.loc[train_mask] = daily_sales.reindex(training_index).gt(0).to_numpy()
    columns = [column for column in rows if column not in excluded]
    x_train, x_future = rows.loc[train_mask, columns], rows.loc[future_mask, columns]
    y = np.log1p(rows.loc[train_mask, "sales"])
    prediction_rows = rows.loc[future_mask, ["id", "date"]].copy()
    predictions = {"baseline": x_future.weekday_baseline.fillna(0).to_numpy()}
    del rows
    if y.empty:
        raise ValueError("历史窗口内没有可用的训练样本。")
    if args.model in ("lgbm", "ensemble"):
        print(f"使用 {len(y):,} 条样本训练 LightGBM", flush=True)
        lgbm_params = dict(
            n_estimators=args.iterations, learning_rate=0.045, num_leaves=127,
            min_child_samples=80, colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            reg_lambda=1.0, n_jobs=args.threads, random_state=SEED, verbosity=-1,
            deterministic=True, force_col_wise=True,
        )
        residual = y - x_train.weekday_baseline.fillna(0)
        corrections = np.zeros(len(x_future))
        if args.lgbm_by_family:
            family_categories = [column for column in CATEGORIES if column != "family"]
            family_train = x_train.drop(columns="family")
            family_future = x_future.drop(columns="family")
            print(f"  为 {x_future.family.nunique()} 个商品品类分别训练模型", flush=True)
            for family in x_future.family.unique():
                train_group = x_train.family.eq(family)
                forecast_group = x_future.family.eq(family)
                if not train_group.any():
                    continue  # 新品类沿用季节性基线预测。
                model = LGBMRegressor(**lgbm_params)
                model.fit(family_train.loc[train_group], residual.loc[train_group],
                          categorical_feature=family_categories)
                corrections[forecast_group.to_numpy()] = model.predict(family_future.loc[forecast_group])
        else:
            model = LGBMRegressor(**lgbm_params)
            model.fit(x_train, residual, categorical_feature=CATEGORIES)
            corrections = model.predict(x_future)
        predictions["lightgbm"] = np.maximum(predictions["baseline"] + corrections, 0)
        if args.store_activity_model:
            predictions["lightgbm"] *= activity
            prediction_rows["p_store_active"] = activity
    if args.model in ("catboost", "ensemble"):
        print(f"使用 {len(y):,} 条样本训练 CatBoost", flush=True)
        cat = CatBoostRegressor(
            iterations=args.iterations, depth=8, learning_rate=0.075, l2_leaf_reg=5,
            loss_function="RMSE", thread_count=args.threads, random_seed=SEED,
            verbose=False, allow_writing_files=False,
        )
        # 类别编码在整张表中保持一致，按时间顺序处理 CatBoost 类别特征。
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
        print(f"回测期为 {(cutoff + pd.Timedelta(days=1)).date()} 至 {holdout.date.max().date()}", flush=True)
        result = forecasts(past, holdout, auxiliary, args).merge(
            holdout[["id", "store_nbr", "family", "sales"]], on="id", validate="one_to_one",
        )
        model_columns = result.columns.difference(["id", "date", "store_nbr", "family", "sales", "p_store_active"])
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
    parser.add_argument("--model", choices=["baseline", "lgbm", "catboost", "ensemble", "neural"], default="ensemble")
    parser.add_argument("--steps", type=int, default=4200, help="神经网络每个种子的训练步数")
    parser.add_argument("--gated", action="store_true", help="使用独立的多窗口门控销量模型")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137], help="神经网络随机种子")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="神经网络训练设备")
    parser.add_argument("--history-days", type=int, default=660)
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--no-promo", action="store_true", help="去除促销特征，进行消融实验")
    parser.add_argument("--origin-features", action="store_true", help="使用预测起点前的近期销量")
    parser.add_argument("--article-features", action="store_true", help="加入预测起点、历史交易量和年度季节特征")
    parser.add_argument("--rossmann-features", action="store_true", help="加入相似促销条件的同星期历史和相邻日促销特征")
    parser.add_argument("--lgbm-by-family", action="store_true", help="为各品类单独训练 LightGBM")
    parser.add_argument("--retail-context", action="store_true", help="加入门店营业历史和跨店品类需求")
    parser.add_argument("--repair-promotions", action="store_true", help="使用邻近同星期排期修复预测期促销异常")
    parser.add_argument("--store-activity-model", action="store_true", help="分别估计门店营业概率和营业时的销量")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.gated and args.model != "neural":
        parser.error("多窗口门控模型需要指定 --model neural。")
    if args.model == "neural":
        if args.output_dir == ROOT / "outputs":
            args.output_dir = ROOT / ("outputs-gated" if args.gated else "outputs-neural")
        if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
            parser.error("训练步数必须为正数，随机种子须为非负且互不重复的整数。")
        if any([args.no_promo, args.origin_features, args.article_features, args.rossmann_features,
                args.lgbm_by_family, args.retail_context, args.store_activity_model]):
            parser.error("神经模型自带历史、促销和营业特征，请移除树模型专用选项。")
    if args.repair_promotions and args.no_promo:
        parser.error("修复排期需要启用促销特征。")
    if args.store_activity_model:
        if args.model != "lgbm" or args.lgbm_by_family:
            parser.error("门店营业模型需要使用全局模型 --model lgbm。")
        args.retail_context = True
    if args.retail_context:
        args.rossmann_features = True
    if args.lgbm_by_family and args.model not in ("lgbm", "ensemble"):
        parser.error("分品类训练需要选择 --model lgbm 或 ensemble。")
    if min(args.history_days, args.iterations, args.threads) <= 0 or not 0 <= args.folds <= 6:
        parser.error("历史天数、迭代次数和线程数必须为正整数，回测窗口数须在 0 到 6 之间。")
    if args.validate_only and not args.folds:
        parser.error("仅回测模式需要至少一个回测窗口。")

    train, test, stores, oil, holidays, sample = read_inputs(args.data_dir)
    transactions = None
    if args.article_features or args.rossmann_features:
        args.origin_features = True
        transactions = pd.read_csv(
            args.data_dir / "transactions.csv", parse_dates=["date"],
            usecols=["date", "store_nbr", "transactions"],
        )
    auxiliary = stores, oil, holidays, transactions
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_validation(train, auxiliary, args)
    if args.validate_only:
        return

    print("使用比赛训练集重新拟合模型", flush=True)
    result = forecasts(train, test, auxiliary, args)
    name = {"lgbm": "lightgbm"}.get(args.model, args.model)
    result["sales"] = np.expm1(result[name])
    submission = sample.merge(result[["id", "sales"]], on="id", how="left", validate="one_to_one")
    if len(submission) != len(test) or set(sample.id) != set(test.id):
        raise ValueError("提交模板与测试集的编号不一致。")
    if not (np.isfinite(submission.sales) & submission.sales.ge(0)).all():
        raise ValueError("提交文件存在缺失、无穷或负数销量。")
    path = args.output_dir / "submission.csv"
    submission.to_csv(path, index=False)
    print(f"已写入 {path}，共 {len(submission):,} 条预测。", flush=True)


if __name__ == "__main__":
    main()
