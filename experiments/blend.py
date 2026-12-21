"""在对数销量空间融合模型，支持按商品品类估计权重。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def read_submission(directory):
    frame = pd.read_csv(ROOT / directory / "submission.csv")
    if list(frame.columns) != ["id", "sales"] or not frame.id.is_unique:
        raise ValueError(f"{directory} 中的提交文件列名错误或编号重复。")
    if not (np.isfinite(frame.sales) & frame.sales.ge(0)).all():
        raise ValueError(f"{directory} 中存在缺失、无穷或负数销量。")
    return frame.set_index("id").sales


def aligned(series, ids, source):
    if not series.index.is_unique or not ids.is_unique or len(series) != len(ids):
        raise ValueError(f"{source} 的预测编号重复或数量不一致。")
    values = series.reindex(ids).to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{source} 的编号未对齐或销量无效。")
    return np.log1p(values)


def family_weights(frame):
    """在历史折上求平方误差最小的神经模型权重，并将品类权重向全局值收缩。"""
    delta = frame.neural - frame.tree
    residual = np.log1p(frame.sales) - frame.tree
    products = pd.DataFrame({"numerator": delta * residual, "denominator": delta ** 2})
    totals = products.groupby(frame.family).sum()
    global_weight = np.clip(totals.numerator.sum() / max(totals.denominator.sum(), 1e-12), 0, 1)
    prior = max(totals.denominator.median(), 1e-8)
    return ((totals.numerator + prior * global_weight) / (totals.denominator + prior)).clip(0, 1)


def hybrid(args):
    """按时间留出最后一个窗口评估，正式提交前再使用全部历史折估计权重。"""
    neural_dir = args.candidate_dir
    validation = pd.read_csv(neural_dir / "validation_predictions.csv", parse_dates=["date"]).set_index("id")
    validation["neural"] = aligned(validation.pred_neural, validation.index, "神经网络")
    tree_logs = []
    for directory in (args.family_dir, args.retail_dir):
        frame = pd.read_csv(directory / "validation_predictions.csv", parse_dates=["date"]).set_index("id")
        tree_logs.append(aligned(frame.pred_lightgbm, validation.index, directory))
        for col in ("family", "date", "store_nbr", "sales"):
            if not frame[col].reindex(validation.index).equals(validation[col]):
                raise ValueError(f"{directory} 的回测列 {col} 与神经模型不一致。")
    validation["tree"] = np.mean(tree_logs, axis=0)
    cut = validation.date.max() - pd.Timedelta(days=15)
    early = validation.loc[validation.date < cut]
    late = validation.loc[validation.date >= cut].copy()
    if early.date.nunique() < 16 or late.date.nunique() != 16:
        raise ValueError("请提供至少两段完整、互不重叠的 16 天回测结果。")
    weights = family_weights(early)
    late["hybrid"] = late.tree + late.family.map(weights) * (late.neural - late.tree)
    metrics = []
    for name in ("tree", "neural", "hybrid"):
        error = np.log1p(late.sales) - late[name]
        score = np.sqrt(np.mean(error ** 2))
        if not np.isfinite(error).all():
            raise ValueError("融合回测存在缺失值，请检查品类和验证窗口。")
        metrics.append(dict(model=name, rmsle=score, start=cut.date(), end=late.date.max().date()))
        print(f"末窗口 {name} RMSLE 为 {score:.6f}")

    final_weights = family_weights(validation)
    test = pd.read_csv(args.data_dir / "test.csv", usecols=["id", "family"]).set_index("id")
    sample = pd.read_csv(args.data_dir / "sample_submission.csv", usecols=["id"])
    ids = pd.Index(sample.id)
    w = test.family.reindex(ids).map(final_weights).to_numpy()
    neural = aligned(read_submission(neural_dir.resolve()), ids, neural_dir)
    trees = [aligned(read_submission(d.resolve()), ids, d) for d in (args.family_dir, args.retail_dir)]
    sample["sales"] = np.expm1((1 - w) * np.mean(trees, axis=0) + w * neural)
    if not np.isfinite(sample.sales).all() or sample.sales.min() < 0:
        raise ValueError("提交文件中存在无效销量，请检查各品类的融合权重。")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output / "validation_scores.csv", index=False)
    pd.DataFrame({"validation_weight": weights, "submission_weight": final_weights}).to_csv(
        output / "weights.csv")
    late.to_csv(output / "validation_log_predictions.csv")
    tmp = output / "submission.tmp"
    sample.to_csv(tmp, index=False)
    tmp.replace(output / "submission.csv")
    print(f"已生成 {output / 'submission.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, help="候选模型目录")
    parser.add_argument("--reference-dir", type=Path, help="直接与该目录的预测融合，默认使用原始 CatBoost 预测。")
    parser.add_argument("--output-dir", type=Path, help="输出目录")
    parser.add_argument("--hybrid", action="store_true", help="按品类融合本地神经网络与两组树模型")
    parser.add_argument("--family-dir", type=Path, default=ROOT / "outputs-family", help="分品类模型目录")
    parser.add_argument("--retail-dir", type=Path, default=ROOT / "outputs-retail-context", help="全局模型目录")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "store-sales-time-series-forecasting",
                        help="比赛数据目录")
    args = parser.parse_args()
    if args.hybrid:
        if args.reference_dir:
            parser.error("按品类融合时请使用 --family-dir 和 --retail-dir 指定树模型目录。")
        args.candidate_dir = args.candidate_dir or ROOT / "outputs-neural"
        args.output_dir = args.output_dir or ROOT / "outputs-hybrid"
        if args.output_dir.resolve() in [p.resolve() for p in (args.family_dir, args.retail_dir, args.candidate_dir)]:
            parser.error("融合结果需要使用独立的输出目录。")
        return hybrid(args)
    args.candidate_dir = args.candidate_dir or ROOT / "outputs-origin"
    args.output_dir = args.output_dir or ROOT / "outputs-optimized"
    original = read_submission(args.reference_dir.resolve() if args.reference_dir else "outputs")
    updated_lgbm = read_submission(args.candidate_dir.resolve())
    if set(original.index) != set(updated_lgbm.index):
        raise ValueError("两个提交文件的测试样本编号必须一致。")

    reference_log = np.log1p(original)
    if args.reference_dir is None:
        # 从 LightGBM 与 CatBoost 的等权平均值中还原 CatBoost 预测。
        original_lgbm = read_submission("outputs-lightgbm")
        if set(original.index) != set(original_lgbm.index):
            raise ValueError("原始提交文件的测试样本编号不一致。")
        reference_log = 2 * reference_log - np.log1p(original_lgbm.reindex(original.index))
        if reference_log.min() < -1e-6:
            raise ValueError("原始预测结果不一致，请检查基线模型的训练设置。")
        reference_log = reference_log.clip(lower=0)
    updated_log = np.log1p(updated_lgbm.reindex(original.index))
    combined = np.expm1((updated_log + reference_log) / 2).rename("sales")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "submission.csv"
    combined.to_csv(path)
    print(f"已写入 {path}，共 {len(combined):,} 条预测。")


if __name__ == "__main__":
    main()
