"""Average two submissions in log space, using the original CatBoost by default."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def read_submission(directory):
    frame = pd.read_csv(ROOT / directory / "submission.csv")
    if list(frame.columns) != ["id", "sales"] or not frame.id.is_unique:
        raise ValueError(f"Invalid submission format in {directory}")
    if not (np.isfinite(frame.sales) & frame.sales.ge(0)).all():
        raise ValueError(f"Invalid sales in {directory}")
    return frame.set_index("id").sales


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, default=ROOT / "outputs-origin")
    parser.add_argument("--reference-dir", type=Path, help="Blend directly with this submission instead of the original CatBoost.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs-optimized")
    args = parser.parse_args()
    original = read_submission(args.reference_dir.resolve() if args.reference_dir else "outputs")
    updated_lgbm = read_submission(args.candidate_dir.resolve())
    if set(original.index) != set(updated_lgbm.index):
        raise ValueError("The submissions must contain the same test IDs.")

    reference_log = np.log1p(original)
    if args.reference_dir is None:
        # Recover CatBoost from the original average of LightGBM and CatBoost.
        original_lgbm = read_submission("outputs-lightgbm")
        if set(original.index) != set(original_lgbm.index):
            raise ValueError("The original submissions must contain the same test IDs.")
        reference_log = 2 * reference_log - np.log1p(original_lgbm.reindex(original.index))
        if reference_log.min() < -1e-6:
            raise ValueError("Original predictions are inconsistent. Check the baseline training settings.")
        reference_log = reference_log.clip(lower=0)
    updated_log = np.log1p(updated_lgbm.reindex(original.index))
    combined = np.expm1((updated_log + reference_log) / 2).rename("sales")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "submission.csv"
    combined.to_csv(path)
    print(f"Wrote {path} ({len(combined):,} predictions)")


if __name__ == "__main__":
    main()
