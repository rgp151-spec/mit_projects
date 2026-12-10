from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _qcut_5(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(series, errors="coerce")
    try:
        bins = pd.qcut(numeric, q=5, duplicates="raise")
    except ValueError:
        ranked = numeric.rank(method="first")
        bins = pd.qcut(ranked, q=5, duplicates="drop")

    codes = pd.Series(bins.cat.codes, index=series.index, name=f"{series.name}_bin").astype(
        "Int64"
    )
    codes = codes.where(codes.isna(), codes + 1)

    labels = pd.Series(bins.astype(str), index=series.index, name=f"{series.name}_bin_label")
    return codes, labels


def build_outputs(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cost_bin, cost_bin_label = _qcut_5(df["cost_of_the_order"])
    delivery_bin, delivery_bin_label = _qcut_5(df["delivery_time"])

    df_binned = df.copy()
    df_binned["cost_of_the_order_bin"] = cost_bin
    df_binned["cost_of_the_order_bin_label"] = cost_bin_label
    df_binned["delivery_time_bin"] = delivery_bin
    df_binned["delivery_time_bin_label"] = delivery_bin_label

    df_binned["rating"] = pd.to_numeric(df_binned.get("rating"), errors="coerce")

    numeric_cols = [
        c
        for c in [
            "cost_of_the_order",
            "delivery_time",
            "food_preparation_time",
            "rating",
            "cost_of_the_order_bin",
            "delivery_time_bin",
        ]
        if c in df_binned.columns
    ]

    corr_on_rows = df_binned[numeric_cols].corr(numeric_only=True)

    value_cols = [
        c
        for c in numeric_cols
        if c not in {"cost_of_the_order_bin", "delivery_time_bin"}
    ]

    grouped_means = (
        df_binned.groupby(["cost_of_the_order_bin", "delivery_time_bin"], dropna=False)[
            value_cols
        ]
        .mean(numeric_only=True)
        .reset_index(drop=False)
    )
    grouped_corr = grouped_means[value_cols].corr(numeric_only=True)

    contingency = pd.crosstab(
        df_binned["cost_of_the_order_bin"],
        df_binned["delivery_time_bin"],
        dropna=False,
    )

    return {
        "binned_data_preview": df_binned.head(20),
        "corr_raw_with_bins": corr_on_rows,
        "corr_group_means_by_bins": grouped_corr,
        "bin_contingency_counts": contingency,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Bin cost_of_the_order and delivery_time into 5 equal-frequency bins and "
            "write correlation outputs."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "foodhub_order.csv",
        help="Path to foodhub_order.csv",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Output directory for CSVs",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    outputs = build_outputs(df)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(args.outdir / f"{name}.csv", index=True)

    print("Wrote:")
    for name in outputs:
        print(f"- {args.outdir / (name + '.csv')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
