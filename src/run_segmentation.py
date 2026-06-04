#!/usr/bin/env python3
"""
run_segmentation.py — Production inference script for Evocabank customer segmentation.

Loads trained KMeans and RobustScaler artifacts, scores new customer data,
and optionally computes segment migration statistics against a previous period.

Usage:
    python src/run_segmentation.py \\
        --new_data data/new_customers.csv \\
        --previous_segments outputs/segments_2024-Q1.csv \\
        --output_dir outputs/ \\
        --period_label 2024-Q2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# Resolve project root relative to this file's location (src/ → project root)
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

SEGMENT_NAMES: dict[int, str] = {
    0: "Active Daily Borrowers",
    1: "Dormant Debt Servicers",
    2: "Conservative High-Value Savers",
    3: "High-Net-Worth Holistic VIPs",
}


# ---------------------------------------------------------------------------
# ARTIFACT LOADING
# ---------------------------------------------------------------------------

def load_artifacts(
    models_dir: Path,
) -> tuple[object, object, list[str], list[str]]:
    """Load KMeans model, RobustScaler, and feature metadata from disk.

    Args:
        models_dir: Directory containing the saved model artifacts.

    Returns:
        Tuple of (kmeans_model, scaler, feature_columns, log_transformed_columns).

    Raises:
        FileNotFoundError: If any artifact file is missing.
        ValueError: If feature_columns.json has an unexpected format.
    """
    required_files = {
        "kmeans_model.pkl": "KMeans model",
        "scaler.pkl": "RobustScaler",
        "feature_columns.json": "Feature columns config",
    }
    for filename, label in required_files.items():
        path = models_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found at '{path}'.\n"
                "Run analysis.ipynb to generate model artifacts first."
            )

    kmeans = joblib.load(models_dir / "kmeans_model.pkl")
    scaler = joblib.load(models_dir / "scaler.pkl")

    with open(models_dir / "feature_columns.json") as f:
        config = json.load(f)

    if isinstance(config, list):
        # Legacy format: plain list of feature names (no log-transform metadata)
        feature_columns = config
        log_transformed_columns: list[str] = []
    elif isinstance(config, dict):
        feature_columns = config.get("feature_columns", [])
        log_transformed_columns = config.get("log_transformed_columns", [])
    else:
        raise ValueError(
            f"Unexpected format in feature_columns.json: {type(config).__name__}. "
            "Expected a list or a dict with 'feature_columns' and 'log_transformed_columns' keys."
        )

    if not feature_columns:
        raise ValueError("feature_columns.json contains an empty feature list.")

    return kmeans, scaler, feature_columns, log_transformed_columns


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    feature_columns: list[str],
    log_transformed_columns: list[str],
    scaler: object,
) -> np.ndarray:
    """Apply the training preprocessing pipeline to new data.

    Steps mirror training exactly:
      1. Select required feature columns (validates presence).
      2. Apply np.log1p to skewed monetary columns.
      3. Transform with the fitted RobustScaler (never fit on new data).

    Args:
        df: Raw input DataFrame with one row per customer.
        feature_columns: Ordered list of columns expected by the model.
        log_transformed_columns: Columns to apply np.log1p before scaling.
        scaler: Fitted RobustScaler instance loaded from disk.

    Returns:
        2-D numpy array of scaled features, shape (n_samples, n_features).

    Raises:
        ValueError: If required columns are missing or contain non-numeric data.
    """
    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input CSV is missing {len(missing_cols)} required feature column(s):\n"
            + "\n".join(f"  - {col}" for col in missing_cols)
            + "\n\nAll required columns:\n"
            + "\n".join(f"  - {col}" for col in feature_columns)
        )

    X = df[feature_columns].copy()

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            f"Feature columns must be numeric. Non-numeric columns found:\n"
            + "\n".join(f"  - {col}" for col in non_numeric)
        )

    for col in log_transformed_columns:
        if col in X.columns:
            X[col] = np.log1p(X[col])

    return scaler.transform(X)


# ---------------------------------------------------------------------------
# SCORING
# ---------------------------------------------------------------------------

def score_customers(
    df_input: pd.DataFrame,
    kmeans: object,
    scaler: object,
    feature_columns: list[str],
    log_transformed_columns: list[str],
    period_label: str,
) -> pd.DataFrame:
    """Preprocess and cluster new customer records.

    Args:
        df_input: Raw input DataFrame.
        kmeans: Fitted KMeans model loaded from disk.
        scaler: Fitted RobustScaler loaded from disk.
        feature_columns: Feature columns expected by the model.
        log_transformed_columns: Columns to log-transform before scaling.
        period_label: String label for this scoring run (e.g. "2024-Q2").

    Returns:
        Copy of df_input with 'cluster', 'segment_name', and 'period' columns appended.
    """
    X_scaled = preprocess(df_input, feature_columns, log_transformed_columns, scaler)
    cluster_labels = kmeans.predict(X_scaled)

    df_out = df_input.copy()
    df_out["cluster"] = cluster_labels
    df_out["segment_name"] = df_out["cluster"].map(SEGMENT_NAMES)
    df_out["period"] = period_label
    return df_out


# ---------------------------------------------------------------------------
# MIGRATION TRACKING
# ---------------------------------------------------------------------------

def compute_migration(
    df_current: pd.DataFrame,
    df_previous: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare current segment assignments against a previous period.

    Clients absent from either period are excluded from migration statistics;
    only the inner-join set (clients present in both periods) is analysed.

    Args:
        df_current: Scored current-period DataFrame (must contain client_id, cluster).
        df_previous: Previous-period DataFrame (must contain client_id, cluster).

    Returns:
        Tuple of:
          - transition_matrix (pd.DataFrame): Square matrix where rows are previous
            segments and columns are current segments; values are client counts.
          - movers (pd.DataFrame): One row per client whose cluster changed, with
            columns client_id, previous_cluster, previous_segment_name,
            current_cluster, current_segment_name.

    Raises:
        ValueError: If required columns are missing from the previous-segments file.
    """
    required_cols = {"client_id", "cluster"}
    missing_cols = required_cols - set(df_previous.columns)
    if missing_cols:
        raise ValueError(
            f"Previous segments file is missing required column(s): {missing_cols}.\n"
            "Expected at minimum: client_id, cluster."
        )

    merged = df_current[["client_id", "cluster"]].merge(
        df_previous[["client_id", "cluster"]].rename(
            columns={"cluster": "prev_cluster"}
        ),
        on="client_id",
        how="inner",
    )

    # Build full 4×4 matrix so every segment combination is always present
    all_segments = sorted(SEGMENT_NAMES.keys())
    transition = (
        pd.crosstab(merged["prev_cluster"], merged["cluster"])
        .reindex(index=all_segments, columns=all_segments, fill_value=0)
    )
    transition.index = [f"{i}: {SEGMENT_NAMES[i]}" for i in transition.index]
    transition.columns = [f"{i}: {SEGMENT_NAMES[i]}" for i in transition.columns]
    transition.index.name = "Previous Segment"
    transition.columns.name = "Current Segment"

    movers = merged[merged["prev_cluster"] != merged["cluster"]].copy()
    movers = movers.assign(
        previous_cluster=movers["prev_cluster"],
        previous_segment_name=movers["prev_cluster"].map(SEGMENT_NAMES),
        current_cluster=movers["cluster"],
        current_segment_name=movers["cluster"].map(SEGMENT_NAMES),
    )[
        [
            "client_id",
            "previous_cluster",
            "previous_segment_name",
            "current_cluster",
            "current_segment_name",
        ]
    ].reset_index(drop=True)

    return transition, movers


# ---------------------------------------------------------------------------
# CONSOLE SUMMARY
# ---------------------------------------------------------------------------

def print_summary(
    df_scored: pd.DataFrame,
    movers: pd.DataFrame | None,
    transition: pd.DataFrame | None,
    period_label: str,
) -> None:
    """Print a human-readable scoring and migration summary to stdout.

    Args:
        df_scored: Scored customer DataFrame.
        movers: Movers DataFrame from compute_migration, or None.
        transition: Transition matrix DataFrame from compute_migration, or None.
        period_label: Period label for this run.
    """
    total = len(df_scored)
    sep = "=" * 62

    print(f"\n{sep}")
    print(f"  SEGMENTATION SUMMARY — {period_label}")
    print(sep)
    print(f"\n  Total clients scored: {total:,}\n")

    print("  Segment Distribution:")
    dist = (
        df_scored.groupby(["cluster", "segment_name"])
        .size()
        .reset_index(name="count")
        .sort_values("cluster")
    )
    for _, row in dist.iterrows():
        pct = row["count"] / total * 100
        bar = "█" * int(pct / 2)
        print(
            f"    Segment {int(row['cluster'])} — {row['segment_name']:<34}"
            f" {row['count']:>5,}  ({pct:5.1f}%)  {bar}"
        )

    if movers is not None and transition is not None:
        n_movers = len(movers)
        # Total matched clients = sum of all cells in the transition matrix
        n_matched = int(transition.values.sum())
        pct_movers = n_movers / n_matched * 100 if n_matched > 0 else 0.0

        print(f"\n  Migration Tracking (vs. previous period):")
        print(f"    Clients matched across both periods : {n_matched:,}")
        print(
            f"    Movers (segment changed)            : "
            f"{n_movers:,}  ({pct_movers:.1f}%)"
        )

        # Flatten off-diagonal cells and sort by count descending
        top_transitions = [
            (prev, curr, int(transition.loc[prev, curr]))
            for prev in transition.index
            for curr in transition.columns
            if prev != curr and int(transition.loc[prev, curr]) > 0
        ]
        top_transitions.sort(key=lambda x: x[2], reverse=True)

        if top_transitions:
            print("\n    Top 3 most common transitions:")
            for prev_name, curr_name, count in top_transitions[:3]:
                print(f"      {prev_name}  →  {curr_name}: {count:,} clients")

    print(f"\n{sep}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score new customer data using the trained Evocabank segmentation model. "
            "Outputs a scored segments CSV and optional migration analysis files."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Score new data, no migration tracking
  python src/run_segmentation.py \\
      --new_data data/new_customers.csv \\
      --period_label 2024-Q2

  # Score with migration tracking against a previous period
  python src/run_segmentation.py \\
      --new_data data/new_customers.csv \\
      --previous_segments outputs/segments_2024-Q1.csv \\
      --output_dir outputs/ \\
      --period_label 2024-Q2
        """,
    )
    parser.add_argument(
        "--new_data",
        required=True,
        metavar="PATH",
        help="Path to a CSV file containing new customer records to score.",
    )
    parser.add_argument(
        "--previous_segments",
        metavar="PATH",
        default=None,
        help=(
            "Path to a CSV with previous segment assignments "
            "(must contain client_id and cluster columns). "
            "Enables migration tracking when provided."
        ),
    )
    parser.add_argument(
        "--output_dir",
        metavar="DIR",
        default="outputs/",
        help="Directory to write output files. Created if it does not exist. Default: outputs/",
    )
    parser.add_argument(
        "--period_label",
        metavar="LABEL",
        default="latest",
        help='Label for this scoring run, e.g. "2024-Q2". Used in output file names. Default: latest',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate artifact loading, scoring, migration analysis, and output."""
    args = parse_args()

    new_data_path = Path(args.new_data)
    output_dir = Path(args.output_dir)
    period_label = args.period_label

    # ── 1. Load artifacts ──────────────────────────────────────────────────
    print(f"\nLoading model artifacts from '{MODELS_DIR}' ...")
    try:
        kmeans, scaler, feature_columns, log_transformed_columns = load_artifacts(
            MODELS_DIR
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR — Could not load model artifacts:\n  {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"  KMeans (k={kmeans.n_clusters}), RobustScaler, "
        f"and {len(feature_columns)} feature columns loaded."
    )
    if log_transformed_columns:
        print(f"  Log-transformed columns: {', '.join(log_transformed_columns)}")

    # ── 2. Load input data ─────────────────────────────────────────────────
    if not new_data_path.exists():
        print(
            f"\nERROR — Input file not found: '{new_data_path}'",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nLoading new customer data from '{new_data_path}' ...")
    try:
        df_input = pd.read_csv(new_data_path)
    except Exception as exc:
        print(
            f"\nERROR — Could not read '{new_data_path}':\n  {exc}",
            file=sys.stderr,
        )
        sys.exit(1)

    if df_input.empty:
        print("\nERROR — Input CSV is empty.", file=sys.stderr)
        sys.exit(1)

    print(f"  {len(df_input):,} rows loaded.")

    # ── 3. Score ───────────────────────────────────────────────────────────
    print("\nScoring customers ...")
    try:
        df_scored = score_customers(
            df_input,
            kmeans,
            scaler,
            feature_columns,
            log_transformed_columns,
            period_label,
        )
    except ValueError as exc:
        print(f"\nERROR — Preprocessing failed:\n{exc}", file=sys.stderr)
        sys.exit(1)

    print(f"  Done — {len(df_scored):,} customers scored.")

    # ── 4. Write output directory and scored segments ──────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)

    segments_path = output_dir / f"segments_{period_label}.csv"
    df_scored.to_csv(segments_path, index=False)
    print(f"  Saved: {segments_path}")

    # ── 5. Optional migration tracking ────────────────────────────────────
    movers_df: pd.DataFrame | None = None
    transition_df: pd.DataFrame | None = None

    if args.previous_segments is not None:
        prev_path = Path(args.previous_segments)
        if not prev_path.exists():
            print(
                f"\nWARNING — Previous segments file not found: '{prev_path}'. "
                "Skipping migration tracking.",
                file=sys.stderr,
            )
        else:
            print(f"\nLoading previous segments from '{prev_path}' ...")
            try:
                df_previous = pd.read_csv(prev_path)
                transition_df, movers_df = compute_migration(df_scored, df_previous)
            except Exception as exc:
                print(
                    f"\nWARNING — Migration tracking failed:\n  {exc}\n"
                    "Skipping migration output files.",
                    file=sys.stderr,
                )
            else:
                transition_path = output_dir / f"transition_matrix_{period_label}.csv"
                transition_df.to_csv(transition_path)
                print(f"  Saved: {transition_path}")

                movers_path = output_dir / f"movers_{period_label}.csv"
                movers_df.to_csv(movers_path, index=False)
                print(f"  Saved: {movers_path}")

    # ── 6. Console summary ─────────────────────────────────────────────────
    print_summary(df_scored, movers_df, transition_df, period_label)


if __name__ == "__main__":
    main()
