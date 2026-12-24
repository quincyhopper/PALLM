"""Classification analysis and confidence distribution for L1 detection results.

Reports:
  1. Comprehensive classification report (accuracy, precision, recall, F1, support)
     for both native ("no evidence") and non-native classes.
  2. Confusion matrix.
  3. Confidence score distribution (Null=0, Conf=1..5) by true label.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

TRUE_LABELS = ["native", "non-native"]
PREDICTION_TO_LABEL = {
    "no evidence": "native",
    "non-native": "non-native",
}
TARGET_NAMES = ["native (no evidence)", "non-native"]
WIDTH = 88


def map_predictions(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Extract true labels and map raw model predictions into the true label space.

    Maps `"no evidence"` -> `"native"` and `"non-native"` -> `"non-native"`.

    Returns:
        Tuple of `(y_true, y_pred)` Series.

    Raises:
        KeyError: If required `label` or `prediction` columns are missing.
        ValueError: If unexpected label or prediction values are encountered.
    """
    missing = [col for col in ("label", "prediction") if col not in df.columns]
    if missing:
        raise KeyError(f"CSV is missing required column(s): {', '.join(missing)}")

    y_true = df["label"].astype(str)
    unknown_labels = sorted(set(y_true) - set(TRUE_LABELS))
    if unknown_labels:
        raise ValueError(f"Unexpected true label(s): {unknown_labels}")

    raw_preds = df["prediction"].astype(str)
    unknown_preds = sorted(set(raw_preds) - set(PREDICTION_TO_LABEL))
    if unknown_preds:
        raise ValueError(f"Unexpected prediction value(s): {unknown_preds}")

    y_pred = raw_preds.map(PREDICTION_TO_LABEL)
    return y_true, y_pred


def compute_confusion_table(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """Build a labeled confusion matrix DataFrame with row totals.

    Returns:
        DataFrame indexed by true label with predicted label columns and totals.
    """
    cm = confusion_matrix(y_true, y_pred, labels=TRUE_LABELS)
    cm_df = pd.DataFrame(
        cm,
        index=["True: native", "True: non-native"],
        columns=["Pred: no evidence (native)", "Pred: non-native"],
    )
    cm_df["Total"] = cm_df.sum(axis=1)
    return cm_df


def compute_confidence_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute confidence score counts (Null=0 and 1..5) for each true label and overall.

    Returns:
        DataFrame indexed by true label with score counts, totals, and mean (0-5).
    """
    rows: list[dict[str, object]] = []
    subsets: list[tuple[str, pd.DataFrame]] = [
        *((true_lbl, df[df["label"] == true_lbl]) for true_lbl in TRUE_LABELS),
        ("Overall", df),
    ]
    for name, sub in subsets:
        eff = sub["confidence"].fillna(0).astype(int)
        counts = eff.value_counts()
        row: dict[str, object] = {
            "True Label": name,
            "Null (0)": int(counts.get(0, 0)),
        }
        for lvl in range(1, 6):
            row[f"Conf={lvl}"] = int(counts.get(lvl, 0))
        row["Total"] = len(sub)
        row["Mean (0-5)"] = f"{eff.mean():.2f}" if len(sub) > 0 else "0.00"
        rows.append(row)

    return pd.DataFrame(rows).set_index("True Label")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed argument namespace with resolved `csv` path.
    """
    parser = argparse.ArgumentParser(
        description="Print a classification report, confusion matrix, and confidence distribution."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        help="Path to results CSV (e.g. agentic_decomposition.csv or direct_prompting.csv).",
    )
    parser.add_argument(
        "--csv",
        dest="csv_flag",
        type=Path,
        default=None,
        help="Path to results CSV (alternative to positional argument).",
    )
    args = parser.parse_args()
    csv_path = args.csv_flag or args.csv
    if csv_path is None:
        parser.error("A path to a results CSV is required (pass as positional argument or via --csv).")
    args.csv = csv_path
    return args


def main() -> None:
    """Load results CSV and print classification report and confidence distribution.

    Raises:
        FileNotFoundError: If the target CSV does not exist.
    """
    args = parse_args()
    csv_path: Path = args.csv
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing results CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    y_true, y_pred = map_predictions(df)

    n_total = len(y_true)
    n_correct = int((y_true == y_pred).sum())
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=TRUE_LABELS,
        target_names=TARGET_NAMES,
        digits=3,
        zero_division=0,
    )
    cm_df = compute_confusion_table(y_true, y_pred)
    dist_df = compute_confidence_distribution(df)

    header = f"CLASSIFICATION ANALYSIS ({csv_path.parent.name}/{csv_path.name})"
    print("=" * WIDTH)
    print(header.center(WIDTH))
    print("=" * WIDTH)

    print(f"\n[1] Classification Report  (Accuracy: {acc:.1%} — {n_correct}/{n_total})")
    print("-" * WIDTH)
    print(report.rstrip())

    print("\n[2] Confusion Matrix")
    print("-" * WIDTH)
    print(cm_df.to_string())

    print("\n[3] Confidence Score Distribution by True Label (Null=0, Non-Native=1..5)")
    print("-" * WIDTH)
    print(dist_df.to_string())


if __name__ == "__main__":
    main()
