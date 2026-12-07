import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "output" / "metrics"
PLOTS_DIR = ROOT / "output" / "plots"

SUMMARY_METRICS = [
    "subset_accuracy",
    "accuracy_micro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc_micro_known_values",
    "roc_auc_macro",
]
LABEL_METRICS = ["precision", "recall", "f1", "accuracy", "roc_auc"]

DATASET_CONFIG = {
    "tiltcheck": {
        "tfidf_prefix": "tfidf_tiltcheck",
        "bert_prefix": "bert_tiltcheck",
        "title": "TiltCheck labels",
    },
    "jigsaw": {
        "tfidf_prefix": "tfidf_jigsaw",
        "bert_prefix": "bert_jigsaw",
        "title": "Jigsaw labels",
    },
}


def find_run(prefix: str) -> str | None:
    # Select the latest completed metric report for a model prefix.
    exact = METRICS_DIR / f"{prefix}_summary_metrics.csv"
    candidates = list(METRICS_DIR.glob(f"{prefix}_epoch*_summary_metrics.csv"))
    if exact.is_file():
        candidates.append(exact)
    if not candidates:
        return None
    selected = max(candidates, key=lambda path: path.stat().st_mtime)
    return selected.name.removesuffix("_summary_metrics.csv")


def read_run(run_name: str) -> dict:
    # Load a model's saved summary, per-label metrics, and confusion counts.
    paths = {
        "summary": METRICS_DIR / f"{run_name}_summary_metrics.csv",
        "labels": METRICS_DIR / f"{run_name}_label_metrics.csv",
        "confusion": METRICS_DIR / f"{run_name}_confusion_matrices.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"The report for '{run_name}' is incomplete. Missing files:\n"
            + "\n".join(missing)
        )

    summary = pd.read_csv(paths["summary"])
    labels = pd.read_csv(paths["labels"])
    confusion = pd.read_csv(paths["confusion"])

    if summary.empty:
        raise ValueError(f"Summary report is empty: {paths['summary']}")
    if "label" not in labels or "label" not in confusion:
        raise ValueError(f"Expected a 'label' column in reports for {run_name}.")

    summary = summary.iloc[0].to_dict()
    return {
        "run_name": run_name,
        "summary": summary,
        "labels": labels,
        "confusion": confusion,
    }


def write_summary_comparison(dataset: str, tfidf: dict, bert: dict) -> pd.DataFrame:
    # Compare shared whole-test-set metrics side-by-side.
    rows = []
    for model_name, result in [("TF-IDF", tfidf), ("BERT", bert)]:
        summary = result["summary"]
        row = {"model": model_name, "run": result["run_name"]}
        for metric in SUMMARY_METRICS:
            row[metric] = pd.to_numeric(summary.get(metric, np.nan), errors="coerce")
        row["test_rows"] = pd.to_numeric(summary.get("rows", np.nan), errors="coerce")
        rows.append(row)

    comparison = pd.DataFrame(rows)
    out = METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_summary.csv"
    comparison.to_csv(out, index=False)
    return comparison


def write_label_comparison(dataset: str, tfidf: dict, bert: dict) -> pd.DataFrame:
    # Join precision, recall, F1, accuracy, and ROC-AUC for every label.
    frames = []
    for model_name, result in [("tfidf", tfidf), ("bert", bert)]:
        frame = result["labels"].copy()
        keep = [column for column in ["label", "support", "threshold"] + LABEL_METRICS if column in frame.columns]
        frame = frame[keep].copy()
        rename = {column: f"{column}_{model_name}" for column in frame.columns if column != "label"}
        frames.append(frame.rename(columns=rename))

    comparison = frames[0].merge(frames[1], on="label", how="outer", validate="one_to_one")
    out = METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_per_label.csv"
    comparison.to_csv(out, index=False)
    return comparison


def write_confusion_comparison(dataset: str, tfidf: dict, bert: dict) -> pd.DataFrame:
    # Keep raw TN, FP, FN, TP counts for both models in one table.
    frames = []
    for model_name, result in [("tfidf", tfidf), ("bert", bert)]:
        frame = result["confusion"].copy()
        required = {"label", "tn", "fp", "fn", "tp"}
        if not required.issubset(frame.columns):
            raise ValueError(
                f"Confusion report for {result['run_name']} must contain {sorted(required)}."
            )
        frame = frame[list(required)].copy()
        frame = frame.rename(columns={column: f"{column}_{model_name}" for column in ["tn", "fp", "fn", "tp"]})
        frames.append(frame)

    comparison = frames[0].merge(frames[1], on="label", how="outer", validate="one_to_one")
    out = METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_confusion.csv"
    comparison.to_csv(out, index=False)
    return comparison


def plot_summary(dataset: str, comparison: pd.DataFrame) -> None:
    # Plot the core aggregate scores on a common zero-to-one scale.
    display_metrics = [
        "accuracy_micro", "precision_micro", "recall_micro", "f1_micro",
        "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro",
    ]
    available = [metric for metric in display_metrics if metric in comparison.columns and comparison[metric].notna().any()]
    if not available:
        return

    x = np.arange(len(available))
    width = 0.36
    fig, ax = plt.subplots(figsize=(14, 6.5))
    for index, model in enumerate(["TF-IDF", "BERT"]):
        row = comparison.loc[comparison["model"] == model]
        if row.empty:
            continue
        values = pd.to_numeric(row.iloc[0][available], errors="coerce").to_numpy(dtype=float)
        ax.bar(x + (index - 0.5) * width, values, width, label=model)
        for xpos, value in zip(x + (index - 0.5) * width, values):
            if np.isfinite(value):
                ax.text(xpos, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=8, rotation=90)

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"TF-IDF vs BERT — {DATASET_CONFIG[dataset]['title']} (test metrics)")
    ax.set_xticks(x)
    ax.set_xticklabels([metric.replace("_", "\n") for metric in available], fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_summary.png", dpi=170)
    plt.close(fig)


def plot_per_label(dataset: str, comparison: pd.DataFrame) -> None:
    # Compare per-label F1, precision, and recall for both algorithms.
    metrics = [metric for metric in ["f1", "precision", "recall", "accuracy", "roc_auc"] if f"{metric}_tfidf" in comparison and f"{metric}_bert" in comparison]
    if comparison.empty or not metrics:
        return

    labels = comparison["label"].astype(str).tolist()
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(10, len(labels) * 1.35), 3.0 * len(metrics)), squeeze=False)
    x = np.arange(len(labels))
    width = 0.38

    for ax, metric in zip(axes.flat, metrics):
        tfidf_values = pd.to_numeric(comparison[f"{metric}_tfidf"], errors="coerce").to_numpy(dtype=float)
        bert_values = pd.to_numeric(comparison[f"{metric}_bert"], errors="coerce").to_numpy(dtype=float)
        ax.bar(x - width / 2, tfidf_values, width, label="TF-IDF")
        ax.bar(x + width / 2, bert_values, width, label="BERT")
        ax.set_title(metric.upper().replace("_", " "))
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()

    fig.suptitle(f"Per-label metric comparison — {DATASET_CONFIG[dataset]['title']}", y=1.002)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_per_label.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(dataset: str, tfidf: dict, bert: dict) -> None:
    # Render TF-IDF and BERT confusion matrices next to each other per label.
    tfidf_map = tfidf["confusion"].set_index("label").to_dict(orient="index")
    bert_map = bert["confusion"].set_index("label").to_dict(orient="index")
    labels = list(dict.fromkeys(list(tfidf_map) + list(bert_map)))
    if not labels:
        return

    fig, axes = plt.subplots(len(labels), 2, figsize=(10, max(3.0 * len(labels), 4.5)), squeeze=False)

    for row_index, label in enumerate(labels):
        matrices = []
        for lookup in (tfidf_map, bert_map):
            values = lookup.get(label)
            if values is None:
                matrix = None
            else:
                matrix = np.array([
                    [int(values.get("tn", 0)), int(values.get("fp", 0))],
                    [int(values.get("fn", 0)), int(values.get("tp", 0))],
                ])
            matrices.append(matrix)

        existing = [matrix for matrix in matrices if matrix is not None]
        vmax = max((int(matrix.max()) for matrix in existing), default=1)

        for col_index, (model_name, matrix) in enumerate(zip(["TF-IDF", "BERT"], matrices)):
            ax = axes[row_index, col_index]
            if matrix is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "No matrix available", ha="center", va="center")
                continue
            image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(vmax, 1))
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", color="black", fontsize=10)
            ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
            ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
            ax.set_title(f"{label} — {model_name}")

    fig.suptitle(f"Confusion matrices: TF-IDF vs BERT — {DATASET_CONFIG[dataset]['title']}", y=1.002)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_confusion_matrices.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def compare_dataset(dataset: str) -> bool:
    # Compare the latest completed TF-IDF and BERT evaluation reports.
    config = DATASET_CONFIG[dataset]
    tfidf_run = find_run(config["tfidf_prefix"])
    bert_run = find_run(config["bert_prefix"])

    if tfidf_run is None or bert_run is None:
        print(f"\n[SKIP] {dataset}: cannot compare yet.")
        if tfidf_run is None:
            print(f"  Missing TF-IDF metrics matching: {config['tfidf_prefix']}_summary_metrics.csv")
        if bert_run is None:
            print(f"  Missing BERT metrics matching: {config['bert_prefix']}_epoch*_summary_metrics.csv")
        print("  Train both models successfully first; comparison uses their saved test metrics.")
        return False

    tfidf = read_run(tfidf_run)
    bert = read_run(bert_run)
    tfidf_labels = set(tfidf["labels"]["label"].astype(str))
    bert_labels = set(bert["labels"]["label"].astype(str))
    if tfidf_labels != bert_labels:
        print(
            f"\n[ERROR] {dataset}: TF-IDF and BERT reports cover different labels.\n"
            f"  TF-IDF only: {sorted(tfidf_labels - bert_labels)}\n"
            f"  BERT only:   {sorted(bert_labels - tfidf_labels)}\n"
            "Retrain both models with the corrected schema before comparing."
        )
        return False
    tfidf_fingerprint = str(tfidf["summary"].get("test_text_sha256", "") or "")
    bert_fingerprint = str(bert["summary"].get("test_text_sha256", "") or "")
    if not tfidf_fingerprint or not bert_fingerprint:
        print(
            f"\n[ERROR] {dataset}: one or both metric reports predate test-text fingerprinting. "
            "Retrain/evaluate both models with the corrected scripts before comparing."
        )
        return False
    if tfidf_fingerprint != bert_fingerprint:
        print(
            f"\n[ERROR] {dataset}: TF-IDF and BERT were evaluated on different test texts. "
            "Comparison stopped to prevent an invalid model ranking. Retrain/evaluate both on the same split and row limit."
        )
        return False
    summary = write_summary_comparison(dataset, tfidf, bert)
    per_label = write_label_comparison(dataset, tfidf, bert)
    write_confusion_comparison(dataset, tfidf, bert)
    plot_summary(dataset, summary)
    plot_per_label(dataset, per_label)
    plot_confusion_matrices(dataset, tfidf, bert)

    tfidf_rows = pd.to_numeric(tfidf["summary"].get("rows", np.nan), errors="coerce")
    bert_rows = pd.to_numeric(bert["summary"].get("rows", np.nan), errors="coerce")

    print(f"\n=== {dataset.upper()} COMPARISON ===")
    print(f"TF-IDF run: {tfidf_run} (test rows={tfidf_rows})")
    print(f"BERT run:   {bert_run} (test rows={bert_rows})")
    print("\nAggregate metrics:")
    columns_to_show = ["model", "test_rows", "accuracy_micro", "precision_micro", "recall_micro", "f1_micro", "f1_macro", "roc_auc_macro"]
    print(summary[[column for column in columns_to_show if column in summary.columns]].round(4).to_string(index=False))

    if pd.notna(tfidf_rows) and pd.notna(bert_rows) and tfidf_rows != bert_rows:
        print(
            "\nWARNING: TF-IDF and BERT were evaluated on different numbers of test rows. "
            "For a fair comparison, retrain/evaluate both on the same complete test split; "
            "a BERT run using --limit is not directly comparable to a full-data TF-IDF run."
        )

    print("\nSaved outputs:")
    for path in [
        METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_summary.csv",
        METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_per_label.csv",
        METRICS_DIR / f"comparison_tfidf_vs_bert_{dataset}_confusion.csv",
        PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_summary.png",
        PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_per_label.png",
        PLOTS_DIR / f"comparison_tfidf_vs_bert_{dataset}_confusion_matrices.png",
    ]:
        print(f"  {path.relative_to(ROOT)}")

    return True


def main() -> None:
    # Generate comparisons after the individual model training runs finish.
    parser = argparse.ArgumentParser(description="Compare saved TF-IDF and BERT test metrics and confusion matrices.")
    parser.add_argument("--dataset", choices=["tiltcheck", "jigsaw", "both"], default="tiltcheck")
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = list(DATASET_CONFIG) if args.dataset == "both" else [args.dataset]
    success_count = sum(compare_dataset(dataset) for dataset in datasets)

    if success_count == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
