from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
PROCESSED_DIR = OUTPUT_DIR / "processed"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = ROOT / "models"

# The Jigsaw labels keep the dataset's own column names (Jigsaw Unintended Bias train.csv); nothing is renamed.
JIGSAW_BASE_LABELS = ["target", "severe_toxicity", "obscene", "identity_attack", "insult", "threat"]
JIGSAW_LABELS = JIGSAW_BASE_LABELS  # Component training uses only these six original labels.
JIGSAW_SCORE_CUTOFF = 0.5  # The original columns are annotator-fraction scores (0..1); score >= 0.5 -> 1 (the competition's own toxic rule).
TILTCHECK_MODEL_LABELS = ["tilt", "griefing"]
TILTCHECK_LABELS = TILTCHECK_MODEL_LABELS  # Standalone TiltCheck training excludes clean.
HARMFUL_LABELS = JIGSAW_BASE_LABELS + TILTCHECK_MODEL_LABELS  # the eight original harmful labels, kept as-is
COMBINED_LABELS = HARMFUL_LABELS + ["clean"]
TEXT_CANDIDATES = ["text", "comment_text", "comment", "message"]


def jigsaw_binary_labels(frame: pd.DataFrame, cutoff: float = JIGSAW_SCORE_CUTOFF) -> tuple[pd.DataFrame, pd.Series]:
    """Binary 0/1 version of the original Jigsaw score columns, with the original column names kept.

    Returns (labels, usable). `usable` is False for rows whose score is missing or outside 0..1; callers drop those rows.
    """
    scores = frame[JIGSAW_BASE_LABELS].apply(pd.to_numeric, errors="coerce")
    usable = scores.notna().all(axis=1) & scores.ge(0).all(axis=1) & scores.le(1).all(axis=1)
    labels = (scores >= cutoff).astype("int8")
    return labels, usable


def derive_clean(harmful) -> np.ndarray:
    """Final clean rule: clean = 1 only when every harmful label (all eight combined) is 0.

    `harmful` is a DataFrame/array of 0/1 values, one column per harmful label (any subset or all eight).
    It is the single place where the rule lives; clean is never trained as a label.
    """
    values = np.asarray(harmful)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return (values.sum(axis=1) == 0).astype(int)


def ensure_dirs() -> None:
    for path in (PROCESSED_DIR, METRICS_DIR, PLOTS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def first_text_column(frame: pd.DataFrame) -> str:
    for column in TEXT_CANDIDATES:
        if column in frame.columns:
            return column
    raise ValueError(f"No text column found. Expected one of: {TEXT_CANDIDATES}")


def find_original_jigsaw_csv(folder: Path | None = None) -> Path | None:
    # Find the actual original labelled Jigsaw file by its schema, not by filename alone.
    folder = folder or (DATA_DIR / "jigsaw")
    if not folder.exists():
        return None

    supported_suffixes = (".csv", ".csv.zip", ".csv.gz", ".zip", ".gz")
    candidates = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.name.lower().endswith(supported_suffixes)
    )
    if not candidates:
        return None

    required = set(JIGSAW_BASE_LABELS)
    valid = []
    inspected = []
    for path in candidates:
        try:
            columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
            normalized = {str(column).replace("\ufeff", "").strip().lower() for column in columns}
            text_found = any(column in normalized for column in TEXT_CANDIDATES)
            inspected.append((path, sorted(normalized)))
            if text_found and required.issubset(normalized):
                valid.append(path)
        except Exception as exc:
            inspected.append((path, [f"could not read header: {type(exc).__name__}"]))

    # Always prefer the conventional root path when it is genuinely the labelled source.
    conventional = folder / "train.csv"
    if conventional in valid:
        return conventional

    # If the user extracted a competition archive into a subfolder, choose that train file.
    named_train = [path for path in valid if path.name.lower() in {"train.csv", "train.csv.zip", "train.csv.gz"}]
    if len(named_train) == 1:
        return named_train[0]
    if len(valid) == 1:
        return valid[0]
    if len(valid) > 1:
        choices = "\n".join(f"  - {path.relative_to(folder)}" for path in valid)
        raise ValueError(
            "Multiple files with the original Jigsaw label schema were found under "
            f"{folder}. Keep the intended labelled training file as data/jigsaw/train.csv "
            "or remove extra labelled copies, then rerun. Candidates:\n" + choices
        )

    # Do not rename columns or convert an unrelated schema into Jigsaw labels.
    detail_lines = []
    for path, columns in inspected:
        name = path.relative_to(folder)
        if columns and str(columns[0]).startswith("could not read header"):
            detail_lines.append(f"  - {name}: {columns[0]}")
            continue
        missing = [label for label in JIGSAW_BASE_LABELS if label not in columns]
        problems = []
        if not any(column in columns for column in TEXT_CANDIDATES):
            problems.append("no text column")
        if missing:
            problems.append("missing label columns: " + ", ".join(missing))
        detail_lines.append(f"  - {name}: " + ("; ".join(problems) if problems else "unexpected schema"))
    raise ValueError(
        "No file with the original labelled Jigsaw schema was found under "
        f"{folder}. The source must contain the text column and all six original label columns. "
        f"Required columns: a text column (comment_text) and {', '.join(JIGSAW_BASE_LABELS)}. "
        "The files checked were:\n" + "\n".join(detail_lines)
    )


def load_split(dataset: str, split: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{dataset}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python scripts/02_prepare_data.py")
    frame = pd.read_csv(path)
    if "text" not in frame.columns:
        raise ValueError(f"Expected a 'text' column in {path}")
    return frame


def label_array(frame: pd.DataFrame, labels: list[str]) -> np.ndarray:
    for label in labels:
        if label not in frame.columns:
            raise ValueError(f"Prepared data is missing label column: {label}")
    return frame[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _positive_probability(estimator, matrix) -> np.ndarray:
    probabilities = estimator.predict_proba(matrix)
    classes = list(estimator.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(matrix.shape[0], dtype=float)


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray, labels: list[str]) -> list[float]:
    thresholds = []
    candidates = np.arange(0.10, 0.901, 0.025)
    for index, _label in enumerate(labels):
        valid = np.isfinite(y_true[:, index])
        truth = y_true[valid, index].astype(int)
        probabilities = y_prob[valid, index]
        if len(truth) == 0 or len(np.unique(truth)) < 2:
            thresholds.append(0.5)
            continue
        best_threshold, best_f1 = 0.5, -1.0
        for threshold in candidates:
            score = f1_score(truth, (probabilities >= threshold).astype(int), zero_division=0)
            if score > best_f1:
                best_threshold, best_f1 = float(threshold), float(score)
        thresholds.append(best_threshold)
    return thresholds


def write_evaluation(
    run_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float],
    labels: list[str],
    evaluation_frame: pd.DataFrame | None = None,
) -> dict:
    # Component metrics cover only labels trained by that component; clean is added by the final ensemble only.
    ensure_dirs()
    known = np.isfinite(y_true)
    safe_truth = np.nan_to_num(y_true, nan=0).astype(int)
    y_pred = (y_prob >= np.asarray(thresholds, dtype=float)).astype(int)
    label_rows = []
    confusion_rows = []
    report_rows = []
    auc_values = []

    for idx, label in enumerate(labels):
        valid = known[:, idx]
        truth = safe_truth[valid, idx]
        pred = y_pred[valid, idx]
        prob = y_prob[valid, idx]
        if len(truth):
            precision = precision_score(truth, pred, zero_division=0)
            recall = recall_score(truth, pred, zero_division=0)
            f1 = f1_score(truth, pred, zero_division=0)
            accuracy = accuracy_score(truth, pred)
            auc = float(roc_auc_score(truth, prob)) if len(np.unique(truth)) == 2 else np.nan
            if np.isfinite(auc):
                auc_values.append(auc)
            cm = confusion_matrix(truth, pred, labels=[0, 1])
        else:
            precision = recall = f1 = accuracy = auc = np.nan
            cm = np.zeros((2, 2), dtype=int)
        label_rows.append({
            "label": label, "support": int(valid.sum()), "threshold": float(thresholds[idx]),
            "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy, "roc_auc": auc,
        })
        confusion_rows.append({
            "label": label, "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        })
        if len(truth):
            label_report = classification_report(truth, pred, labels=[0, 1], output_dict=True, zero_division=0)
            for class_name in ("0", "1"):
                record = label_report.get(class_name, {})
                report_rows.append({
                    "label": label, "class": class_name, "precision": record.get("precision", 0.0),
                    "recall": record.get("recall", 0.0), "f1": record.get("f1-score", 0.0),
                    "support": record.get("support", 0),
                })

    flattened_truth = safe_truth[known]
    flattened_pred = y_pred[known]
    flattened_prob = y_prob[known]
    row_exact = []
    for row_idx in range(len(y_true)):
        row_known = known[row_idx]
        if row_known.any():
            row_exact.append(bool(np.array_equal(safe_truth[row_idx, row_known], y_pred[row_idx, row_known])))
    overall_auc = float(roc_auc_score(flattened_truth, flattened_prob)) if len(np.unique(flattened_truth)) == 2 else np.nan
    test_fingerprint = ""
    if evaluation_frame is not None and "text" in evaluation_frame.columns:
        import hashlib
        normalized_texts = evaluation_frame["text"].fillna("").astype(str).tolist()
        # Order-independent hash lets the comparison script confirm the same test texts were scored.
        test_fingerprint = hashlib.sha256("\n".join(sorted(normalized_texts)).encode("utf-8")).hexdigest()
    summary = {
        "run": run_name,
        "test_text_sha256": test_fingerprint,
        "rows": int(len(y_true)),
        "known_label_values": int(known.sum()),
        "subset_accuracy": float(np.mean(row_exact)) if row_exact else np.nan,
        "accuracy_micro": float(accuracy_score(flattened_truth, flattened_pred)) if len(flattened_truth) else np.nan,
        "precision_micro": float(precision_score(flattened_truth, flattened_pred, zero_division=0)) if len(flattened_truth) else np.nan,
        "recall_micro": float(recall_score(flattened_truth, flattened_pred, zero_division=0)) if len(flattened_truth) else np.nan,
        "f1_micro": float(f1_score(flattened_truth, flattened_pred, zero_division=0)) if len(flattened_truth) else np.nan,
        "precision_macro": float(np.nanmean([r["precision"] for r in label_rows])) if label_rows else np.nan,
        "recall_macro": float(np.nanmean([r["recall"] for r in label_rows])) if label_rows else np.nan,
        "f1_macro": float(np.nanmean([r["f1"] for r in label_rows])) if label_rows else np.nan,
        "roc_auc_micro_known_values": overall_auc,
        "roc_auc_macro": float(np.mean(auc_values)) if auc_values else np.nan,
    }
    pd.DataFrame([summary]).to_csv(METRICS_DIR / f"{run_name}_summary_metrics.csv", index=False)
    pd.DataFrame(label_rows).to_csv(METRICS_DIR / f"{run_name}_label_metrics.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(METRICS_DIR / f"{run_name}_confusion_matrices.csv", index=False)
    pd.DataFrame(report_rows).to_csv(METRICS_DIR / f"{run_name}_classification_report.csv", index=False)
    _plot_confusion_matrices(run_name, confusion_rows, labels)
    _plot_metric_summary(run_name, label_rows)
    _plot_roc_curves(run_name, safe_truth, y_prob, known, labels)

    print(f"\n=== {run_name}: test metrics ===")
    print(pd.DataFrame([summary]).to_string(index=False))
    print("\nPer-label metrics:")
    print(pd.DataFrame(label_rows).round(4).to_string(index=False))
    print(f"\nConfusion matrices (TN, FP, FN, TP): {METRICS_DIR / (run_name + '_confusion_matrices.csv')}")
    print(f"Metric and ROC plots saved under: {PLOTS_DIR}")
    return summary


def _plot_confusion_matrices(run_name: str, rows: list[dict], labels: list[str]) -> None:
    count = len(labels)
    columns = min(3, count)
    rows_count = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows_count, columns, figsize=(4 * columns, 3.4 * rows_count), squeeze=False)
    row_map = {item["label"]: item for item in rows}
    for index, label in enumerate(labels):
        axis = axes[index // columns][index % columns]
        item = row_map[label]
        matrix = np.array([[item["tn"], item["fp"]], [item["fn"], item["tp"]]])
        axis.imshow(matrix, cmap="Blues")
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha="center", va="center")
        axis.set_title(label)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_xticks([0, 1], ["0", "1"])
        axis.set_yticks([0, 1], ["0", "1"])
    for index in range(count, rows_count * columns):
        axes[index // columns][index % columns].axis("off")
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / f"{run_name}_confusion_matrices.png", dpi=160)
    plt.close(figure)


def _plot_metric_summary(run_name: str, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows).set_index("label")
    figure, axis = plt.subplots(figsize=(max(8, len(frame) * 1.1), 5))
    frame[["precision", "recall", "f1"]].plot(kind="bar", ax=axis)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title(f"{run_name}: per-label precision, recall and F1")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / f"{run_name}_metric_summary.png", dpi=160)
    plt.close(figure)


def _plot_roc_curves(run_name: str, y_true: np.ndarray, y_prob: np.ndarray, known: np.ndarray, labels: list[str]) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    lines = 0
    for idx, label in enumerate(labels):
        valid = known[:, idx]
        truth = y_true[valid, idx]
        if len(np.unique(truth)) < 2:
            continue
        false_positive, true_positive, _ = roc_curve(truth, y_prob[valid, idx])
        auc = roc_auc_score(truth, y_prob[valid, idx])
        axis.plot(false_positive, true_positive, label=f"{label} (AUC={auc:.3f})")
        lines += 1
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title(f"{run_name}: ROC curves")
    if lines:
        axis.legend(loc="lower right", fontsize=8)
    else:
        axis.text(0.5, 0.5, "ROC AUC unavailable: each label needs both classes", ha="center")
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / f"{run_name}_roc_curves.png", dpi=160)
    plt.close(figure)


def train_tfidf(
    dataset: str,
    labels: list[str],
    run_name: str,
    max_features: int = 150000,
    max_rows: int | None = None,
) -> None:
    import joblib
    import time

    ensure_dirs()
    print(f"[{run_name}] Starting TF-IDF training.", flush=True)
    print(f"[{run_name}] Loading prepared train/validation/test splits...", flush=True)
    train_frame = load_split(dataset, "train")
    val_frame = load_split(dataset, "validation")
    test_frame = load_split(dataset, "test")

    # Optional per-split row cap makes a quick smoke test possible on limited RAM.
    if max_rows is not None:
        if max_rows < 1:
            raise ValueError("max_rows must be a positive integer.")
        train_frame = train_frame.sample(n=min(max_rows, len(train_frame)), random_state=42).reset_index(drop=True)
        val_frame = val_frame.sample(n=min(max_rows, len(val_frame)), random_state=42).reset_index(drop=True)
        test_frame = test_frame.sample(n=min(max_rows, len(test_frame)), random_state=42).reset_index(drop=True)
        print(
            f"[{run_name}] QUICK-TEST MODE: capped each split at {max_rows:,} rows. "
            "Do not treat these metrics as the full-dataset result.",
            flush=True,
        )

    print(
        f"[{run_name}] Rows: train={len(train_frame):,}, "
        f"validation={len(val_frame):,}, test={len(test_frame):,}; "
        f"TF-IDF max_features={max_features:,}.",
        flush=True,
    )
    y_train = label_array(train_frame, labels)
    y_val = label_array(val_frame, labels)
    y_test = label_array(test_frame, labels)
    text_train = train_frame["text"].fillna("").astype(str)
    text_val = val_frame["text"].fillna("").astype(str)
    text_test = test_frame["text"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2), min_df=2,
        max_features=max_features, sublinear_tf=True, max_df=0.99,
    )
    started = time.time()
    print(f"[{run_name}] Fitting TF-IDF vocabulary on training text; this may take a while...", flush=True)
    try:
        x_train = vectorizer.fit_transform(text_train)
        print(
            f"[{run_name}] Train matrix ready: {x_train.shape[0]:,} rows x "
            f"{x_train.shape[1]:,} features ({time.time() - started:.1f}s).",
            flush=True,
        )
        print(f"[{run_name}] Transforming validation and test text...", flush=True)
        x_val = vectorizer.transform(text_val)
        x_test = vectorizer.transform(text_test)
    except MemoryError as exc:
        raise MemoryError(
            "TF-IDF ran out of memory. Retry script 03 with --max-features 20000 "
            "and --max-rows 50000, then increase gradually."
        ) from exc

    print(
        f"[{run_name}] Matrices ready: validation={x_val.shape}, test={x_test.shape}. "
        f"Elapsed={time.time() - started:.1f}s.",
        flush=True,
    )
    estimators = {}
    for idx, label in enumerate(labels):
        known = np.isfinite(y_train[:, idx])
        target = y_train[known, idx].astype(int)
        if not len(target):
            warnings.warn(f"Skipping {label}: no observed training labels")
            continue
        print(f"[{run_name}] Training label {idx + 1}/{len(labels)}: {label}...", flush=True)
        if len(np.unique(target)) < 2:
            estimator = DummyClassifier(strategy="constant", constant=int(target[0]))
        else:
            estimator = LogisticRegression(
                class_weight="balanced", max_iter=1000, solver="liblinear", random_state=42,
            )
        estimator.fit(x_train[known], target)
        estimators[label] = estimator
        print(f"[{run_name}] Finished label: {label} ({int(known.sum()):,} labelled rows)", flush=True)

    missing_estimators = [label for label in labels if label not in estimators]
    if missing_estimators:
        raise ValueError(f"Could not train estimators for labels: {missing_estimators}")

    print(f"[{run_name}] Tuning thresholds on validation split...", flush=True)
    val_prob = np.column_stack([_positive_probability(estimators[label], x_val) for label in labels])
    thresholds = tune_thresholds(y_val, val_prob, labels)
    print(f"[{run_name}] Evaluating the held-out test split...", flush=True)
    test_prob = np.column_stack([_positive_probability(estimators[label], x_test) for label in labels])
    write_evaluation(
        run_name, y_test, test_prob, thresholds, labels,
        evaluation_frame=test_frame,
    )

    model_dir = MODELS_DIR / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump({
        "vectorizer": vectorizer, "estimators": estimators, "labels": labels,
        "thresholds": thresholds, "model_type": "tfidf-logistic-regression", "run_name": run_name,
        "dataset": dataset, "schema_version": 2,
    }, model_path, compress=3)
    print(f"[{run_name}] Saved model: {model_path}", flush=True)


def predict_tfidf_text(text: str, model_name: str) -> pd.DataFrame:
    # Return only outputs learned by this component; clean belongs to final ensemble prediction.
    import joblib

    model_path = MODELS_DIR / model_name / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first.")
    bundle = joblib.load(model_path)
    if bundle.get("schema_version") != 2:
        raise RuntimeError(
            f"The saved model {model_path} was trained with an older label schema. "
            "Re-run scripts/02_prepare_data.py and retrain its component model."
        )
    vectorizer, estimators = bundle["vectorizer"], bundle["estimators"]
    labels, thresholds = list(bundle["labels"]), np.asarray(bundle["thresholds"], dtype=float)
    matrix = vectorizer.transform([text])
    probabilities = np.asarray([
        _positive_probability(estimators[label], matrix)[0] for label in labels
    ], dtype=float)
    predicted = (probabilities >= thresholds).astype(int)
    return pd.DataFrame({
        "label": labels,
        "probability": probabilities,
        "predicted": predicted,
    })
