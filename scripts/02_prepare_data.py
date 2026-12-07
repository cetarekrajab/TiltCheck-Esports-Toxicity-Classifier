from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    JIGSAW_BASE_LABELS,
    JIGSAW_LABELS,
    TEXT_CANDIDATES,
    TILTCHECK_LABELS,
    derive_clean,
    ensure_dirs,
    first_text_column,
    find_original_jigsaw_csv,
    jigsaw_binary_labels,
)

RANDOM_STATE = 42
SPLIT_RATIOS = {"train": 0.75, "validation": 0.10, "test": 0.15}


def _clean_text(value: object) -> str:
    # Normalize whitespace and case for duplicate-group splitting.
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def find_input(folder: Path, preferred_name: str) -> Path | None:
    # Prefer the named source file when multiple CSVs are in the directory.
    files = sorted(path for path in folder.glob("*.csv") if path.is_file())
    if not files:
        return None
    return next((path for path in files if path.name.lower() == preferred_name.lower()), files[0])


def to_binary_labels(frame: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    # Require binary 0/1 labels instead of silently thresholding unrelated score columns.
    result = pd.DataFrame(index=frame.index)
    for label in labels:
        if label not in frame.columns:
            raise ValueError(
                f"Required label '{label}' is missing. Found columns: {list(frame.columns)}"
            )
        values = pd.to_numeric(frame[label], errors="coerce")
        invalid = values.isna() | ~values.isin([0, 1])
        if invalid.any():
            examples = frame.loc[invalid, label].head(5).tolist()
            raise ValueError(
                f"Label '{label}' must contain only binary 0/1 values with no missing values. "
                f"Invalid examples: {examples}"
            )
        result[label] = values.astype("int8")
    return result


def split_and_save(frame: pd.DataFrame, dataset_name: str) -> dict[str, pd.DataFrame]:
    # Keep duplicate normalized texts in the same partition to prevent text leakage.
    frame = frame.reset_index(drop=True).copy()
    if len(frame) < 4:
        raise ValueError(f"Not enough non-empty rows to split '{dataset_name}' ({len(frame)} rows).")

    groups = frame["text"].map(_clean_text)
    if groups.nunique() < 3:
        raise ValueError(f"'{dataset_name}' needs at least three distinct normalized texts to split safely.")

    first_split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_idx, temporary_idx = next(first_split.split(frame, groups=groups))
    train_frame = frame.iloc[train_idx].copy()
    temporary = frame.iloc[temporary_idx].copy()
    temporary_groups = groups.iloc[temporary_idx]

    second_split = GroupShuffleSplit(n_splits=1, test_size=0.60, random_state=RANDOM_STATE)
    validation_rel_idx, test_rel_idx = next(second_split.split(temporary, groups=temporary_groups))
    validation_frame = temporary.iloc[validation_rel_idx].copy()
    test_frame = temporary.iloc[test_rel_idx].copy()

    splits = {
        "train": train_frame.reset_index(drop=True),
        "validation": validation_frame.reset_index(drop=True),
        "test": test_frame.reset_index(drop=True),
    }

    split_groups = {
        name: set(part["text"].map(_clean_text))
        for name, part in splits.items()
    }
    if (split_groups["train"] & split_groups["validation"] or
            split_groups["train"] & split_groups["test"] or
            split_groups["validation"] & split_groups["test"]):
        raise RuntimeError(f"Normalized text leakage detected between {dataset_name} splits.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, split_frame in splits.items():
        split_frame.to_csv(PROCESSED_DIR / f"{dataset_name}_{split_name}.csv", index=False)

    total = len(frame)
    print(f"\n{dataset_name.upper()} split summary (duplicate texts grouped; seed={RANDOM_STATE})", flush=True)
    for split_name, split_frame in splits.items():
        print(f"{split_name}: {len(split_frame):,} rows ({len(split_frame) / total:.2%})", flush=True)
    print("Normalized text overlap between splits: 0", flush=True)
    return splits


def _remove_stale_jigsaw_and_combined_outputs() -> None:
    # Remove prepared Jigsaw and prediction-interface files before rebuilding them.
    for name in (
        "jigsaw_prepared.csv", "jigsaw_train.csv", "jigsaw_validation.csv", "jigsaw_test.csv",
        "combined_prepared.csv", "combined_train.csv", "combined_validation.csv", "combined_test.csv",
    ):
        path = PROCESSED_DIR / name
        if path.is_file():
            path.unlink()


def _archive_legacy_jigsaw_artifacts(force_reports: bool = False) -> None:
    # Move models and metrics from old label schemas aside instead of silently reusing them.
    import json
    import joblib

    archive_root = MODELS_DIR / "legacy_jigsaw_backup"
    legacy_model_archived = False
    expected_labels = set(JIGSAW_BASE_LABELS)
    for name in ("tfidf_jigsaw", "bert_jigsaw"):
        model_dir = MODELS_DIR / name
        if not model_dir.exists():
            continue
        metadata_path = model_dir / "metadata.json"
        bundle_path = model_dir / "model.joblib"
        schema_version = None
        saved_labels: set[str] = set()
        try:
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                schema_version = metadata.get("schema_version")
                saved_labels = set(metadata.get("labels", []))
            elif bundle_path.is_file():
                bundle = joblib.load(bundle_path)
                schema_version = bundle.get("schema_version")
                saved_labels = set(bundle.get("labels", []))
        except Exception:
            schema_version = None
        if schema_version != 2 or saved_labels != expected_labels:
            archive_root.mkdir(parents=True, exist_ok=True)
            destination = archive_root / name
            if destination.exists():
                suffix = 2
                while (archive_root / f"{name}_{suffix}").exists():
                    suffix += 1
                destination = archive_root / f"{name}_{suffix}"
            shutil.move(str(model_dir), str(destination))
            legacy_model_archived = True
            print(f"Archived old/incompatible Jigsaw model to: {destination}", flush=True)

    # Preserve current reports when the same compatible models are already up to date.
    legacy_run_names: set[str] = set()
    if METRICS_DIR.exists():
        for summary in list(METRICS_DIR.glob("tfidf_jigsaw*_summary_metrics.csv")) + list(METRICS_DIR.glob("bert_jigsaw*_summary_metrics.csv")):
            if force_reports or legacy_model_archived:
                legacy_run_names.add(summary.name.removesuffix("_summary_metrics.csv"))
                continue
            try:
                summary_frame = pd.read_csv(summary, nrows=1)
                fingerprint_value = summary_frame.iloc[0].get("test_text_sha256", "")
                has_fingerprint = (
                    "test_text_sha256" in summary_frame.columns
                    and pd.notna(fingerprint_value)
                    and str(fingerprint_value).strip().lower() not in {"", "nan"}
                )
            except Exception:
                has_fingerprint = False
            if not has_fingerprint:
                legacy_run_names.add(summary.name.removesuffix("_summary_metrics.csv"))

        for run_name in sorted(legacy_run_names):
            for report in METRICS_DIR.glob(f"{run_name}_*.csv"):
                archive_metrics = METRICS_DIR / "legacy_jigsaw_backup"
                archive_metrics.mkdir(parents=True, exist_ok=True)
                shutil.move(str(report), str(archive_metrics / report.name))

        if force_reports or legacy_model_archived or legacy_run_names:
            # Comparison files from older reports may not describe the currently selected schema.
            for report in METRICS_DIR.glob("comparison_tfidf_vs_bert_jigsaw_*.csv"):
                archive_metrics = METRICS_DIR / "legacy_jigsaw_backup"
                archive_metrics.mkdir(parents=True, exist_ok=True)
                shutil.move(str(report), str(archive_metrics / report.name))
            for plot in PLOTS_DIR.glob("comparison_tfidf_vs_bert_jigsaw_*.png"):
                plot.unlink()
            for plot in list(PLOTS_DIR.glob("tfidf_jigsaw_*.png")) + list(PLOTS_DIR.glob("bert_jigsaw_*.png")):
                plot.unlink()


def prepare_extracted() -> dict[str, pd.DataFrame]:
    # Prepare only the independent TiltCheck labels; clean is reserved for the final ensemble prediction.
    path = find_input(DATA_DIR / "extracted", "extracted_data.csv")
    if path is None:
        raise FileNotFoundError("Place the extracted labelled CSV in data/extracted/.")

    print(f"\nLoading extracted dataset: {path}", flush=True)
    raw = pd.read_csv(path, low_memory=False)
    raw.columns = [str(column).replace("\ufeff", "").strip().lower() for column in raw.columns]
    text_column = first_text_column(raw)
    missing = sorted({"tilt", "griefing"}.difference(raw.columns))
    if missing:
        raise ValueError(f"Extracted dataset is missing required labels: {missing}. Found: {list(raw.columns)}")

    text = raw[text_column].fillna("").astype(str).str.strip()
    valid_mask = text.ne("")
    raw_valid = raw.loc[valid_mask].reset_index(drop=True)
    clean_text = text.loc[valid_mask].reset_index(drop=True)

    labels = to_binary_labels(raw_valid, ["tilt", "griefing"])

    # The file's own `clean` column is never trained on. Audit it against the final clean rule:
    # a text with tilt=1 or griefing=1 can never be clean, so clean=1 on such a row is a contradiction.
    if "clean" in raw_valid.columns:
        original_clean = pd.to_numeric(raw_valid["clean"], errors="coerce")
        rule_clean = pd.Series(derive_clean(labels[TILTCHECK_LABELS]), index=labels.index)
        contradictions = int(((original_clean == 1) & (rule_clean == 0)).sum())
        print(
            f"Audit: the extracted file's own 'clean' column contradicts the clean rule on {contradictions:,} of "
            f"{len(raw_valid):,} rows (clean=1 while tilt or griefing is 1). It is ignored; tilt and griefing are kept "
            "exactly as labelled and clean is derived only in the final combined prediction.",
            flush=True,
        )

    frame = pd.DataFrame({"text": clean_text})
    frame["tilt"] = labels["tilt"].to_numpy()
    frame["griefing"] = labels["griefing"].to_numpy()
    frame = frame[["text"] + TILTCHECK_LABELS].copy()
    frame["source"] = "extracted"
    frame.to_csv(PROCESSED_DIR / "extracted_prepared.csv", index=False)
    print(f"Prepared extracted data: {len(frame):,} rows", flush=True)
    return split_and_save(frame, "extracted")


def prepare_jigsaw() -> dict[str, pd.DataFrame] | None:
    # Select the source by original label schema, including extracted subfolders and train.csv.zip.
    try:
        path = find_original_jigsaw_csv(DATA_DIR / "jigsaw")
    except ValueError:
        _remove_stale_jigsaw_and_combined_outputs()
        raise
    if path is None:
        _remove_stale_jigsaw_and_combined_outputs()
        print("No original labelled Jigsaw training file was found under data/jigsaw/. Jigsaw splits were not generated.", flush=True)
        return None

    print(f"\nLoading original Jigsaw dataset: {path}", flush=True)
    # Read only the text and label columns; the full file has dozens of identity/annotation columns and millions of rows.
    wanted = set(TEXT_CANDIDATES) | set(JIGSAW_BASE_LABELS)
    raw = pd.read_csv(
        path, low_memory=False, encoding="utf-8-sig",
        usecols=lambda column: str(column).replace("\ufeff", "").strip().lower() in wanted,
    )
    raw.columns = [str(column).replace("\ufeff", "").strip().lower() for column in raw.columns]
    text_column = first_text_column(raw)
    missing = sorted(set(JIGSAW_BASE_LABELS).difference(raw.columns))
    if missing:
        _remove_stale_jigsaw_and_combined_outputs()
        raise RuntimeError(
            f"Selected Jigsaw source {path} failed the original-label schema check: {missing}."
        )

    # The original columns keep their names; their 0..1 annotator scores become 0/1 (score >= 0.5).
    labels, usable = jigsaw_binary_labels(raw)
    text = raw[text_column].fillna("").astype(str).str.strip()
    valid_mask = text.ne("") & usable
    dropped = int((~valid_mask).sum())
    if dropped:
        print(f"Dropped {dropped:,} rows with empty text or a missing/out-of-range label score.", flush=True)
    frame = pd.DataFrame({"text": text.loc[valid_mask].reset_index(drop=True)})
    labels = labels.loc[valid_mask].reset_index(drop=True)

    for label in JIGSAW_BASE_LABELS:
        frame[label] = labels[label].to_numpy()
    frame = frame[["text"] + JIGSAW_LABELS].copy()
    frame["source"] = "jigsaw"
    for label in JIGSAW_BASE_LABELS:
        positives = int(frame[label].sum())
        warning = "  <-- very few positives; metrics for this label will be unreliable" if positives < 100 else ""
        print(f"  {label}: {positives:,} positive ({100 * positives / max(1, len(frame)):.2f}%){warning}", flush=True)

    _archive_legacy_jigsaw_artifacts()
    frame.to_csv(PROCESSED_DIR / "jigsaw_prepared.csv", index=False)
    print(f"Prepared original Jigsaw data: {len(frame):,} rows; trained labels are the six original columns under their own names. Clean is reserved for final ensemble prediction.", flush=True)
    return split_and_save(frame, "jigsaw")


def write_split_manifest(split_sets: dict[str, dict[str, pd.DataFrame] | None]) -> None:
    # Record observed split sizes; percentages may vary slightly when duplicate text groups are kept together.
    rows = []
    for dataset_name, splits in split_sets.items():
        if not splits:
            continue
        total = sum(len(part) for part in splits.values())
        for split_name in ("train", "validation", "test"):
            count = len(splits[split_name])
            rows.append({
                "dataset": dataset_name,
                "split": split_name,
                "rows": count,
                "percentage": round(100 * count / total, 4) if total else 0.0,
                "target_percentage": 100 * SPLIT_RATIOS[split_name],
                "random_state": RANDOM_STATE,
                "duplicate_texts_kept_in_same_split": True,
            })
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PROCESSED_DIR / "split_summary.csv", index=False)


def main() -> None:
    # Prepare each source independently; there are no merged-dataset training splits.
    ensure_dirs()
    for stale_combined in PROCESSED_DIR.glob("combined_*.csv"):
        stale_combined.unlink()
    extracted_splits = prepare_extracted()
    jigsaw_splits = prepare_jigsaw()
    split_sets = {"extracted": extracted_splits}
    if jigsaw_splits is not None:
        split_sets["jigsaw"] = jigsaw_splits
    write_split_manifest(split_sets)

    note = (
        "Source datasets are split independently. Target ratios: 75% train, 10% validation, 15% test. "
        "Exact normalized text duplicates are grouped to avoid cross-split leakage. Seed: 42. "
        "No combined dataset is created or used for model training. Clean is added only by the final combined prediction rule."
    )
    if jigsaw_splits is None:
        note += " Jigsaw splits await data/jigsaw/train.csv."
    (PROCESSED_DIR / "README.txt").write_text(note + "\n", encoding="utf-8")
    print(f"\nSplit summary saved to: {PROCESSED_DIR / 'split_summary.csv'}", flush=True)
    print(f"Prepared data saved under: {PROCESSED_DIR}", flush=True)


if __name__ == "__main__":
    main()
