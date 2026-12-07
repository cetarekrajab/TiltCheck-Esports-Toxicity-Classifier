from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA_DIR, OUTPUT_DIR, TEXT_CANDIDATES, JIGSAW_BASE_LABELS, JIGSAW_SCORE_CUTOFF,
    derive_clean, ensure_dirs, find_original_jigsaw_csv, first_text_column, jigsaw_binary_labels,
)

EDA_DIR = OUTPUT_DIR / "eda_plots"


def normalize_headers(frame: pd.DataFrame) -> pd.DataFrame:
    # Normalize header whitespace, byte-order marks, and case for reliable column matching.
    frame = frame.copy()
    frame.columns = [str(column).replace("\ufeff", "").strip().lower() for column in frame.columns]
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names after header normalization: {duplicates}")
    return frame


def save_figure(figure, filename: str) -> None:
    # Save every EDA chart in one dedicated folder.
    figure.tight_layout()
    figure.savefig(EDA_DIR / filename, dpi=170, bbox_inches="tight")
    plt.close(figure)


def get_binary_labels(frame: pd.DataFrame, text_col: str) -> pd.DataFrame:
    # Keep only columns that can be interpreted as binary labels.
    data = {}
    for column in frame.columns:
        if column == text_col:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        observed = set(values.dropna().unique().tolist())
        if observed and observed.issubset({0, 1}):
            data[column] = values
    return pd.DataFrame(data, index=frame.index)


def make_dataset_plots(source_name: str, frame: pd.DataFrame, text_col: str, raw_missing: pd.Series,
                       label_frame: pd.DataFrame, summary_lines: list[str]) -> None:
    prefix = f"{source_name}_eda"
    text = frame[text_col].fillna("").astype(str)
    char_len = text.str.len()
    word_count = text.str.split().str.len()
    label_columns = list(label_frame.columns)

    # Plot label class balance using counts and positive prevalence.
    if not label_frame.empty:
        rows = []
        for label in label_frame.columns:
            numeric = label_frame[label]
            rows.append({"label": label, "positive": int((numeric == 1).sum()),
                         "negative": int((numeric == 0).sum()),
                         "positive_pct": float((numeric == 1).mean() * 100)})
        label_counts = pd.DataFrame(rows)
        label_counts.to_csv(OUTPUT_DIR / f"{source_name}_eda_label_counts.csv", index=False)

        figure, axis = plt.subplots(figsize=(max(8, len(label_counts) * 1.05), 5))
        x = np.arange(len(label_counts))
        width = 0.38
        axis.bar(x - width / 2, label_counts["negative"], width, label="Negative (0)")
        axis.bar(x + width / 2, label_counts["positive"], width, label="Positive (1)")
        axis.set_title(f"{source_name.title()} dataset: label class distribution")
        axis.set_ylabel("Number of rows")
        axis.set_xticks(x, label_counts["label"], rotation=35, ha="right")
        axis.legend()
        save_figure(figure, f"{prefix}_label_class_counts.png")

        figure, axis = plt.subplots(figsize=(max(8, len(label_counts) * 1.0), 4.8))
        ordered = label_counts.sort_values("positive_pct", ascending=True)
        axis.barh(ordered["label"], ordered["positive_pct"])
        axis.set_title(f"{source_name.title()} dataset: positive-label prevalence")
        axis.set_xlabel("Positive rows (%)")
        axis.set_xlim(0, max(5, min(100, float(ordered["positive_pct"].max()) * 1.15)))
        for index, value in enumerate(ordered["positive_pct"]):
            axis.text(value + 0.4, index, f"{value:.1f}%", va="center", fontsize=8)
        save_figure(figure, f"{prefix}_label_prevalence.png")
        summary_lines.append("Label counts: " + ", ".join(
            f"{row.label}={row.positive:,} positive ({row.positive_pct:.1f}%)"
            for row in label_counts.itertuples()))

        # Show label co-occurrence counts to inspect overlapping tags.
        if len(label_frame.columns) >= 2:
            labels_for_cooccurrence = label_frame.fillna(0).astype(int)
            cooccurrence = labels_for_cooccurrence.T.dot(labels_for_cooccurrence)
            cooccurrence.to_csv(OUTPUT_DIR / f"{source_name}_eda_label_cooccurrence.csv")
            figure, axis = plt.subplots(figsize=(max(6, len(cooccurrence) * 0.8), max(5, len(cooccurrence) * 0.7)))
            image = axis.imshow(cooccurrence.to_numpy(), cmap="YlGnBu", aspect="auto")
            axis.set_xticks(range(len(cooccurrence.columns)), cooccurrence.columns, rotation=40, ha="right")
            axis.set_yticks(range(len(cooccurrence.index)), cooccurrence.index)
            axis.set_title(f"{source_name.title()} dataset: label co-occurrence")
            for row in range(len(cooccurrence.index)):
                for col in range(len(cooccurrence.columns)):
                    axis.text(col, row, f"{cooccurrence.iloc[row, col]:,}", ha="center", va="center", fontsize=7)
            figure.colorbar(image, ax=axis, label="Rows where both labels are 1")
            save_figure(figure, f"{prefix}_label_cooccurrence.png")

        # Count trained label positives per row to show multi-label density.
        count_labels = label_columns
        label_cardinality = label_frame[count_labels].fillna(0).astype(int).sum(axis=1)
        cardinality_counts = label_cardinality.value_counts().sort_index()
        pd.DataFrame({"positive_model_labels_per_row": cardinality_counts.index,
                      "rows": cardinality_counts.values}).to_csv(
                          OUTPUT_DIR / f"{source_name}_eda_label_cardinality.csv", index=False)
        figure, axis = plt.subplots(figsize=(7.5, 4.5))
        axis.bar(cardinality_counts.index.astype(str), cardinality_counts.values)
        axis.set_title(f"{source_name.title()} dataset: positive model labels per row")
        axis.set_xlabel("Number of positive trained labels")
        axis.set_ylabel("Number of rows")
        save_figure(figure, f"{prefix}_label_cardinality.png")

        # Compare comment length for positive and negative examples of each label.
        means = []
        for label in label_frame.columns:
            numeric = label_frame[label]
            for class_value, class_name in ((0, "Negative (0)"), (1, "Positive (1)")):
                valid = numeric == class_value
                if valid.any():
                    means.append({"label": label, "class": class_name,
                                  "mean_characters": float(char_len.loc[valid].mean())})
        if means:
            means_frame = pd.DataFrame(means)
            means_frame.to_csv(OUTPUT_DIR / f"{source_name}_eda_text_length_by_label.csv", index=False)
            pivot = means_frame.pivot(index="label", columns="class", values="mean_characters")
            figure, axis = plt.subplots(figsize=(max(8, len(pivot) * 1.05), 5))
            pivot.plot(kind="bar", ax=axis)
            axis.set_title(f"{source_name.title()} dataset: average text length by label")
            axis.set_ylabel("Mean characters")
            axis.set_xlabel("Label")
            axis.tick_params(axis="x", rotation=35)
            axis.legend(title="Class")
            save_figure(figure, f"{prefix}_text_length_by_label.png")

    # Histograms show the central text/word distributions without extreme outliers dominating.
    char_cap = max(1, float(char_len.quantile(0.99))) if len(char_len) else 1
    word_cap = max(1, float(word_count.quantile(0.99))) if len(word_count) else 1
    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.hist(char_len.clip(upper=char_cap), bins=45, edgecolor="white")
    axis.set_title(f"{source_name.title()} dataset: character-length distribution (99th percentile capped)")
    axis.set_xlabel("Characters per text")
    axis.set_ylabel("Number of rows")
    axis.text(0.98, 0.95, f"99th percentile: {char_cap:.0f}\nMaximum: {char_len.max() if len(char_len) else 0:.0f}",
              transform=axis.transAxes, ha="right", va="top", fontsize=9)
    save_figure(figure, f"{prefix}_character_length_distribution.png")

    figure, axis = plt.subplots(figsize=(8, 4.8))
    axis.hist(word_count.clip(upper=word_cap), bins=45, edgecolor="white")
    axis.set_title(f"{source_name.title()} dataset: word-count distribution (99th percentile capped)")
    axis.set_xlabel("Words per text")
    axis.set_ylabel("Number of rows")
    axis.text(0.98, 0.95, f"99th percentile: {word_cap:.0f}\nMaximum: {word_count.max() if len(word_count) else 0:.0f}",
              transform=axis.transAxes, ha="right", va="top", fontsize=9)
    save_figure(figure, f"{prefix}_word_count_distribution.png")

    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.boxplot([char_len.clip(upper=char_cap), word_count.clip(upper=word_cap)],
                 showfliers=False, patch_artist=False)
    axis.set_xticks([1, 2], ["Characters", "Words"])
    axis.set_title(f"{source_name.title()} dataset: text-length spread")
    axis.set_ylabel("Count (capped at 99th percentile)")
    save_figure(figure, f"{prefix}_text_length_boxplot.png")

    # Display columns that require cleaning before model training.
    missing_counts = raw_missing.sort_values(ascending=False)
    pd.DataFrame({"column": missing_counts.index, "missing_rows": missing_counts.values,
                  "missing_pct": (missing_counts.values / max(1, len(frame))) * 100}).to_csv(
                      OUTPUT_DIR / f"{source_name}_eda_missing_values.csv", index=False)
    figure, axis = plt.subplots(figsize=(max(8, len(missing_counts) * 0.75), 4.5))
    if (missing_counts > 0).any():
        display_missing = missing_counts[missing_counts > 0]
        axis.bar(display_missing.index.astype(str), display_missing.values)
        axis.tick_params(axis="x", rotation=40, labelsize=8)
        axis.set_ylabel("Missing values")
    else:
        axis.text(0.5, 0.5, "No missing values found", ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
    axis.set_title(f"{source_name.title()} dataset: missing values by column")
    save_figure(figure, f"{prefix}_missing_values.png")

    duplicate_rows = int(text.duplicated().sum())
    empty_rows = int((text.str.strip() == "").sum())
    quality = pd.DataFrame({"measure": ["Unique text rows", "Duplicate text rows", "Empty text rows"],
                            "rows": [int(text.nunique()), duplicate_rows, empty_rows]})
    quality.to_csv(OUTPUT_DIR / f"{source_name}_eda_text_quality.csv", index=False)
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.bar(quality["measure"], quality["rows"])
    axis.set_title(f"{source_name.title()} dataset: text data quality")
    axis.set_ylabel("Number of rows")
    axis.tick_params(axis="x", rotation=15)
    save_figure(figure, f"{prefix}_text_quality.png")

    # Save numeric text statistics as a small reusable CSV.
    pd.DataFrame({"text_characters": char_len, "text_words": word_count}).describe().to_csv(
        OUTPUT_DIR / f"{source_name}_eda_text_statistics.csv")

    summary_lines.extend([
        f"Missing cells (before text cleanup): {int(raw_missing.sum()):,}",
        f"Duplicate text rows: {duplicate_rows:,}",
        f"Empty text rows: {empty_rows:,}",
        f"Mean text length: {char_len.mean():.1f} characters; median: {char_len.median():.1f}",
        f"Mean text length: {word_count.mean():.1f} words; median: {word_count.median():.1f}",
    ])
    summary_lines.append(f"Charts saved under: {EDA_DIR}")


def clean_rule_overview(source_name: str, raw: pd.DataFrame, label_frame: pd.DataFrame, summary_lines: list[str]) -> None:
    # Show how the final clean rule (clean=1 only when every harmful label is 0) falls out of this source's labels.
    # clean is a derived view only: it is never a training label and the original labels are not modified.
    harmful = label_frame.fillna(0).astype(int)
    rule_clean = pd.Series(derive_clean(harmful), index=harmful.index)
    clean_rows = int(rule_clean.sum())
    flagged_rows = int(len(rule_clean) - clean_rows)
    overview = pd.DataFrame({
        "group": ["clean by rule (no harmful label)", "at least one harmful label"],
        "rows": [clean_rows, flagged_rows],
    })
    overview.to_csv(OUTPUT_DIR / f"{source_name}_eda_clean_rule.csv", index=False)
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.bar(overview["group"], overview["rows"])
    axis.set_title(f"{source_name.title()} dataset: clean rule applied to {', '.join(harmful.columns)}")
    axis.set_ylabel("Number of rows")
    axis.tick_params(axis="x", rotation=12)
    save_figure(figure, f"{source_name}_eda_clean_rule.png")
    summary_lines.append(
        f"Clean by rule (all of {list(harmful.columns)} are 0): {clean_rows:,} rows "
        f"({100 * clean_rows / max(1, len(rule_clean)):.1f}%); at least one harmful label: {flagged_rows:,}"
    )
    # An existing `clean` column in the file is only audited, never used: clean=1 with a harmful label is a contradiction.
    if "clean" in raw.columns:
        original_clean = pd.to_numeric(raw["clean"], errors="coerce")
        contradictions = int(((original_clean == 1) & (rule_clean == 0)).sum())
        summary_lines.append(
            f"The file's own 'clean' column is ignored; it contradicts the clean rule on {contradictions:,} rows "
            "(clean=1 while a harmful label is 1)."
        )


def main() -> None:
    ensure_dirs()
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines = ["Exploratory Data Analysis (EDA) summary", "======================================"]
    sources = []
    jigsaw_folder = DATA_DIR / "jigsaw"
    extracted_folder = DATA_DIR / "extracted"
    jigsaw_rejected = False
    try:
        jigsaw_source = find_original_jigsaw_csv(jigsaw_folder)
    except ValueError as error:
        jigsaw_source = None
        jigsaw_rejected = True  # files exist but none has the original schema; the warning says why
        print(f"[WARN] Jigsaw EDA skipped: {error}", flush=True)
    if jigsaw_source is not None:
        print(f"[INFO] Using original labelled Jigsaw source: {jigsaw_source}", flush=True)
        sources.append(("jigsaw", jigsaw_source))
    elif not jigsaw_rejected:
        print(
            f"[INFO] No Jigsaw file found: {jigsaw_folder} contains no .csv/.zip/.gz file, so Jigsaw graphs are skipped. "
            "Copy the Jigsaw train.csv (comment_text plus the label columns "
            f"{', '.join(JIGSAW_BASE_LABELS)}) into that folder, then run this script again.",
            flush=True,
        )

    extracted_files = sorted(path for path in extracted_folder.glob("*.csv") if path.is_file())
    if extracted_files:
        preferred = next((path for path in extracted_files if path.name.lower() == "extracted_data.csv"), extracted_files[0])
        sources.append(("extracted", preferred))
    if not sources:
        raise FileNotFoundError("No usable original Jigsaw training file or extracted CSV was found under data/.")

    for source_name, path in sources:
        if source_name == "jigsaw":
            # Only the text and label columns are needed; the full file has dozens of other columns.
            wanted = set(TEXT_CANDIDATES) | set(JIGSAW_BASE_LABELS)
            raw = normalize_headers(pd.read_csv(
                path, low_memory=False, encoding="utf-8-sig",
                usecols=lambda column: str(column).replace("\ufeff", "").strip().lower() in wanted,
            ))
        else:
            raw = normalize_headers(pd.read_csv(path, low_memory=False))
        text_col = first_text_column(raw)
        raw_missing = raw.isna().sum()
        source_note = None
        if source_name == "jigsaw":
            missing_labels = sorted(set(JIGSAW_BASE_LABELS).difference(raw.columns))
            if missing_labels:
                raise RuntimeError(
                    f"Internal source-selection error for {path}: missing original labels {missing_labels}."
                )
            # Original column names are kept; the 0..1 annotator scores become 0/1 (score >= cutoff).
            label_frame, usable = jigsaw_binary_labels(raw)
            unusable = int((~usable).sum())
            if unusable:
                raw = raw.loc[usable].reset_index(drop=True)
                label_frame = label_frame.loc[usable].reset_index(drop=True)
            source_note = (
                f"Jigsaw label scores converted to 0/1 with cutoff {JIGSAW_SCORE_CUTOFF} (column names unchanged); "
                f"rows dropped for a missing/out-of-range score: {unusable:,}"
            )
        else:
            missing_labels = sorted({"tilt", "griefing"}.difference(raw.columns))
            if missing_labels:
                raise ValueError(f"Extracted dataset is missing required labels: {missing_labels}")
            label_frame = raw[["tilt", "griefing"]].copy()
            for label in ("tilt", "griefing"):
                label_frame[label] = pd.to_numeric(label_frame[label], errors="coerce")
        frame = raw.copy()
        frame[text_col] = frame[text_col].fillna("").astype(str)
        summary_lines.extend([
            f"\nSource: {source_name}", f"File: {path.name}", f"Rows: {len(frame):,}",
            f"Columns: {list(frame.columns)}", f"Missing cells: {int(raw_missing.sum()):,}",
            f"Duplicate text rows: {int(frame[text_col].duplicated().sum()):,}",
        ])
        if source_note:
            summary_lines.append(source_note)
        make_dataset_plots(source_name, frame, text_col, raw_missing, label_frame, summary_lines)
        clean_rule_overview(source_name, raw, label_frame, summary_lines)

    report_path = OUTPUT_DIR / "eda_summary.txt"
    report_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nEDA figures and reports saved under: {EDA_DIR} and {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
