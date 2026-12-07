import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JIGSAW_BASE_LABELS, PROCESSED_DIR
from bert_common import add_training_arguments, train_bert


def main():
    # Train only the six original Jigsaw binary labels for exactly one epoch.
    parser = argparse.ArgumentParser(description="Train one BERT epoch on the six original Jigsaw labels.")
    add_training_arguments(parser, fixed_epochs=1)
    parser.add_argument("--check-only", action="store_true", help="Validate the prepared splits without training.")
    args = parser.parse_args()

    required_labels = {"text", *JIGSAW_BASE_LABELS}
    for split in ("train", "validation", "test"):
        path = PROCESSED_DIR / f"jigsaw_{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Put the original labelled train.csv in data/jigsaw/ and run scripts/02_prepare_data.py.")
        import pandas as pd
        columns = set(pd.read_csv(path, nrows=0).columns)
        missing = sorted(required_labels - columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns {missing}; found {sorted(columns)}")
        print(f"[OK] {path.name}", flush=True)

    if args.check_only:
        print("Original Jigsaw split schema is valid.", flush=True)
        return

    print("Starting original-Jigsaw BERT training: fixed epochs=1.", flush=True)
    train_bert(
        dataset="jigsaw", labels=JIGSAW_BASE_LABELS, run_name="bert_jigsaw",
        epochs=1, batch_size=args.batch_size, max_length=args.max_length,
        model_name=args.model_name, learning_rate=args.learning_rate, limit=args.limit,
    )


if __name__ == "__main__":
    main()
