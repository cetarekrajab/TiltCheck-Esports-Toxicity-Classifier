import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED_DIR, TILTCHECK_MODEL_LABELS
from bert_common import add_training_arguments, train_bert


def main():
    # Train only independent tilt/griefing heads for one epoch; this trainer does not produce clean.
    parser = argparse.ArgumentParser(description="Train one BERT epoch on extracted TiltCheck data.")
    add_training_arguments(parser, fixed_epochs=1)
    parser.add_argument("--check-only", action="store_true", help="Validate prepared splits without training.")
    args = parser.parse_args()

    required_labels = {"text", *TILTCHECK_MODEL_LABELS}
    for split in ("train", "validation", "test"):
        path = PROCESSED_DIR / f"extracted_{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Put the extracted CSV in data/extracted/ and run scripts/02_prepare_data.py.")
        import pandas as pd
        columns = set(pd.read_csv(path, nrows=0).columns)
        missing = sorted(required_labels - columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns {missing}; found {sorted(columns)}")
        print(f"[OK] {path.name}", flush=True)

    if args.check_only:
        print("Extracted TiltCheck split schema is valid.", flush=True)
        return

    print("Starting TiltCheck BERT training: fixed epochs=1.", flush=True)
    train_bert(
        dataset="extracted", labels=TILTCHECK_MODEL_LABELS, run_name="bert_tiltcheck",
        epochs=1, batch_size=args.batch_size, max_length=args.max_length,
        model_name=args.model_name, learning_rate=args.learning_rate, limit=args.limit,
    )


if __name__ == "__main__":
    main()
