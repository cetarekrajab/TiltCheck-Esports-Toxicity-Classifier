import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bert_common import bert_predict_text
from ensemble_common import bert_ensemble_predict_text, format_verdict


def predict(text: str, selection: str):
    if selection in ("ensemble", "combined"):
        result = bert_ensemble_predict_text(text)
    else:
        result = bert_predict_text(text, f"bert_{selection}")
    print("\nPredictions:")
    print(result.to_string(index=False, formatters={"probability": lambda value: f"{value:.4f}"}))
    verdict = format_verdict(result)
    if verdict:
        print(f"\n{verdict}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict using the BERT Jigsaw/TiltCheck ensemble or one component model.")
    parser.add_argument("--model", choices=["ensemble", "combined", "jigsaw", "tiltcheck"], default="ensemble")
    parser.add_argument("--text", help="Text to classify; omit it to enter texts interactively.")
    args = parser.parse_args()
    if args.text is not None:
        predict(args.text, args.model)
    else:
        print(f"BERT prediction ({args.model}); submit an empty line to exit.")
        while True:
            text = input("Text> ").strip()
            if not text:
                break
            try:
                predict(text, args.model)
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                print(error)
                break
