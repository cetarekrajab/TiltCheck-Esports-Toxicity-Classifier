import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import predict_tfidf_text
from ensemble_common import tfidf_ensemble_predict_text, format_verdict


def predict(text: str, selection: str):
    if selection in ("ensemble", "combined"):
        result = tfidf_ensemble_predict_text(text)
    else:
        result = predict_tfidf_text(text, f"tfidf_{selection}")
    print("\nPredictions:")
    print(result.to_string(index=False, formatters={"probability": lambda value: f"{value:.4f}"}))
    verdict = format_verdict(result)
    if verdict:
        print(f"\n{verdict}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict using the TF-IDF Jigsaw/TiltCheck ensemble or one component model.")
    parser.add_argument("--model", choices=["ensemble", "combined", "jigsaw", "tiltcheck"], default="ensemble")
    parser.add_argument("--text", help="Text to classify; omit it to enter texts interactively.")
    args = parser.parse_args()
    if args.text is not None:
        predict(args.text, args.model)
    else:
        print(f"TF-IDF prediction ({args.model}); submit an empty line to exit.")
        while True:
            text = input("Text> ").strip()
            if not text:
                break
            try:
                predict(text, args.model)
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                print(error)
                break
