from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_preprocessing import DEFAULT_DATA_URL
from src.predict import predict_price
from src.train import train_model
from src.utils import DEFAULT_MODEL_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chennai house price prediction project")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train and save a model")
    train_parser.add_argument("--data-source", default=DEFAULT_DATA_URL, help="CSV URL or local file path")
    train_parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Where to save the trained model")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Test split size")
    train_parser.add_argument("--random-state", type=int, default=1, help="Random seed")

    predict_parser = subparsers.add_parser("predict", help="Predict a house price")
    predict_parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Path to a saved model")
    predict_parser.add_argument("--input-json", help="JSON string containing the raw house features")
    predict_parser.add_argument("--input-file", help="Path to a JSON file containing the raw house features")

    return parser


def load_sample_from_args(args: argparse.Namespace):
    if args.input_json:
        return json.loads(args.input_json)
    if args.input_file:
        return json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    raise ValueError("Provide either --input-json or --input-file for prediction.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        metrics, _ = train_model(
            data_source=args.data_source,
            model_path=args.model_path,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        print("Training complete")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        return

    if args.command == "predict":
        sample = load_sample_from_args(args)
        prediction = predict_price(sample, model_path=args.model_path)
        print(f"Predicted sale price: {prediction}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
