
import argparse
import logging

from pathlib import Path

from pipelines import (
    PROJECT_PATH,
    BEST_PARAMS,
    run_train,
    run_test,
    run_predict
)


def cli_argument_parser():

    parser = argparse.ArgumentParser(
        description="Landmark image classification"
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        required=True
    )

    train_parser = subparsers.add_parser("train")

    train_parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_PATH / "data" / "dataset"
    )

    train_parser.add_argument(
        "--method",
        choices=list(BEST_PARAMS),
        default="resnet18"
    )

    train_parser.add_argument(
        "--model",
        type=Path
    )

    train_parser.add_argument(
        "--vocab-size",
        type=int
    )

    train_parser.add_argument(
        "--classifier",
        choices=[
            "svm",
            "linear_svm",
            "random_forest",
            "logistic_regression"
        ],
        default="svm"
    )

    train_parser.add_argument(
        "--C",
        type=float
    )

    train_parser.add_argument(
        "--gamma",
        choices=["scale", "auto"]
    )

    train_parser.add_argument(
        "--max-features",
        type=int,
        default=400
    )

    train_parser.add_argument(
        "--max-side",
        type=int,
        default=800
    )

    train_parser.add_argument(
        "--include-other",
        action="store_true"
    )

    train_parser.add_argument(
        "--full-image",
        action="store_true"
    )

    train_parser.add_argument(
        "--layer",
        choices=["layer3", "layer4"],
        default="layer4"
    )

    train_parser.add_argument(
        "--exponent",
        type=float,
        default=1.0
    )

    train_parser.add_argument(
        "--standardize",
        action="store_true"
    )

    test_parser = subparsers.add_parser("test")

    test_parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_PATH / "data" / "dataset"
    )

    test_parser.add_argument(
        "--model",
        type=Path,
        required=True
    )

    predict_parser = subparsers.add_parser("predict")

    predict_parser.add_argument(
        "--image",
        type=Path,
        required=True
    )

    predict_parser.add_argument(
        "--model",
        type=Path,
        required=True
    )

    predict_parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_PATH / "results" / "prediction.png"
    )

    predict_parser.add_argument(
        "--no-show",
        action="store_true"
    )

    args = parser.parse_args()

    if args.mode == "train":

        if args.vocab_size is not None:
            if args.vocab_size <= 0:
                parser.error("Vocabulary size must be positive")

        if args.C is not None:
            if args.C <= 0:
                parser.error("C must be positive")

        if args.max_features <= 0:
            parser.error("Max features must be positive")

        if args.max_side <= 0:
            parser.error("Max side must be positive")

        if not 0 < args.exponent <= 1:
            parser.error("Exponent must be in (0, 1]")

        if args.full_image and args.method != "resnet18":
            parser.error(
                "Full-image mode requires ResNet18"
            )

        if args.layer == "layer3" and not args.full_image:
            parser.error(
                "layer3 requires --full-image"
            )

        if args.classifier not in ("svm", "linear_svm"):
            if args.exponent != 1.0 or args.standardize:
                parser.error(
                    "Histogram transformations require an SVM classifier"
                )

    return args


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    args = cli_argument_parser()

    try:

        if args.mode == "train":

            run_train(
                dataset_path=args.dataset,
                method=args.method,
                model_path=args.model,
                vocab_size=args.vocab_size,
                classifier_type=args.classifier,
                C=args.C,
                gamma=args.gamma,
                max_features=args.max_features,
                max_side=args.max_side,
                include_other=args.include_other,
                full_image=args.full_image,
                layer=args.layer,
                exponent=args.exponent,
                standardize=args.standardize
            )

        elif args.mode == "test":

            run_test(
                dataset_path=args.dataset,
                model_path=args.model
            )

        elif args.mode == "predict":

            run_predict(
                image_path=args.image,
                model_path=args.model,
                output_path=args.output,
                show=not args.no_show
            )

        return 0

    except Exception:

        logging.exception("Program execution failed")

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
