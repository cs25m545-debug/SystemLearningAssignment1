import argparse
from pathlib import Path

from vgg6.config import Config


def main():
    parser = argparse.ArgumentParser(description="Assignment 2 reproducible experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--learning-rate", type=float, default=0.1)
    training.add_argument("--width-mult", type=float, default=1.0)
    training.add_argument("--dropout", type=float, default=0.2)
    training.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    training.add_argument("--synthetic", action="store_true")
    evaluation = commands.add_parser("sweep")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    evaluation.add_argument("--batch-size", type=int, default=128)
    report = commands.add_parser("report")
    report.add_argument("--training", type=Path, required=True)
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--wandb-panel", type=Path)
    report.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        from mobilenet.training import train

        config = Config(
            optimizer="nesterov",
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
            cutout=0,
            weight_decay=0.0005,
            synthetic=args.synthetic,
        )
        train(config, args.output, args.width_mult, args.dropout)
    elif args.command == "sweep":
        from mobilenet.evaluation import sweep

        sweep(args.checkpoint, args.output, args.device, args.batch_size)
    else:
        from mobilenet.report import build_report

        build_report(args.training, args.results, args.output, args.wandb_panel, args.draft)


if __name__ == "__main__":
    main()
