"""Publish only authorized numeric measurements, then verify a native W&B panel."""

import argparse
import json
import time
from pathlib import Path

import wandb_workspaces.reports.v2 as wr

import wandb
from vgg6.training import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", default="mobilenet-cifar10-assignment2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    if results["synthetic"] or len(results["configurations"]) < 8:
        raise ValueError("Only complete real measurements may be published")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(args.output.read_text()) if args.output.exists() else {"runs": []}
    if saved.get("report_url"):
        raise FileExistsError("Refusing to create a duplicate report")
    metrics = ("accuracy", "weight_ratio", "activation_ratio", "model_ratio", "model_mb")
    settings = wandb.Settings(
        disable_code=True,
        disable_git=True,
        disable_job_creation=True,
        x_disable_stats=True,
        x_disable_meta=True,
    )
    verified = saved["runs"]
    api = wandb.Api()
    for row in results["configurations"]:
        config = {key: row[key] for key in ("weight_bits", "activation_bits")}
        existing = next(
            (r for r in verified if all(r[key] == value for key, value in config.items())), None
        )
        if existing is None:
            with wandb.init(
                entity=args.entity,
                project=args.project,
                name=f"W{row['weight_bits']}-A{row['activation_bits']}",
                config=config,
                settings=settings,
            ) as run:
                run.log({key: row[key] for key in metrics})
                run.summary.update({key: row[key] for key in metrics})
                run_id, url = run.id, run.url
            verified.append({"id": run_id, "url": url, **config})
            write_json(args.output, {"runs": verified})
        else:
            run_id = existing["id"]
        remote = api.run(f"{args.entity}/{args.project}/{run_id}")
        deadline = time.monotonic() + 60
        while not all(key in remote.summary_metrics for key in metrics):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"W&B summary was not available within 60 seconds: {run_id}")
            time.sleep(2)
            remote.load(force=True)
        for key in metrics:
            if abs(remote.summary_metrics[key] - row[key]) > 1e-8:
                raise ValueError(f"Remote metric differs from local measurement: {run_id}/{key}")
    panel = wr.ParallelCoordinatesPlot(
        title="MobileNet-v2: packed in-memory compression",
        columns=[
            wr.ParallelCoordinatesPlotColumn(wr.Config(key), label)
            for key, label in (
                ("weight_bits", "Weight bits"),
                ("activation_bits", "Activation bits"),
            )
        ]
        + [
            wr.ParallelCoordinatesPlotColumn(wr.SummaryMetric(key), label)
            for key, label in (
                ("weight_ratio", "Weight ratio"),
                ("activation_ratio", "A ratio"),
                ("model_mb", "Model MB"),
                ("accuracy", "Test (%)"),
            )
        ],
        layout=wr.Layout(w=24, h=10),
    )
    report = wr.Report(
        entity=args.entity,
        project=args.project,
        title="CS6886W Assignment 2 - MobileNet-v2 packed compression",
        description="Nine real CIFAR-10 measurements; ratios include tensor metadata.",
        blocks=[
            wr.MarkdownBlock(
                text=(
                    "Persistent packed model tensor storage, not checkpoint file size or "
                    "total runtime peak memory. Activation ratio covers the 19 feature-block "
                    "boundaries, excluding FP32 internal activations and decoding workspace. "
                    f"Baseline test accuracy: {results['baseline']['accuracy']:.2f}%."
                )
            ),
            wr.PanelGrid(
                runsets=[
                    wr.Runset(
                        entity=args.entity,
                        project=args.project,
                        name="Nine measured packed configurations",
                    )
                ],
                panels=[panel],
            ),
        ],
    )
    report.save()
    write_json(args.output, {"report_url": report.url, "runs": verified})
    print(report.url)


if __name__ == "__main__":
    main()
