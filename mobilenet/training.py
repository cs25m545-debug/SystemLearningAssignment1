import csv
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from mobilenet.model import make_model
from vgg6.data import training_loaders
from vgg6.evaluation import evaluate
from vgg6.training import environment, resolve_device, seed_everything, write_json


def train(config, output: Path, width_mult=1.0, dropout=0.2):
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(config.seed)
    torch.set_num_threads(1)
    device = resolve_device(config.device)
    settings = {"data": asdict(config), "width_mult": width_mult, "dropout": dropout}
    write_json(output / "config.json", settings)
    write_json(output / "environment.json", environment(device))
    model = make_model(width_mult, dropout).to(device)
    training, validation = training_loaders(config)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=0.9,
        nesterov=True,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss()
    history, best, started = [], -1.0, time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum, correct, count = 0.0, 0, 0
        epoch_start = time.perf_counter()
        for images, targets in training:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * targets.numel()
            correct += (logits.argmax(1) == targets).sum().item()
            count += targets.numel()
        metrics = evaluate(model, validation, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / count,
            "train_accuracy": 100 * correct / count,
            "validation_loss": metrics["loss"],
            "validation_accuracy": metrics["accuracy"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        with (output / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            torch.save(
                {
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "settings": settings,
                    "epoch": epoch,
                    "validation_accuracy": best,
                },
                output / "best.pt",
            )
        scheduler.step()
        print(
            f"epoch={epoch}/{config.epochs} train={row['train_accuracy']:.2f}% "
            f"validation={metrics['accuracy']:.2f}% seconds={row['epoch_seconds']:.1f}",
            flush=True,
        )
    write_json(
        output / "summary.json",
        {
            "completed_epochs": config.epochs,
            "best_validation_accuracy": best,
            "elapsed_seconds": time.perf_counter() - started,
            "synthetic": config.synthetic,
        },
    )
