import time
from dataclasses import replace
from pathlib import Path

import torch

from mobilenet.compression import CompressedMobileNet, state_bytes
from mobilenet.model import make_model
from vgg6.config import Config
from vgg6.data import evaluation_loader
from vgg6.evaluation import evaluate
from vgg6.training import environment, resolve_device, seed_everything, write_json

CONFIGURATIONS = ((8, 8), (8, 4), (8, 2), (4, 8), (4, 4), (4, 2), (2, 8), (2, 4), (2, 2))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    model = make_model(settings["width_mult"], settings["dropout"])
    model.load_state_dict(checkpoint["model"])
    del checkpoint["model"]
    return model.eval(), settings, checkpoint


def sweep(checkpoint_path: Path, output: Path, device_name="mps", batch_size=128):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    device = resolve_device(device_name)
    model, settings, checkpoint = load_checkpoint(checkpoint_path)
    config = replace(Config(**settings["data"]), device=str(device), batch_size=batch_size)
    seed_everything(config.seed)
    loader = evaluation_loader(config, "test")
    model.to(device)
    started = time.perf_counter()
    baseline = evaluate(model, loader, device)
    baseline["seconds"] = time.perf_counter() - started
    baseline["model_bytes"] = state_bytes(model)
    model.cpu()
    results = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_accuracy": checkpoint["validation_accuracy"],
        "settings": settings,
        "evaluation_batch_size": batch_size,
        "environment": environment(device),
        "synthetic": config.synthetic,
        "baseline": baseline,
        "configurations": [],
    }
    write_json(output / "results.json", results)
    print(f"baseline test={baseline['accuracy']:.2f}%", flush=True)
    del model, checkpoint
    for weight_bits, activation_bits in CONFIGURATIONS:
        model, _, _ = load_checkpoint(checkpoint_path)
        compressed = CompressedMobileNet(model, weight_bits, activation_bits, device)
        del model
        started = time.perf_counter()
        metrics = evaluate(compressed, loader, device)
        seconds = time.perf_counter() - started
        # A full, fixed batch avoids size-dependent ratios from the final short batch.
        with torch.inference_mode():
            compressed(torch.zeros(batch_size, 3, 32, 32, device=device))
        memory = compressed.memory()
        row = {
            "weight_bits": weight_bits,
            "activation_bits": activation_bits,
            **metrics,
            **memory,
            "seconds": seconds,
            "weight_ratio": memory["baseline_weight_bytes"] / memory["packed_weight_bytes"],
            "activation_ratio": memory["boundary_fp32_bytes"] / memory["boundary_packed_bytes"],
            "model_ratio": memory["baseline_model_bytes"] / memory["packed_model_bytes"],
            "model_mb": memory["packed_model_bytes"] / 1e6,
            "accuracy_drop": baseline["accuracy"] - metrics["accuracy"],
        }
        results["configurations"].append(row)
        write_json(output / "results.json", results)
        print(
            f"W{weight_bits}/A{activation_bits} test={metrics['accuracy']:.2f}% "
            f"model={row['model_mb']:.3f}MB seconds={seconds:.1f}",
            flush=True,
        )
        del compressed
    return results
