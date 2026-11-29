import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPOSITORY = "https://github.com/cs25m545-debug/SystemLearningAssignment1"


def training_figure(training, output):
    with (training / "history.csv").open() as handle:
        history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for axis, metric, ylabel in zip(axes, ("loss", "accuracy"), ("Cross entropy", "Top-1 (%)")):
        for split in ("train", "validation"):
            axis.plot(
                [row["epoch"] for row in history],
                [row[f"{split}_{metric}"] for row in history],
                label=split,
            )
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return history


def build_report(training: Path, results_path: Path, output: Path, panel=None, draft=False):
    results = json.loads(results_path.read_text())
    rows = results["configurations"]
    summary_path = training / "summary.json"
    complete = summary_path.exists() and len(rows) >= 8 and not results["synthetic"]
    if not draft and (not complete or panel is None or not panel.is_file()):
        raise ValueError(
            "Submission requires completed real training, >=8 runs and native W&B panel"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    curve = output.parent / "assignment2-training-curves.png"
    history = training_figure(training, curve)
    settings = results["settings"]
    config = settings["data"]
    baseline = results["baseline"]
    styles = getSampleStyleSheet()
    story = []

    def paragraph(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 7))

    def table(data):
        block = Table(data, repeatRows=1, hAlign="LEFT")
        block.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6ef")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(block)
        story.append(Spacer(1, 10))

    paragraph("CS6886W Assignment 2: MobileNet-v2 / CIFAR-10", "Title")
    if draft or results["synthetic"]:
        paragraph(
            "DRAFT - NOT FOR SUBMISSION. Synthetic/incomplete artifacts may be present.", "Heading2"
        )
    paragraph(f'Repository: <link href="{REPOSITORY}">{REPOSITORY}</link>')
    paragraph("1. Training baseline", "Heading1")
    paragraph(
        "The official 50,000 training images are split into 45,000 training and 5,000 "
        "validation examples using seed 42. The separate official 10,000-image test set "
        "is evaluated after checkpoint selection. Training: random 32x32 crop with padding "
        "4, random horizontal flip p=0.5, ToTensor, normalization mean "
        "(0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010). "
        "Validation/test: tensor conversion and identical normalization only; no cutout."
    )
    paragraph(
        f"MobileNet-v2 starts from random initialization (no pretrained weights), width multiplier "
        f"{settings['width_mult']}, dropout {settings['dropout']}, 10-class linear head, "
        "ReLU6 and inverted residual blocks. The first convolution and the first 24-channel "
        "block use stride 1 instead of 2 to preserve CIFAR resolution; subsequent downsampling "
        "is unchanged. Batch normalization uses eps=1e-5, momentum=0.1 and trainable affine "
        "parameters. SGD uses momentum=0.9, Nesterov, "
        f"initial LR={config['learning_rate']}, weight decay={config['weight_decay']}, "
        f"cosine decay across {config['epochs']} epochs, batch size {config['batch_size']}. "
        "Cross-entropy has no label smoothing. The earliest highest-validation-accuracy "
        "checkpoint is selected, independently of test data."
    )
    paragraph(
        f"<b>Uncompressed test top-1: {baseline['accuracy']:.2f}%</b>, "
        f"test cross-entropy {baseline['loss']:.4f}, {baseline['samples']} examples. "
        f"Selected epoch {results['checkpoint_epoch']}; best validation "
        f"{results['validation_accuracy']:.2f}%. Last-epoch training/validation accuracy "
        f"{history[-1]['train_accuracy']:.2f}% / {history[-1]['validation_accuracy']:.2f}%."
    )
    story.append(Image(str(curve), width=6.7 * inch, height=2.28 * inch))
    paragraph(
        "Curves show sample-weighted augmented training metrics before each update and clean "
        "validation metrics after each epoch. Train and validation are therefore not identical "
        "measurement conditions. Small 32-pixel images and reduced feature resolution can hide "
        "fine-grained cues. A train/validation gap indicates possible overfitting; no "
        "class-specific error claims are made without a confusion analysis. This is one seed, "
        "not a statistical significance estimate."
    )
    story.append(PageBreak())
    paragraph("2. Original in-memory compression", "Heading1")
    paragraph(
        "Custom symmetric uniform quantization uses qmax=2^(b-1)-1, scale=max(abs(x))/qmax, "
        "q=round(x/scale) clipped to [-qmax,qmax], unsigned code=q+qmax. All-zero scales "
        "are replaced by 1. Codes are packed by explicit shifts and bitwise OR into uint8 "
        "storage, with 4/2/1 fields per byte at 2/4/8 bits. Decoding uses shifts and masks. "
        "No torch.ao, quantization pipeline, compression API, Huffman codec or file-size "
        "compression is used. One code is unused because quantization is symmetric."
    )
    paragraph(
        "Every Conv2d (including depthwise, expansion and projection convolutions) and Linear "
        "weight is replaced with a packed buffer using one FP32 scale per output channel. "
        "FP32 weight parameters are removed from the compressed model; there is no persistent "
        "decoded-weight cache. Biases and all BN affine parameters/running statistics remain "
        "uncompressed. Dropout is disabled during evaluation."
    )
    paragraph(
        "Activations are packed immediately after each of the 19 top-level feature blocks "
        "(including stem/final convolution), using a dynamic per-tensor symmetric scale. "
        "The FP32 output is released, and the next block decodes the compact boundary state. "
        "Residual shortcuts, intermediate tensors inside each block, image inputs, final "
        "pooling and logits stay FP32. This boundary-storage method is original code, not "
        "fake quantization alone: the live state passed between blocks contains byte payload, "
        "scale and header rather than a full-sized FP32 tensor."
    )
    paragraph(
        "Packed tensors live in RAM on CPU. Arithmetic uses standard FP32 PyTorch operators "
        "on the requested device, decoding one weight layer at a time; BN state is on that "
        "device. CPU/GPU transfers and dynamic packing may increase latency. This reduces "
        "persistent tensor storage, but does not promise lower peak inference RSS/VRAM "
        "than a tuned float implementation or use integer-only kernels."
    )
    paragraph(
        "For N elements, payload=ceil(N*b/8) bytes. Weights additionally store 4*Cout bytes "
        "of scales and 8*(rank+1) bytes of int64 header (bit width and shape). Each boundary "
        "activation stores 4 bytes of scale plus 8*(rank+1) bytes of header. Padding is included. "
        "Model bytes count unique live parameter/buffer storage, including BN counters, "
        "scales, headers and uncompressed layers, rather than serialized checkpoint size. "
        "Python/module/allocator overhead is not included in the tensor-storage estimate; "
        "it is implementation-dependent and can matter for small tensors."
    )
    unique = {row["weight_bits"]: row for row in rows}
    table(
        [["W bits", "Payload bytes", "Scale bytes", "Header bytes", "Other state bytes"]]
        + [
            [
                bits,
                row["weight_payload_bytes"],
                row["weight_scale_bytes"],
                row["weight_header_bytes"],
                row["packed_model_bytes"] - row["packed_weight_bytes"],
            ]
            for bits, row in sorted(unique.items(), reverse=True)
        ]
    )
    story.append(PageBreak())
    paragraph("3. Measured compression configurations", "Heading1")
    paragraph(
        f"All {len(rows)} configurations use the same validation-selected baseline without "
        f"retraining or calibration on the test set. Evaluation uses batch size "
        f"{results['evaluation_batch_size']}, eval mode, no gradients and all "
        f"{baseline['samples']} test examples. Test comparisons are descriptive; choosing "
        "a deployment setting using these test results would introduce selection bias."
    )
    table(
        [["W/A bits", "Test (%)", "Drop (pp)", "W ratio", "A ratio", "Model ratio", "MB"]]
        + [
            [
                f"{r['weight_bits']}/{r['activation_bits']}",
                f"{r['accuracy']:.2f}",
                f"{r['accuracy_drop']:.2f}",
                f"{r['weight_ratio']:.2f}x",
                f"{r['activation_ratio']:.2f}x",
                f"{r['model_ratio']:.2f}x",
                f"{r['model_mb']:.3f}",
            ]
            for r in rows
        ]
    )
    if panel is not None and panel.is_file():
        from PIL import Image as PILImage

        with PILImage.open(panel) as image:
            width, height = image.size
        scale = min(6.7 * inch / width, 4.5 * inch / height)
        story.append(Image(str(panel), width=width * scale, height=height * scale))
        paragraph(
            "Native W&amp;B Parallel Coordinates panel, exported from the verified remote report."
        )
        tracking_path = results_path.parent / "wandb-report.json"
        if tracking_path.exists():
            url = escape(json.loads(tracking_path.read_text())["report_url"])
            paragraph(f'W&amp;B report: <link href="{url}">{url}</link>')
    else:
        paragraph(
            "Native W&amp;B chart missing: this draft does not satisfy the submission requirement."
        )
    story.append(PageBreak())
    paragraph("4. Ratios, final size and limitations", "Heading1")
    best_weight = max(rows, key=lambda r: r["weight_ratio"])
    best_activation = max(rows, key=lambda r: r["activation_ratio"])
    smallest = min(rows, key=lambda r: r["packed_model_bytes"])
    accurate = max(rows, key=lambda r: r["accuracy"])
    paragraph(
        f"<b>Best weight ratio: {best_weight['weight_ratio']:.3f}x</b> at "
        f"{best_weight['weight_bits']} bits, including scales/headers. "
        f"<b>Best boundary activation ratio: {best_activation['activation_ratio']:.3f}x</b> at "
        f"{best_activation['activation_bits']} bits. <b>Best persistent model ratio: "
        f"{smallest['model_ratio']:.3f}x</b>. Smallest final model tensor state: "
        f"<b>{smallest['model_mb']:.4f} MB</b> (decimal MB, not MiB). "
        f"The most accurate compressed setting is W{accurate['weight_bits']}/"
        f"A{accurate['activation_bits']}, {accurate['accuracy']:.2f}% test accuracy, "
        f"{accurate['model_mb']:.4f} MB. Maximum compression and maximum accuracy need "
        "not occur in the same configuration."
    )
    paragraph(
        "Weight ratio = original Conv/Linear FP32 weight bytes / packed weight bytes including "
        "metadata. Model ratio = full original parameter+buffer bytes / full compressed "
        "parameter+buffer bytes; it covers weights and unchanged BN/bias state. Activation "
        "ratio = sum of FP32 sizes at the 19 boundaries / sum of packed boundary sizes, "
        "measured for one fixed full batch with recorded shapes. These sizes do not depend "
        "on values, so a zero probe after real evaluation provides reproducible accounting. "
        "This sum is a boundary-storage traffic/capacity metric, not simultaneous peak live "
        "activation memory: only one boundary state is passed at a time."
    )
    paragraph(
        f"For W{smallest['weight_bits']}/A{smallest['activation_bits']} "
        f"(a smallest persistent model), the largest individual boundary is "
        f"{smallest['max_boundary_fp32_bytes'] / 1e6:.3f} MB FP32 versus "
        f"{smallest['max_boundary_packed_bytes'] / 1e6:.3f} MB packed. The largest decoded "
        f"weight layer is {smallest['largest_decoded_weight_bytes'] / 1e6:.3f} MB. "
        "Peak runtime additionally includes decoded activations, FP32 outputs, packing codes, "
        "internal block tensors, operator workspaces, CPU/device transfer copies and backend "
        "allocator caches. These are explicitly excluded from the persistent-model ratio; "
        "neither parameter storage nor the boundary sum is claimed to measure total peak RAM."
    )
    worst = min(rows, key=lambda r: r["accuracy"])
    paragraph(
        f"Observed worst setting W{worst['weight_bits']}/A{worst['activation_bits']} reaches "
        f"{worst['accuracy']:.2f}% (drop {worst['accuracy_drop']:.2f} percentage points). "
        "Low-bit symmetric quantization has few representable levels, and activation outliers "
        "can force a coarse global scale. Quantization errors accumulate through depthwise "
        "and residual blocks. Per-channel weights mitigate channel range variation, while "
        "FP32 BN/bias exceptions limit the achievable model ratio. No accuracy-retention "
        "guarantee or relative-grading outcome is inferred."
    )
    paragraph("5. Reproducibility", "Heading1")
    env = results["environment"]
    paragraph(
        f"Measured environment: Python {escape(env['python'])}, PyTorch {escape(env['torch'])}, "
        f"torchvision {escape(env['torchvision'])}, NumPy {escape(env['numpy'])}, "
        f"device {escape(env['device'])}; {escape(env['platform'])}. "
        "Seeds: Python, NumPy, torch, data-loader shuffling and train/validation split=42. "
        "Deterministic algorithms are enabled; cuDNN benchmarking is disabled. Exact "
        "bitwise reproduction requires the same hardware/software. Dependency pins and "
        "transitive lockfile are in pyproject.toml and uv.lock."
    )
    paragraph(
        "Implementation: mobilenet/model.py, training.py, compression.py, evaluation.py and "
        "report.py. Exact commands and artifact paths are in README.md. Tests cover bit "
        "packing/padding, storage reduction, numerical error bounds, zero/nonfinite inputs, "
        "depthwise/linear execution and full-model replacement. No pretrained checkpoint "
        "or synthetic result is used in the final real report."
    )
    SimpleDocTemplate(
        str(output),
        pagesize=(8.27 * inch, 11.69 * inch),
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="CS6886W Assignment 2",
    ).build(story)
    return output
