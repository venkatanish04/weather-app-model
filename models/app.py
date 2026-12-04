import importlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

from flask import Flask, jsonify, send_from_directory, url_for

from .Perceptron_and import perceptron as and_perceptron
from .Perceptron_or import perceptron as or_perceptron

app = Flask(__name__)

INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))
CHARTS_DIR = Path(__file__).resolve().parent.parent / "static" / "charts"


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _create_operation_chart(operation, rows, model_module, filename):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt = _get_pyplot()

    figure, axis = plt.subplots(figsize=(7, 5))
    for row in rows:
        color = "#659b73" if row["output"] else "#8292a0"
        axis.scatter(
            row["x1"],
            row["x2"],
            color=color,
            edgecolors="#365e4d",
            linewidths=2,
            s=170,
            zorder=3,
        )
        axis.annotate(
            str(row["output"]),
            (row["x1"], row["x2"]),
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
            zorder=4,
        )

    w1 = model_module.W1
    w2 = model_module.W2
    bias = model_module.BIAS
    if w2 != 0:
        x_values = (-0.25, 1.25)
        y_values = [
            -(w1 * x_value + bias) / w2
            for x_value in x_values
        ]
        axis.plot(
            x_values,
            y_values,
            color="#a15b4d",
            linewidth=2,
            linestyle="--",
            label="Decision boundary",
        )

    axis.set(
        title=f"{operation} perceptron decision boundary",
        xlabel="Input x1",
        ylabel="Input x2",
        xticks=(0, 1),
        yticks=(0, 1),
        xlim=(-0.25, 1.25),
        ylim=(-0.25, 1.25),
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(CHARTS_DIR / filename, dpi=160)
    plt.close(figure)
    return url_for("chart_file", filename=filename)


def _create_transfer_charts(losses, accuracies, matrix, class_names, filename_prefix):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt = _get_pyplot()
    epoch_numbers = list(range(1, len(losses) + 1))

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epoch_numbers, losses, marker="o", color="#5e8b6a")
    axis.set(
        title="Training loss",
        xlabel="Epoch",
        ylabel="Loss",
        xticks=epoch_numbers,
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    loss_filename = f"{filename_prefix}_training_loss.png"
    figure.savefig(CHARTS_DIR / loss_filename, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epoch_numbers, accuracies, marker="o", color="#6389a1")
    axis.set(
        title="Training accuracy",
        xlabel="Epoch",
        ylabel="Accuracy",
        ylim=(0, 1),
        xticks=epoch_numbers,
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    accuracy_filename = f"{filename_prefix}_training_accuracy.png"
    figure.savefig(CHARTS_DIR / accuracy_filename, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6))
    heatmap = axis.imshow(matrix, cmap="Blues")
    axis.set(
        title="Confusion matrix",
        xlabel="Predicted class",
        ylabel="Actual class",
        xticks=list(range(len(class_names))),
        yticks=list(range(len(class_names))),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    axis.tick_params(axis="x", labelrotation=35)
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            text_color = "white" if count > matrix.max() / 2 else "#17211e"
            axis.text(
                column_index,
                row_index,
                str(count),
                ha="center",
                va="center",
                color=text_color,
            )
    figure.colorbar(heatmap, ax=axis, label="Image count")
    figure.tight_layout()
    matrix_filename = f"{filename_prefix}_confusion_matrix.png"
    figure.savefig(CHARTS_DIR / matrix_filename, dpi=160)
    plt.close(figure)

    return {
        "loss": url_for("chart_file", filename=loss_filename),
        "accuracy": url_for("chart_file", filename=accuracy_filename),
        "confusion_matrix": url_for("chart_file", filename=matrix_filename),
    }


def _create_sample_predictions(test_loader, predicted, class_names, filename_prefix):
    test_subset = test_loader.dataset
    dataset_samples = test_subset.dataset.samples
    test_indices = test_subset.indices
    samples = []
    samples_per_class = {name: 0 for name in class_names}

    for prediction_index, dataset_index in enumerate(test_indices):
        image_path, actual_index = dataset_samples[dataset_index]
        actual_class = class_names[int(actual_index)]
        if samples_per_class[actual_class] >= 2:
            continue

        predicted_class = class_names[int(predicted[prediction_index])]
        sample_filename = (
            f"{filename_prefix}_sample_{len(samples) + 1:02d}_"
            f"{actual_class.lower()}_{Path(image_path).name}"
        )
        shutil.copy2(image_path, CHARTS_DIR / sample_filename)
        samples.append(
            {
                "image_url": url_for("chart_file", filename=sample_filename),
                "filename": Path(image_path).name,
                "actual": actual_class,
                "predicted": predicted_class,
                "correct": actual_class == predicted_class,
            }
        )
        samples_per_class[actual_class] += 1

    return samples


@app.get("/api/charts/<path:filename>")
def chart_file(filename):
    return send_from_directory(CHARTS_DIR, filename)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/perceptron/and")
def and_operation():
    rows = [
        {"x1": x1, "x2": x2, "output": and_perceptron(x1, x2)}
        for x1, x2 in INPUTS
    ]
    chart_url = _create_operation_chart(
        "AND",
        rows,
        __import__(
            "models.Perceptron_and",
            fromlist=["W1", "W2", "BIAS"],
        ),
        filename="perceptron_and.png",
    )
    return jsonify({"operation": "AND", "rows": rows, "chart_url": chart_url})


@app.get("/api/perceptron/or")
def or_operation():
    rows = [
        {"x1": x1, "x2": x2, "output": or_perceptron(x1, x2)}
        for x1, x2 in INPUTS
    ]
    chart_url = _create_operation_chart(
        "OR",
        rows,
        __import__(
            "models.Perceptron_or",
            fromlist=["W1", "W2", "BIAS"],
        ),
        filename="perceptron_or.png",
    )
    return jsonify({"operation": "OR", "rows": rows, "chart_url": chart_url})


@app.get("/api/mlp-xor")
def mlp_xor():
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "models.mlp_xor"],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return jsonify({"error": "MLP XOR training timed out"}), 504
    except subprocess.CalledProcessError as error:
        return jsonify(
            {"error": error.stderr.strip() or "MLP XOR training failed"}
        ), 500

    rows = []
    row_pattern = re.compile(r"^\s*([01])\s+([01])\s+\|\s*([01])\s*\|\s*([01])\s*$")
    for line in completed.stdout.splitlines():
        match = row_pattern.match(line)
        if match:
            x1, x2, expected, predicted = (int(value) for value in match.groups())
            rows.append(
                {
                    "x1": x1,
                    "x2": x2,
                    "expected": expected,
                    "predicted": predicted,
                }
            )

    if not rows:
        return jsonify({"error": "MLP XOR did not return any predictions"}), 500

    accuracy = sum(row["expected"] == row["predicted"] for row in rows) / len(rows)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt = _get_pyplot()
    from matplotlib.lines import Line2D

    figure, axis = plt.subplots(figsize=(7, 5))
    for row in rows:
        expected_color = "#659b73" if row["expected"] else "#8292a0"
        edge_color = "#365e4d" if row["expected"] == row["predicted"] else "#bd5748"
        axis.scatter(
            row["x1"],
            row["x2"],
            color=expected_color,
            edgecolors=edge_color,
            linewidths=2.5,
            s=150,
            zorder=3,
        )
        axis.annotate(
            f"expected {row['expected']}, predicted {row['predicted']}",
            (row["x1"], row["x2"]),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=8,
        )

    axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="white",
                markerfacecolor="#8292a0",
                markeredgecolor="#365e4d",
                label="Expected class 0",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="white",
                markerfacecolor="#659b73",
                markeredgecolor="#365e4d",
                label="Expected class 1",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="white",
                markerfacecolor="white",
                markeredgecolor="#bd5748",
                label="Incorrect prediction",
            ),
        ],
        loc="lower right",
        fontsize=8,
    )
    axis.set(
        title=f"MLP XOR predictions ({accuracy:.0%} accuracy)",
        xlabel="Input x1",
        ylabel="Input x2",
        xticks=(0, 1),
        yticks=(0, 1),
        xlim=(-0.4, 1.8),
        ylim=(-0.4, 1.4),
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(CHARTS_DIR / "mlp_xor_predictions.png", dpi=160)
    plt.close(figure)

    return jsonify(
        {
            "model": "MLP XOR",
            "accuracy": accuracy,
            "rows": rows,
            "chart_url": url_for(
                "chart_file", filename="mlp_xor_predictions.png"
            ),
        }
    )


def _run_transfer_model(module_name, display_name):
    try:
        import torch
        from sklearn.metrics import classification_report, confusion_matrix

        model_module = importlib.import_module(f".{module_name}", package=__package__)
    except ModuleNotFoundError as error:
        return jsonify(
            {
                "error": (
                    f"Missing dependency '{error.name}'. "
                    "Install the project requirements and try again."
                )
            }
        ), 503

    if not Path(model_module.DATASET_PATH).is_dir():
        return jsonify(
            {"error": f"Dataset directory not found: {model_module.DATASET_PATH}"}
        ), 404

    torch.manual_seed(42)
    train_loader, test_loader, class_names = model_module.load_data()
    if module_name == "cnn":
        model = model_module.build_model(len(class_names)).to(model_module.DEVICE)
        losses, accuracies = model_module.train(model, train_loader)
        predictions, labels, _ = model_module.evaluate(
            model, test_loader, class_names
        )
    else:
        model, criterion, optimizer = model_module.build_model(len(class_names))
        model.to(model_module.DEVICE)
        losses, accuracies = model_module.train_model(
            model, train_loader, criterion, optimizer
        )

        prediction_batches, label_batches = [], []
        model.eval()
        with torch.no_grad():
            for images, batch_labels in test_loader:
                outputs = model(images.to(model_module.DEVICE))
                prediction_batches.append(outputs.argmax(1).cpu())
                label_batches.append(batch_labels)

        predictions = torch.cat(prediction_batches)
        labels = torch.cat(label_batches)
    actual = labels.numpy()
    predicted = predictions.numpy()
    class_ids = list(range(len(class_names)))
    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=class_ids)
    chart_urls = _create_transfer_charts(
        losses,
        accuracies,
        matrix,
        class_names,
        module_name,
    )
    sample_predictions = _create_sample_predictions(
        test_loader,
        predicted,
        class_names,
        module_name,
    )

    return jsonify(
        {
            "model": display_name,
            "classes": class_names,
            "train_samples": len(train_loader.dataset),
            "test_samples": len(test_loader.dataset),
            "epochs": len(losses),
            "test_accuracy": float((predictions == labels).float().mean().item()),
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "chart_urls": chart_urls,
            "sample_predictions": sample_predictions,
        }
    )


@app.get("/api/resnet18")
def resnet18():
    return _run_transfer_model("resnet18", "ResNet-18")


@app.get("/api/convnext")
def convnext():
    return _run_transfer_model("convnext", "ConvNeXt-Tiny")


@app.get("/api/efficientnet")
def efficientnet():
    return _run_transfer_model("efficientnet", "EfficientNet-B0")


@app.get("/api/cnn")
def cnn():
    return _run_transfer_model("cnn", "CNN")


@app.get("/api/ann")
def ann():
    try:
        import numpy as np
        import torch
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import classification_report, confusion_matrix

        from . import ann as ann_model
    except ModuleNotFoundError as error:
        return jsonify(
            {
                "error": (
                    f"Missing dependency '{error.name}'. "
                    "Install the project requirements and try again."
                )
            }
        ), 503

    if not Path(ann_model.DATASET_PATH).is_dir():
        return jsonify(
            {"error": f"Dataset directory not found: {ann_model.DATASET_PATH}"}
        ), 404

    torch.manual_seed(42)
    np.random.seed(42)
    train_loader, test_loader, class_names = ann_model.load_data()
    model = ann_model.build_model(len(class_names)).to(ann_model.DEVICE)
    losses, accuracies = ann_model.train(model, train_loader)
    predictions, labels = ann_model.evaluate(model, test_loader, class_names)

    actual = labels.numpy()
    predicted = predictions.numpy()
    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(class_names))),
    )

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    epoch_numbers = list(range(1, len(losses) + 1))

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epoch_numbers, losses, marker="o", color="#5e8b6a")
    axis.set(
        title="ANN training loss",
        xlabel="Epoch",
        ylabel="Loss",
        xticks=epoch_numbers,
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(CHARTS_DIR / "ann_training_loss.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epoch_numbers, accuracies, marker="o", color="#6389a1")
    axis.set(
        title="ANN training accuracy",
        xlabel="Epoch",
        ylabel="Accuracy",
        ylim=(0, 1),
        xticks=epoch_numbers,
    )
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(CHARTS_DIR / "ann_training_accuracy.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6))
    heatmap = axis.imshow(matrix, cmap="Blues")
    axis.set(
        title="ANN confusion matrix",
        xlabel="Predicted class",
        ylabel="Actual class",
        xticks=list(range(len(class_names))),
        yticks=list(range(len(class_names))),
        xticklabels=class_names,
        yticklabels=class_names,
    )
    axis.tick_params(axis="x", labelrotation=35)
    for row_index, row in enumerate(matrix):
        for column_index, count in enumerate(row):
            text_color = "white" if count > matrix.max() / 2 else "#17211e"
            axis.text(
                column_index,
                row_index,
                str(count),
                ha="center",
                va="center",
                color=text_color,
            )
    figure.colorbar(heatmap, ax=axis, label="Image count")
    figure.tight_layout()
    figure.savefig(CHARTS_DIR / "ann_confusion_matrix.png", dpi=160)
    plt.close(figure)

    test_subset = test_loader.dataset
    dataset_samples = test_subset.dataset.samples
    test_indices = test_subset.indices
    sample_predictions = []
    samples_per_class = {name: 0 for name in class_names}

    for prediction_index, dataset_index in enumerate(test_indices):
        image_path, actual_index = dataset_samples[dataset_index]
        actual_class = class_names[int(actual_index)]

        if samples_per_class[actual_class] >= 2:
            continue

        predicted_class = class_names[int(predicted[prediction_index])]
        sample_filename = (
            f"ann_sample_{len(sample_predictions) + 1:02d}_"
            f"{actual_class.lower()}_{Path(image_path).name}"
        )
        shutil.copy2(image_path, CHARTS_DIR / sample_filename)
        sample_predictions.append(
            {
                "image_url": url_for("chart_file", filename=sample_filename),
                "filename": Path(image_path).name,
                "actual": actual_class,
                "predicted": predicted_class,
                "correct": actual_class == predicted_class,
            }
        )
        samples_per_class[actual_class] += 1

    chart_urls = {
        "loss": url_for("chart_file", filename="ann_training_loss.png"),
        "accuracy": url_for("chart_file", filename="ann_training_accuracy.png"),
        "confusion_matrix": url_for(
            "chart_file", filename="ann_confusion_matrix.png"
        ),
    }

    return jsonify(
        {
            "model": "ANN",
            "classes": class_names,
            "train_samples": len(train_loader.dataset),
            "test_samples": len(test_loader.dataset),
            "test_accuracy": float((predictions == labels).float().mean().item()),
            "epochs": [
                {
                    "epoch": index + 1,
                    "loss": float(loss),
                    "accuracy": float(accuracy),
                }
                for index, (loss, accuracy) in enumerate(zip(losses, accuracies))
            ],
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "sample_predictions": sample_predictions,
            "chart_urls": chart_urls,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
