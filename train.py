"""Train and evaluate CIFAR-10 CNNs.

The official 10,000-image test set is never used for training or model
selection. Validation is a seeded 5,000-image slice of the 50,000 training
images. Augmentation is applied only to the remaining 45,000 training images.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib

# Headless training should not open a window. Jupyter sets its own backend.
if "ipykernel" not in sys.modules and os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from model import count_parameters, create_model

SEED = 42
BATCH_SIZE = 64
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
# Standard per-channel statistics of the CIFAR-10 training set.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path.home() / ".cache" / "cifar10"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

EXPERIMENTS = (
    {
        "experiment": "baseline_no_augmentation",
        "model": "baseline",
        "augment": False,
        "notes": "Shallow CNN. No augmentation, so it is the reference for the augmentation effect.",
    },
    {
        "experiment": "baseline_with_augmentation",
        "model": "baseline",
        "augment": True,
        "notes": "Same baseline CNN with flip, rotation, padded crop, and mild color jitter.",
    },
    {
        "experiment": "advanced_with_augmentation",
        "model": "advanced",
        "augment": True,
        "notes": "Mini-VGG with batch norm, dropout, and global average pooling.",
    },
    {
        "experiment": "resnet18_transfer",
        "model": "resnet18",
        "augment": True,
        "notes": "ImageNet ResNet-18 fine-tuned at 224x224 with the same optimizer schedule.",
    },
)


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch. Augmentation remains stochastic.

    cuDNN autotuning stays on. Forcing deterministic kernels makes the
    224x224 ResNet step several times slower on a laptop GPU, and it does
    not fix the random crop and flip. The seed still fixes the split and
    the initial weights.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Autotune is much faster for the 224x224 ResNet than the default kernel.
        torch.backends.cudnn.benchmark = True


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class IndexedCIFAR(Dataset):
    """Apply one transform to a fixed index subset of a PIL CIFAR dataset.

    Train and validation must not share a transform object. Splitting after
    the transform is attached would augment the validation images as well.
    """

    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image, label = self.base[self.indices[item]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def split_indices(n_items, val_size, seed):
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n_items, generator=generator).tolist()
    return permutation[val_size:], permutation[:val_size]


def build_transform(train, augment, model_name):
    """CIFAR normalization for the CNNs. ImageNet normalization for ResNet."""
    use_imagenet = model_name == "resnet18"
    mean = IMAGENET_MEAN if use_imagenet else CIFAR_MEAN
    std = IMAGENET_STD if use_imagenet else CIFAR_STD
    ops = []
    if train and augment:
        ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ]
        )
    # ResNet upsamples 32x32 to 224x224 inside the model, on the training device.
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(ops)


def normalization_stats(model_name):
    if model_name == "resnet18":
        return IMAGENET_MEAN, IMAGENET_STD
    return CIFAR_MEAN, CIFAR_STD


def make_loaders(data_dir, model_name, batch_size, seed, augment, num_workers=0):
    """Return train, validation, and official-test loaders plus raw training data."""
    base_train = datasets.CIFAR10(data_dir, train=True, download=True, transform=None)
    base_test = datasets.CIFAR10(data_dir, train=False, download=True, transform=None)
    train_idx, val_idx = split_indices(len(base_train), 5000, seed)
    train_set = IndexedCIFAR(base_train, train_idx, build_transform(True, augment, model_name))
    val_set = IndexedCIFAR(base_train, val_idx, build_transform(False, False, model_name))
    test_set = IndexedCIFAR(
        base_test,
        range(len(base_test)),
        build_transform(False, False, model_name),
    )
    generator = torch.Generator().manual_seed(seed)
    common = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader, base_train, train_idx, val_idx


def _style():
    sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(base_train, path):
    """10 rows (classes) by 10 example training images."""
    chosen = {label: [] for label in range(10)}
    targets = list(base_train.targets)
    for index, label in enumerate(targets):
        if len(chosen[label]) < 10:
            chosen[label].append(index)
        if all(len(items) == 10 for items in chosen.values()):
            break
    fig, axes = plt.subplots(10, 10, figsize=(12, 12))
    for row in range(10):
        for col in range(10):
            image, _ = base_train[chosen[row][col]]
            axes[row, col].imshow(image)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(CLASS_NAMES[row], rotation=0, labelpad=36, va="center", fontsize=8)
    fig.suptitle("Ten training examples from each CIFAR-10 class", y=0.995)
    fig.tight_layout()
    _save(fig, path)


def plot_pixel_distribution(base_train, path, sample_size=2000):
    """Histogram of raw 0-255 pixel values, before normalization."""
    pixels = np.stack([np.asarray(base_train[i][0], dtype=np.uint8) for i in range(sample_size)])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ("#d62728", "#2ca02c", "#1f77b4")
    labels = ("Red", "Green", "Blue")
    for channel, color, label in zip(range(3), colors, labels):
        ax.hist(
            pixels[:, :, :, channel].ravel(),
            bins=64,
            range=(0, 255),
            density=True,
            histtype="step",
            linewidth=1.6,
            color=color,
            label=label,
        )
    ax.set_xlabel("Pixel value")
    ax.set_ylabel("Density")
    ax.set_title(f"Pixel-value distribution ({sample_size} training images)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_class_balance(base_train, train_idx, val_idx, path):
    targets = np.asarray(base_train.targets)
    train_counts = np.bincount(targets[train_idx], minlength=10)
    val_counts = np.bincount(targets[val_idx], minlength=10)
    x = np.arange(10)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.18, train_counts, width=0.36, label="Train (45,000)")
    ax.bar(x + 0.18, val_counts, width=0.36, label="Validation (5,000)")
    ax.set_xticks(x, CLASS_NAMES, rotation=30, ha="right")
    ax.set_ylabel("Images")
    ax.set_title("Class balance after the seeded train/validation split")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def save_eda_plots(base_train, train_idx, val_idx, output_dir):
    _style()
    plot_sample_grid(base_train, output_dir / "sample_images_grid.png")
    plot_pixel_distribution(base_train, output_dir / "pixel_distribution.png")
    plot_class_balance(base_train, train_idx, val_idx, output_dir / "class_balance.png")


def _batches(loader, desc):
    """Yield batches and print progress as new lines when stdout is not a terminal.

    A tqdm bar rewrites one line with a carriage return. Captured logs keep
    the first snapshot, which looks like a hang. A real terminal still gets the bar.
    """
    total = len(loader)
    interactive = sys.stderr.isatty()
    iterator = tqdm(loader, leave=False, desc=desc) if interactive else loader
    for step, batch in enumerate(iterator, start=1):
        yield batch
        if not interactive and (step == 1 or step % 100 == 0 or step == total):
            print(f"{desc} {step}/{total}", flush=True)


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in _batches(loader, "train" if train else "eval"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def fit(model, train_loader, val_loader, device, epochs, lr, weight_decay, history_path, checkpoint_path, model_name):
    """Adam, plateau scheduling, and early stopping on validation accuracy."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # The scheduler watches validation loss. Early stopping watches accuracy.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    history = []
    best_val = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    patience = 15

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_loss)
        elapsed = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "training_accuracy": train_acc,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
                "learning_rate": learning_rate,
                "epoch_time_seconds": elapsed,
            }
        )
        if history_path is not None:
            pd.DataFrame(history).to_csv(history_path, index=False)

        improved = val_acc > best_val
        if improved:
            best_val = val_acc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
            if checkpoint_path is not None:
                save_checkpoint(checkpoint_path, model_name, best_state, best_val, best_epoch)
        else:
            wait += 1

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"lr {learning_rate:.6f} | {elapsed:.1f}s",
            flush=True,
        )
        if wait >= patience:
            print(f"Early stopping at epoch {epoch}. Best validation accuracy {best_val:.4f} at epoch {best_epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_val, best_epoch


def save_checkpoint(path, model_name, state, val_accuracy, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "state_dict": state,
            "best_validation_accuracy": val_accuracy,
            "best_epoch": epoch,
            "classes": CLASS_NAMES,
        },
        path,
    )


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = create_model(checkpoint["model_name"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def predict(model, loader, device):
    criterion = nn.CrossEntropyLoss(reduction="sum")
    labels_all = []
    predictions_all = []
    total_loss = 0.0
    total = 0
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            predictions_all.append(logits.argmax(dim=1).cpu())
            labels_all.append(labels.cpu())
            total += labels.size(0)
    y_true = torch.cat(labels_all).numpy()
    y_pred = torch.cat(predictions_all).numpy()
    return y_true, y_pred, total_loss / total


def plot_history(history, path):
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(frame["epoch"], frame["training_loss"], label="Train")
    axes[0].plot(frame["epoch"], frame["validation_loss"], label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)
    axes[1].plot(frame["epoch"], frame["training_accuracy"], label="Train")
    axes[1].plot(frame["epoch"], frame["validation_accuracy"], label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test confusion matrix")
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right")
    fig.tight_layout()
    _save(fig, path)


def plot_per_class(accuracies, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(CLASS_NAMES, accuracies, color="#4C78A8")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-class test accuracy")
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    _save(fig, path)


def denormalize(image, mean, std):
    mean = torch.tensor(mean, dtype=image.dtype, device=image.device)[:, None, None]
    std = torch.tensor(std, dtype=image.dtype, device=image.device)[:, None, None]
    return (image * std + mean).clamp(0, 1)


def plot_misclassified(model, loader, device, mean, std, path, limit=16):
    collected = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu()
            for image, true_label, pred_label in zip(images, labels, predictions):
                if int(true_label) != int(pred_label):
                    collected.append((image, int(true_label), int(pred_label)))
                if len(collected) >= limit:
                    break
            if len(collected) >= limit:
                break
    cols = 4
    rows = max(1, int(np.ceil(max(len(collected), 1) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    if not collected:
        axes[0].set_title("No misclassified test images")
    for ax, (image, true_label, pred_label) in zip(axes, collected):
        view = denormalize(image, mean, std).permute(1, 2, 0).cpu().numpy()
        ax.imshow(view)
        ax.set_title(f"T: {CLASS_NAMES[true_label]}\nP: {CLASS_NAMES[pred_label]}", fontsize=8)
    fig.suptitle("Misclassified test images")
    fig.tight_layout()
    _save(fig, path)


def _scaled_filter(kernel):
    kernel = kernel.detach().cpu().float()
    low, high = kernel.min(), kernel.max()
    return ((kernel - low) / (high - low + 1e-8)).permute(1, 2, 0).numpy()


def convolution_layers(model):
    """First and last Conv2d modules, including torchvision ResNet-18."""
    if hasattr(model, "first_conv") and hasattr(model, "last_conv"):
        return model.first_conv, model.last_conv
    return model.conv1, model.layer4[-1].conv2


def example_indices_by_class(dataset):
    """First dataset index of every class, read from labels without decoding images."""
    selected = {}
    targets = dataset.base.targets
    for local_index, base_index in enumerate(dataset.indices):
        label = int(targets[base_index])
        if label not in selected:
            selected[label] = local_index
        if len(selected) == 10:
            break
    return [selected[class_id] for class_id in range(10)]


def plot_filters_and_maps(model, dataset, device, mean, std, path):
    """First-convolution kernels and the feature maps of one test image."""
    first_conv, _ = convolution_layers(model)
    weight = first_conv.weight.detach().cpu()
    image, label = dataset[0]
    model.eval()
    captured = {}

    def hook(_module, _inputs, output):
        captured["maps"] = output.detach().cpu()

    handle = first_conv.register_forward_hook(hook)
    with torch.no_grad():
        model(image.unsqueeze(0).to(device))
    handle.remove()
    maps = captured["maps"][0]
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.5))
    for index, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if index < 16:
            ax.imshow(_scaled_filter(weight[index]), interpolation="nearest")
            if index == 0:
                ax.set_title("Filters", fontsize=8, loc="left")
        else:
            activation = maps[index - 16]
            activation = (activation - activation.min()) / (activation.max() - activation.min() + 1e-8)
            ax.imshow(activation.numpy(), cmap="magma")
            if index == 16:
                ax.set_title("Feature maps", fontsize=8, loc="left")
    fig.suptitle(f"First convolutional layer for a test {CLASS_NAMES[label]}")
    fig.tight_layout()
    _save(fig, path)


def grad_cam(model, image, device, class_index=None):
    """Grad-CAM from hooks on the final convolutional layer. No external package."""
    activations = []
    gradients = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    _, last_conv = convolution_layers(model)
    handle_forward = last_conv.register_forward_hook(forward_hook)
    handle_backward = last_conv.register_full_backward_hook(backward_hook)
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(image.unsqueeze(0).to(device))
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[0, class_index]
        score.backward()
        # Channel weights are the spatial mean of the class gradient.
        weights = gradients[0][0].mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * activations[0][0]).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_index, logits.detach()
    finally:
        handle_forward.remove()
        handle_backward.remove()


def _heatmap(cam, size):
    cam_image = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    colored = plt.get_cmap("jet")(np.asarray(cam_image) / 255.0)[..., :3]
    return colored


def plot_gradcam(model, dataset, device, mean, std, path):
    """One test image per class: original beside the Grad-CAM overlay."""
    selected = example_indices_by_class(dataset)
    fig, axes = plt.subplots(4, 5, figsize=(12, 9))
    for class_id in range(10):
        row, col = divmod(class_id, 5)
        image, label = dataset[selected[class_id]]
        cam, prediction, _ = grad_cam(model, image, device)
        view = denormalize(image, mean, std).permute(1, 2, 0).cpu().numpy()
        heat = _heatmap(cam, (view.shape[1], view.shape[0]))
        overlay = np.clip(0.55 * view + 0.45 * heat, 0, 1)
        axes[row * 2, col].imshow(view)
        axes[row * 2, col].set_title(
            f"T: {CLASS_NAMES[int(label)]}\nP: {CLASS_NAMES[prediction]}",
            fontsize=8,
        )
        axes[row * 2 + 1, col].imshow(overlay)
        axes[row * 2, col].axis("off")
        axes[row * 2 + 1, col].axis("off")
    fig.suptitle("Grad-CAM on the final convolutional layer")
    fig.tight_layout()
    _save(fig, path)


def evaluate_and_save(model, test_loader, test_dataset, device, mean, std, output_dir, checkpoint):
    _style()
    y_true, y_pred, test_loss = predict(model, test_loader, device)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(10)), zero_division=0
    )
    per_class_accuracy = matrix.diagonal() / np.maximum(matrix.sum(axis=1), 1)
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    print("\nTest classification report:\n")
    print(report)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {accuracy_score(y_true, y_pred) * 100:.2f}%")

    plot_confusion(matrix, output_dir / "confusion_matrix.png")
    plot_per_class(per_class_accuracy, output_dir / "per_class_accuracy.png")
    plot_misclassified(model, test_loader, device, mean, std, output_dir / "misclassified_images_grid.png")
    plot_filters_and_maps(model, test_dataset, device, mean, std, output_dir / "filters_and_feature_maps.png")
    plot_gradcam(model, test_dataset, device, mean, std, output_dir / "gradcam_examples.png")

    per_class = []
    for index, name in enumerate(CLASS_NAMES):
        per_class.append(
            {
                "class": name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "accuracy": float(per_class_accuracy[index]),
                "support": int(support[index]),
            }
        )
    results = {
        "model": checkpoint.get("model_name"),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "best_validation_accuracy": float(checkpoint.get("best_validation_accuracy", float("nan"))),
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "device": str(device),
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


def upsert_experiment(path, row):
    frame = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing["experiment"] != row["experiment"]]
        frame = pd.concat([existing, frame], ignore_index=True)
    order = [item["experiment"] for item in EXPERIMENTS]
    frame["_order"] = frame["experiment"].map({name: index for index, name in enumerate(order)})
    frame = frame.sort_values("_order", na_position="last").drop(columns="_order")
    frame.to_csv(path, index=False)
    return frame


def run_one(spec, args, device, data_dir, output_dir, save_checkpoint_file, write_history):
    set_seed(args.seed)
    model_name = spec["model"]
    model = create_model(model_name, pretrained=True).to(device)
    parameters = count_parameters(model)
    print("\n" + "=" * 72)
    print(f"Experiment: {spec['experiment']} | device: {device}")
    print(model)
    print(f"Trainable parameters: {parameters:,}")
    print("=" * 72)

    train_loader, val_loader, test_loader, base_train, train_idx, val_idx = make_loaders(
        data_dir, model_name, args.batch_size, args.seed, spec["augment"]
    )
    print(f"Split sizes: train {len(train_loader.dataset)}, val {len(val_loader.dataset)}, test {len(test_loader.dataset)}")
    history_path = output_dir / "training_history.csv" if write_history else None
    checkpoint_path = output_dir / "best_model.pth" if save_checkpoint_file else None
    started = time.perf_counter()
    history, best_val, best_epoch = fit(
        model,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.lr,
        args.weight_decay,
        history_path,
        checkpoint_path,
        model_name,
    )
    minutes = (time.perf_counter() - started) / 60
    mean, std = normalization_stats(model_name)
    y_true, y_pred, _ = predict(model, test_loader, device)
    test_acc = float(accuracy_score(y_true, y_pred))
    row = {
        "experiment": spec["experiment"],
        "augmentation": "yes" if spec["augment"] else "no",
        "model": model_name,
        "parameters": parameters,
        "training time minutes": round(minutes, 2),
        "best validation accuracy": round(float(best_val), 4),
        "test accuracy": round(test_acc, 4),
        "notes": spec["notes"],
    }
    print(
        f"Finished {spec['experiment']}: val {best_val:.4f} at epoch {best_epoch}, "
        f"test {test_acc:.4f}, time {minutes:.2f} min"
    )
    bundle = {
        "row": row,
        "history": history,
        "test_dataset": test_loader.dataset,
        "test_loader": test_loader,
        "mean": mean,
        "std": std,
        "base_train": base_train,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "model_name": model_name,
    }
    return bundle


def print_summary(frame, output_dir):
    ranked = frame.sort_values(
        ["test accuracy", "best validation accuracy"],
        ascending=False,
    )
    best = ranked.iloc[0]
    print("\n" + "=" * 72)
    print(f"Best experiment: {best['experiment']}")
    print(f"Best validation accuracy: {float(best['best validation accuracy']):.4f}")
    print(f"Test accuracy: {float(best['test accuracy']):.4f}")
    print(f"Training time: {float(best['training time minutes']):.2f} min")
    print("Generated files:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(output_dir.parent)}")
    print("=" * 72)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 CNN.")
    parser.add_argument("--model", choices=["baseline", "advanced", "resnet18", "all"], default="advanced")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")

    if args.model == "all":
        specs = list(EXPERIMENTS)
    elif args.model == "baseline" and args.no_augment:
        specs = [EXPERIMENTS[0]]
    elif args.model == "baseline":
        specs = [EXPERIMENTS[1]]
    elif args.model == "advanced":
        specs = [EXPERIMENTS[2]]
        if args.no_augment:
            specs = [{**EXPERIMENTS[2], "experiment": "advanced_no_augmentation", "augment": False,
                      "notes": "Advanced CNN trained without augmentation."}]
    else:
        specs = [EXPERIMENTS[3]]
        if args.no_augment:
            specs = [{**EXPERIMENTS[3], "augment": False, "experiment": "resnet18_no_augmentation",
                      "notes": "ResNet-18 fine-tune without augmentation."}]

    # Exploration uses the unaugmented training images and does not depend on the model.
    explore_loader = make_loaders(args.data_dir, "baseline", args.batch_size, args.seed, augment=False)
    _, _, _, base_train, train_idx, val_idx = explore_loader
    save_eda_plots(base_train, train_idx, val_idx, args.output_dir)

    run_all = args.model == "all"
    frame = None
    advanced_bundle = None
    single_bundle = None
    for spec in specs:
        keep_checkpoint = (not run_all) or spec["model"] == "advanced"
        write_history = (not run_all) or spec["model"] == "advanced"
        bundle = run_one(spec, args, device, args.data_dir, args.output_dir, keep_checkpoint, write_history)
        frame = upsert_experiment(args.output_dir / "experiment_results.csv", bundle["row"])
        single_bundle = bundle
        if spec["model"] == "advanced" and spec["augment"]:
            advanced_bundle = bundle
            if write_history:
                plot_history(bundle["history"], args.output_dir / "loss_accuracy_curves.png")

    if single_bundle is not None and not (run_all and advanced_bundle is not None):
        plot_history(single_bundle["history"], args.output_dir / "loss_accuracy_curves.png")

    # Figures and results.json describe the advanced model when it was trained.
    visual_bundle = advanced_bundle or single_bundle
    checkpoint_path = args.output_dir / "best_model.pth"
    if visual_bundle is not None and checkpoint_path.exists():
        model, checkpoint = load_checkpoint(checkpoint_path, device)
        evaluate_and_save(
            model,
            visual_bundle["test_loader"],
            visual_bundle["test_dataset"],
            device,
            visual_bundle["mean"],
            visual_bundle["std"],
            args.output_dir,
            checkpoint,
        )
    if frame is not None:
        print_summary(frame, args.output_dir)


if __name__ == "__main__":
    main()
