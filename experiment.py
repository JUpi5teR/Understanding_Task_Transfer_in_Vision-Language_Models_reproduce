"""Experiment module: run transfer learning experiments between tasks."""
import torch
import torch.nn as nn
import numpy as np
import os
from data import get_dataloaders, CLASS_NAMES, NUM_CLASSES
from models import create_model
from train import train_model, evaluate


def pca_2d(features):
    """Simple PCA to 2D using NumPy (no sklearn dependency)."""
    # Center the data
    mean = np.mean(features, axis=0)
    centered = features - mean
    # Compute covariance matrix
    cov = np.cov(centered, rowvar=False)
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Take top 2 eigenvectors
    idx = np.argsort(eigenvalues)[::-1][:2]
    components = eigenvectors[:, idx]
    return centered @ components


def run_single_task(task_key, epochs=12, lr=0.001, device="cpu"):
    """Train a model on a single task from scratch."""
    print(f"\\n=== Training on {task_key} from scratch ===")
    train_loader, val_loader, classes = get_dataloaders(task_key)
    model = create_model(NUM_CLASSES).to(device)
    history, best_acc = train_model(model, train_loader, val_loader, epochs=epochs, lr=lr, device=device)

    criterion = nn.CrossEntropyLoss()
    _, val_acc, preds, targets, features = evaluate(model, val_loader, criterion, device)
    print(f"  Best Val Acc: {best_acc:.1f}%")

    return {
        "model": model,
        "history": history,
        "best_acc": best_acc,
        "val_acc": val_acc,
        "preds": preds,
        "targets": targets,
        "features": features,
    }


def run_transfer(source_task, target_task, epochs_ft=8, device="cpu"):
    """Train on source task, then fine-tune on target task."""
    print(f"\\n=== Transfer: {source_task} -> {target_task} ===")

    train_loader_src, val_loader_src, _ = get_dataloaders(source_task)
    model = create_model(NUM_CLASSES).to(device)
    src_history, src_acc = train_model(model, train_loader_src, val_loader_src,
                                       epochs=10, lr=0.001, device=device)
    print(f"  Source ({source_task}) Acc: {src_acc:.1f}%")

    train_loader_tgt, val_loader_tgt, _ = get_dataloaders(target_task)
    ft_history, ft_acc = train_model(model, train_loader_tgt, val_loader_tgt,
                                     epochs=epochs_ft, lr=0.0005, device=device)
    print(f"  Transfer Target ({target_task}) Acc: {ft_acc:.1f}%")

    criterion = nn.CrossEntropyLoss()
    _, val_acc, preds, targets, features = evaluate(model, val_loader_tgt, criterion, device)
    return {
        "model": model,
        "src_history": src_history,
        "ft_history": ft_history,
        "best_acc": ft_acc,
        "preds": preds,
        "targets": targets,
        "features": features,
    }


def run_experiment(task_keys, epochs_scratch=12, epochs_ft=8, device="cpu"):
    """Run full transfer experiment across all task pairs."""
    results = {}

    print("=" * 60)
    print("PART 1: Training models from scratch on each task")
    print("=" * 60)
    scratch_results = {}
    for task in task_keys:
        result = run_single_task(task, epochs=epochs_scratch, device=device)
        scratch_results[task] = result

    print("\\n" + "=" * 60)
    print("PART 2: Transfer learning between all task pairs")
    print("=" * 60)
    transfer_results = {}
    for src in task_keys:
        transfer_results[src] = {}
        for tgt in task_keys:
            if src == tgt:
                transfer_results[src][tgt] = scratch_results[src]
            else:
                result = run_transfer(src, tgt, epochs_ft=epochs_ft, device=device)
                transfer_results[src][tgt] = result

    scratch_acc = {s: scratch_results[s]["best_acc"] for s in task_keys}
    transfer_acc = {}
    for src in task_keys:
        transfer_acc[src] = {}
        for tgt in task_keys:
            transfer_acc[src][tgt] = transfer_results[src][tgt]["best_acc"]

    print("\\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print("\\nScratch Accuracies:")
    for task, acc in scratch_acc.items():
        print(f"  {task:10s}: {acc:.1f}%")

    print("\\nTransfer Accuracies (Source -> Target):")
    for src in task_keys:
        for tgt in task_keys:
            print(f"  {src:8s} -> {tgt:8s}: {transfer_acc[src][tgt]:.1f}%")

    return {
        "scratch": scratch_results,
        "transfer": transfer_results,
        "scratch_acc": scratch_acc,
        "transfer_acc": transfer_acc,
    }


def collect_features_for_comparison(result, task_key, loader, device):
    """Collect features from a trained model for visualization."""
    model = result["model"]
    model.eval()
    all_features = []
    all_labels = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            _, features = model(inputs, return_features=True)
            all_features.append(features.cpu().numpy())
            all_labels.append(targets.numpy())
    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)
