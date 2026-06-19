"""Main entry point - run task transfer experiment with visual outputs."""
import os
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import get_dataloaders, visualize_task_samples, CLASS_NAMES, NUM_CLASSES, TASK_NAMES
from models import create_model
from train import train_model, evaluate
from experiment import run_experiment, collect_features_for_comparison
from visualize import (
    plot_training_history,
    plot_transfer_matrix,
    plot_transfer_improvement,
    plot_feature_tsne_separate,
)
import torch
import torch.nn as nn

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TASK_KEYS = ["shape", "texture", "pattern"]

def main():
    device = "cpu"
    print(f"Using device: {device}")
    print(f"Output dir: {OUTPUT_DIR}")

    print("\\n" + "=" * 60)
    print("Generating task sample visualizations...")
    print("=" * 60)
    for task in TASK_KEYS:
        save_path = os.path.join(OUTPUT_DIR, f"samples_{task}.png")
        visualize_task_samples(task, save_path)
        print(f"  Saved: {save_path}")

    # Run the main experiment
    print("\\n" + "=" * 60)
    print("Running task transfer experiment...")
    print("=" * 60)
    experiment = run_experiment(TASK_KEYS, epochs_scratch=12, epochs_ft=8, device=device)

    # Plot training curves for scratch tasks
    print("\\nGenerating visualizations...")
    histories = [experiment["scratch"][t]["history"] for t in TASK_KEYS]
    plot_training_history(
        histories,
        os.path.join(OUTPUT_DIR, "training_curves.png"),
        "Training Progress (Scratch)"
    )
    print("  Saved: training_curves.png")

    # Transfer matrix
    plot_transfer_matrix(
        experiment["transfer_acc"],
        TASK_KEYS,
        os.path.join(OUTPUT_DIR, "transfer_matrix.png")
    )
    print("  Saved: transfer_matrix.png")

    # Transfer improvement
    scratch_acc_dict = {s: {t: experiment["scratch_acc"][t] for t in TASK_KEYS} for s in TASK_KEYS}
    plot_transfer_improvement(
        scratch_acc_dict,
        experiment["transfer_acc"],
        TASK_KEYS,
        os.path.join(OUTPUT_DIR, "transfer_improvement.png")
    )
    print("  Saved: transfer_improvement.png")

    # Feature space comparison (transfer vs scratch)
    print("\\nGenerating feature space visualizations...")
    tgt_task = TASK_KEYS[1]  # texture
    _, val_loader, _ = get_dataloaders(tgt_task)

    # Scratch features
    scratch_feat, scratch_labels = collect_features_for_comparison(
        experiment["scratch"][tgt_task], tgt_task, val_loader, device
    )

    # Transfer features (from shape -> texture)
    transfer_feat, transfer_labels = collect_features_for_comparison(
        experiment["transfer"]["shape"][tgt_task], tgt_task, val_loader, device
    )

    plot_feature_tsne_separate(
        scratch_feat[:300], transfer_feat[:300],
        scratch_labels[:300],
        CLASS_NAMES[tgt_task],
        os.path.join(OUTPUT_DIR, "feature_comparison.png")
    )
    print("  Saved: feature_comparison.png")

    print("\\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"\\nAll outputs saved to: {OUTPUT_DIR}")
    print("\\nOutput files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"  {f:35s} {size/1024:.1f} KB")

    # Print summary table
    print("\\n" + "-" * 50)
    print("Transfer Accuracy Matrix (Source \\ Target):")
    print("-" * 50)
    header = f"{'':>10s}"
    for t in TASK_KEYS:
        header += f" {t:>10s}"
    print(header)
    for src in TASK_KEYS:
        row = f"{src:>10s}"
        for tgt in TASK_KEYS:
            row += f" {experiment['transfer_acc'][src][tgt]:>9.1f}%"
        print(row)

    print("\\nScratch (from scratch) accuracies:")
    for t in TASK_KEYS:
        print(f"  {t:>10s}: {experiment['scratch_acc'][t]:.1f}%")

if __name__ == "__main__":
    main()
