"""
Visualization utilities for training progress.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict
import json


def plot_training_curves(
    train_history: List[Dict],
    val_history: List[Dict],
    save_path: Path,
    show: bool = False
):
    """
    Plot training and validation curves.

    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        save_path: Path to save the plot
        show: Whether to show the plot interactively
    """
    epochs = list(range(1, len(train_history) + 1))

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Progress', fontsize=16, fontweight='bold')

    # Plot 1: Loss
    ax = axes[0, 0]
    train_loss = [h['loss'] for h in train_history]
    val_loss = [h['loss'] for h in val_history]
    ax.plot(epochs, train_loss, 'b-', label='Train Loss', marker='o')
    ax.plot(epochs, val_loss, 'r-', label='Val Loss', marker='s')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Accuracy
    ax = axes[0, 1]
    train_acc = [h['accuracy'] for h in train_history]
    val_acc = [h['accuracy'] for h in val_history]
    ax.plot(epochs, train_acc, 'b-', label='Train Acc', marker='o')
    ax.plot(epochs, val_acc, 'r-', label='Val Acc', marker='s')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    # Plot 3: F1 Score
    ax = axes[1, 0]
    val_f1 = [h.get('f1', 0) for h in val_history]
    ax.plot(epochs, val_f1, 'g-', label='Val F1', marker='^', linewidth=2)
    # Mark best F1
    best_f1_idx = np.argmax(val_f1)
    ax.plot(epochs[best_f1_idx], val_f1[best_f1_idx], 'r*', markersize=20, label=f'Best F1: {val_f1[best_f1_idx]:.4f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    # Plot 4: Precision & Recall
    ax = axes[1, 1]
    val_precision = [h.get('precision', 0) for h in val_history]
    val_recall = [h.get('recall', 0) for h in val_history]
    ax.plot(epochs, val_precision, 'm-', label='Precision', marker='d')
    ax.plot(epochs, val_recall, 'c-', label='Recall', marker='v')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Score')
    ax.set_title('Precision & Recall Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    # Save plot
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training curves saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_final_summary(
    train_history: List[Dict],
    val_history: List[Dict],
    save_path: Path
):
    """
    Create a final summary visualization.

    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        save_path: Path to save the plot
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    epochs = list(range(1, len(train_history) + 1))

    # Plot multiple metrics
    val_acc = [h['accuracy'] for h in val_history]
    val_f1 = [h.get('f1', 0) for h in val_history]
    val_precision = [h.get('precision', 0) for h in val_history]
    val_recall = [h.get('recall', 0) for h in val_history]

    ax.plot(epochs, val_acc, 'b-', label='Accuracy', marker='o', linewidth=2)
    ax.plot(epochs, val_f1, 'g-', label='F1 Score', marker='^', linewidth=2)
    ax.plot(epochs, val_precision, 'm-', label='Precision', marker='s', linewidth=1.5)
    ax.plot(epochs, val_recall, 'c-', label='Recall', marker='d', linewidth=1.5)

    # Mark best F1
    best_f1_idx = np.argmax(val_f1)
    ax.plot(epochs[best_f1_idx], val_f1[best_f1_idx], 'r*', markersize=25)
    ax.annotate(f'Best F1: {val_f1[best_f1_idx]:.4f}',
                xy=(epochs[best_f1_idx], val_f1[best_f1_idx]),
                xytext=(10, -20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Validation Metrics - Training Summary', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Summary plot saved to: {save_path}")
    plt.close()


def save_metrics_summary(
    train_history: List[Dict],
    val_history: List[Dict],
    save_path: Path
):
    """
    Save a text summary of training metrics.

    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        save_path: Path to save the summary
    """
    best_f1_idx = np.argmax([h.get('f1', 0) for h in val_history])
    best_epoch = best_f1_idx + 1
    best_metrics = val_history[best_f1_idx]

    summary = []
    summary.append("="*70)
    summary.append("TRAINING SUMMARY")
    summary.append("="*70)
    summary.append(f"\nTotal Epochs: {len(train_history)}")
    summary.append(f"Best Epoch: {best_epoch}")
    summary.append(f"\nBest Validation Metrics (Epoch {best_epoch}):")
    summary.append(f"  Loss:      {best_metrics['loss']:.4f}")
    summary.append(f"  Accuracy:  {best_metrics['accuracy']:.4f}")
    summary.append(f"  Precision: {best_metrics.get('precision', 0):.4f}")
    summary.append(f"  Recall:    {best_metrics.get('recall', 0):.4f}")
    summary.append(f"  F1 Score:  {best_metrics.get('f1', 0):.4f}")

    summary.append(f"\nFinal Epoch Metrics:")
    final_metrics = val_history[-1]
    summary.append(f"  Loss:      {final_metrics['loss']:.4f}")
    summary.append(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
    summary.append(f"  F1 Score:  {final_metrics.get('f1', 0):.4f}")

    summary.append("\n" + "="*70)

    summary_text = "\n".join(summary)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        f.write(summary_text)

    print(summary_text)
    print(f"\n✓ Summary saved to: {save_path}")


if __name__ == "__main__":
    # Test visualization
    print("Testing visualization utilities...")

    # Create dummy data
    train_history = [
        {'loss': 0.68, 'accuracy': 0.64},
        {'loss': 0.67, 'accuracy': 0.71},
        {'loss': 0.65, 'accuracy': 0.74},
    ]

    val_history = [
        {'loss': 0.68, 'accuracy': 0.67, 'precision': 0.88, 'recall': 0.64, 'f1': 0.74},
        {'loss': 0.66, 'accuracy': 0.80, 'precision': 0.83, 'recall': 0.91, 'f1': 0.87},
        {'loss': 0.68, 'accuracy': 0.73, 'precision': 0.77, 'recall': 0.91, 'f1': 0.83},
    ]

    # Create test plots
    test_dir = Path("test_plots")
    plot_training_curves(train_history, val_history, test_dir / "training_curves.png")
    plot_final_summary(train_history, val_history, test_dir / "summary.png")
    save_metrics_summary(train_history, val_history, test_dir / "summary.txt")

    print("\n✓ Visualization test complete!")
