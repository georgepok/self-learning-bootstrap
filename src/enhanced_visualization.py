"""
Enhanced visualization utilities with detailed training metrics.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict
import json


def plot_comprehensive_training_analysis(
    train_history: List[Dict],
    val_history: List[Dict],
    save_dir: Path,
    show: bool = False
):
    """
    Create comprehensive training analysis with multiple visualizations.

    Args:
        train_history: List of training metrics per epoch
        val_history: List of validation metrics per epoch
        save_dir: Directory to save plots
        show: Whether to show plots interactively
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(train_history) + 1))

    # Figure 1: 6-panel comprehensive view
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Panel 1: Loss curves with learning rate
    ax1 = fig.add_subplot(gs[0, 0])
    train_loss = [h['loss'] for h in train_history]
    val_loss = [h['loss'] for h in val_history]
    ax1.plot(epochs, train_loss, 'b-', label='Train Loss', marker='o', linewidth=2)
    ax1.plot(epochs, val_loss, 'r-', label='Val Loss', marker='s', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Loss Convergence', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Accuracy curves
    ax2 = fig.add_subplot(gs[0, 1])
    train_acc = [h['accuracy'] for h in train_history]
    val_acc = [h['accuracy'] for h in val_history]
    ax2.plot(epochs, train_acc, 'b-', label='Train Acc', marker='o', linewidth=2)
    ax2.plot(epochs, val_acc, 'r-', label='Val Acc', marker='s', linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Baseline')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Accuracy', fontsize=11)
    ax2.set_title('Accuracy Progress', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])

    # Panel 3: F1 Score with best marker
    ax3 = fig.add_subplot(gs[0, 2])
    val_f1 = [h.get('f1', 0) for h in val_history]
    ax3.plot(epochs, val_f1, 'g-', marker='^', linewidth=2.5, markersize=8)
    best_f1_idx = np.argmax(val_f1)
    ax3.plot(epochs[best_f1_idx], val_f1[best_f1_idx], 'r*', markersize=25,
             label=f'Best: {val_f1[best_f1_idx]:.4f} @E{epochs[best_f1_idx]}')
    ax3.set_xlabel('Epoch', fontsize=11)
    ax3.set_ylabel('F1 Score', fontsize=11)
    ax3.set_title('F1 Score Evolution', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1.05])

    # Panel 4: Precision vs Recall
    ax4 = fig.add_subplot(gs[1, 0])
    val_precision = [h.get('precision', 0) for h in val_history]
    val_recall = [h.get('recall', 0) for h in val_history]
    ax4.plot(epochs, val_precision, 'm-', label='Precision', marker='d', linewidth=2)
    ax4.plot(epochs, val_recall, 'c-', label='Recall', marker='v', linewidth=2)
    ax4.set_xlabel('Epoch', fontsize=11)
    ax4.set_ylabel('Score', fontsize=11)
    ax4.set_title('Precision & Recall', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, 1.05])

    # Panel 5: Train/Val Gap Analysis
    ax5 = fig.add_subplot(gs[1, 1])
    acc_gap = [t - v for t, v in zip(train_acc, val_acc)]
    loss_gap = [v - t for t, v in zip(train_loss, val_loss)]
    ax5.plot(epochs, acc_gap, 'b-', label='Acc Gap (Train-Val)', marker='o', linewidth=2)
    ax5_twin = ax5.twinx()
    ax5_twin.plot(epochs, loss_gap, 'r-', label='Loss Gap (Val-Train)', marker='s', linewidth=2)
    ax5.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax5.set_xlabel('Epoch', fontsize=11)
    ax5.set_ylabel('Accuracy Gap', fontsize=11, color='b')
    ax5_twin.set_ylabel('Loss Gap', fontsize=11, color='r')
    ax5.set_title('Overfitting Analysis', fontsize=13, fontweight='bold')
    ax5.tick_params(axis='y', labelcolor='b')
    ax5_twin.tick_params(axis='y', labelcolor='r')
    ax5.grid(True, alpha=0.3)

    # Panel 6: Metric Improvements
    ax6 = fig.add_subplot(gs[1, 2])
    if len(val_f1) > 1:
        f1_improvements = [val_f1[i] - val_f1[i-1] for i in range(1, len(val_f1))]
        f1_improvements.insert(0, 0)  # First epoch has no improvement
        colors = ['green' if x > 0 else 'red' if x < 0 else 'gray' for x in f1_improvements]
        ax6.bar(epochs, f1_improvements, color=colors, alpha=0.7, edgecolor='black')
        ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax6.set_xlabel('Epoch', fontsize=11)
        ax6.set_ylabel('F1 Δ from Previous Epoch', fontsize=11)
        ax6.set_title('Epoch-to-Epoch F1 Change', fontsize=13, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')

    # Panel 7: Loss Breakdown (Train vs Val)
    ax7 = fig.add_subplot(gs[2, 0])
    width = 0.35
    x = np.arange(len(epochs))
    ax7.bar(x - width/2, train_loss, width, label='Train Loss', alpha=0.8, color='blue')
    ax7.bar(x + width/2, val_loss, width, label='Val Loss', alpha=0.8, color='red')
    ax7.set_xlabel('Epoch', fontsize=11)
    ax7.set_ylabel('Loss', fontsize=11)
    ax7.set_title('Loss Comparison by Epoch', fontsize=13, fontweight='bold')
    ax7.set_xticks(x)
    ax7.set_xticklabels(epochs)
    ax7.legend(fontsize=10)
    ax7.grid(True, alpha=0.3, axis='y')

    # Panel 8: Metrics Dashboard (Final Epoch)
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.axis('off')
    final_metrics = val_history[-1]
    best_metrics = val_history[best_f1_idx]

    dashboard_text = f"""
    FINAL EPOCH METRICS (E{len(epochs)}):
    ─────────────────────────────
    Accuracy:   {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)
    Precision:  {final_metrics.get('precision', 0):.4f}
    Recall:     {final_metrics.get('recall', 0):.4f}
    F1 Score:   {final_metrics.get('f1', 0):.4f}
    Loss:       {final_metrics['loss']:.4f}

    BEST EPOCH METRICS (E{epochs[best_f1_idx]}):
    ─────────────────────────────
    Accuracy:   {best_metrics['accuracy']:.4f} ({best_metrics['accuracy']*100:.2f}%)
    Precision:  {best_metrics.get('precision', 0):.4f}
    Recall:     {best_metrics.get('recall', 0):.4f}
    F1 Score:   {best_metrics.get('f1', 0):.4f}
    Loss:       {best_metrics['loss']:.4f}

    TRAINING SUMMARY:
    ─────────────────────────────
    Total Epochs:        {len(epochs)}
    Best Epoch:          {epochs[best_f1_idx]}
    Final Train Loss:    {train_history[-1]['loss']:.4f}
    Final Val Loss:      {val_history[-1]['loss']:.4f}
    Loss Improvement:    {train_history[0]['loss'] - train_history[-1]['loss']:.4f}
    """

    ax8.text(0.05, 0.95, dashboard_text, transform=ax8.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Panel 9: All Metrics Radar (Final Epoch)
    ax9 = fig.add_subplot(gs[2, 2], projection='polar')
    categories = ['Accuracy', 'Precision', 'Recall', 'F1']
    values = [
        final_metrics['accuracy'],
        final_metrics.get('precision', 0),
        final_metrics.get('recall', 0),
        final_metrics.get('f1', 0)
    ]

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    ax9.plot(angles, values, 'o-', linewidth=2, color='blue')
    ax9.fill(angles, values, alpha=0.25, color='blue')
    ax9.set_xticks(angles[:-1])
    ax9.set_xticklabels(categories, fontsize=10)
    ax9.set_ylim(0, 1)
    ax9.set_title('Final Metrics Radar', fontsize=13, fontweight='bold', pad=20)
    ax9.grid(True)

    plt.suptitle('Comprehensive Training Analysis', fontsize=16, fontweight='bold', y=0.995)

    save_path = save_dir / 'comprehensive_training_analysis.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Comprehensive analysis saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_loss_landscape(train_history: List[Dict], val_history: List[Dict], save_dir: Path):
    """Plot loss landscape over training."""
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(train_history) + 1))
    train_loss = [h['loss'] for h in train_history]
    val_loss = [h['loss'] for h in val_history]

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))

    ax.plot(epochs, train_loss, 'b-o', label='Training Loss', linewidth=2.5, markersize=8)
    ax.plot(epochs, val_loss, 'r-s', label='Validation Loss', linewidth=2.5, markersize=8)

    # Add gradient shading
    ax.fill_between(epochs, train_loss, alpha=0.2, color='blue')
    ax.fill_between(epochs, val_loss, alpha=0.2, color='red')

    # Mark minimum loss
    min_val_loss_idx = np.argmin(val_loss)
    ax.plot(epochs[min_val_loss_idx], val_loss[min_val_loss_idx], 'g*',
            markersize=25, label=f'Min Val Loss: {val_loss[min_val_loss_idx]:.4f} @E{epochs[min_val_loss_idx]}')

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('Loss Landscape During Training', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.4, linestyle='--')

    # Add loss reduction annotations
    total_train_reduction = train_loss[0] - train_loss[-1]
    total_val_reduction = val_loss[0] - val_loss[-1]

    ax.annotate(f'Train Δ: -{total_train_reduction:.4f}',
                xy=(len(epochs), train_loss[-1]),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='blue', alpha=0.3),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    ax.annotate(f'Val Δ: -{total_val_reduction:.4f}',
                xy=(len(epochs), val_loss[-1]),
                xytext=(10, -30), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='red', alpha=0.3),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    plt.tight_layout()
    save_path = save_dir / 'loss_landscape.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Loss landscape saved to: {save_path}")
    plt.close()


def save_detailed_metrics_json(
    train_history: List[Dict],
    val_history: List[Dict],
    save_path: Path
):
    """Save detailed metrics to JSON for further analysis."""
    metrics_data = {
        'train_history': train_history,
        'val_history': val_history,
        'summary': {
            'total_epochs': len(train_history),
            'best_epoch': int(np.argmax([h.get('f1', 0) for h in val_history])) + 1,
            'best_f1': float(max([h.get('f1', 0) for h in val_history])),
            'final_train_loss': float(train_history[-1]['loss']),
            'final_val_loss': float(val_history[-1]['loss']),
            'final_val_accuracy': float(val_history[-1]['accuracy']),
            'final_val_f1': float(val_history[-1].get('f1', 0))
        }
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)

    print(f"✓ Detailed metrics saved to: {save_path}")


if __name__ == "__main__":
    print("Enhanced visualization module loaded successfully!")
