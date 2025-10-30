"""
Evaluate trained learning detector model on test set.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import argparse
import logging
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from episode_generator import LearningEpisode
from local_model_client import LocalModelClient, create_local_client_from_config
from learning_detector import LearningDetector, LearningDetectorTrainer, LearningEpisodeDataset
from utils import load_config, set_seed, get_device, print_episode_statistics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_episodes_from_file(file_path: Path):
    """Load episodes from JSONL file."""
    import json
    from episode_generator import LearningEpisode

    episodes = []
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            episode = LearningEpisode(**data)
            episodes.append(episode)

    return episodes


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Learning', 'Learning'],
                yticklabels=['No Learning', 'Learning'])
    plt.title('Confusion Matrix - Test Set', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Add accuracy text
    accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
    plt.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}',
             ha='center', transform=plt.gca().transAxes, fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to: {save_path}")
    plt.close()


def evaluate_model(args):
    """Evaluate model on test set."""

    # Load config
    config = load_config(args.config)
    set_seed(config.get("experiment", {}).get("seed", 42))
    device = get_device(config)

    logger.info("="*70)
    logger.info("MODEL EVALUATION ON TEST SET")
    logger.info("="*70)

    # Initialize model client
    logger.info("\nLoading model client...")
    try:
        lm_client = create_local_client_from_config(config)
        embedding_dim = lm_client.get_hidden_size()
        logger.info(f"✓ Model client loaded (embedding dim: {embedding_dim})")
    except Exception as e:
        logger.error(f"✗ Failed to load model client: {e}")
        return

    # Load test data
    logger.info("\nLoading test data...")
    test_path = Path(__file__).parent.parent / args.test_data

    if not test_path.exists():
        logger.error(f"Test data not found: {test_path}")
        return

    test_episodes = load_episodes_from_file(test_path)
    logger.info(f"✓ Loaded {len(test_episodes)} test episodes")

    print_episode_statistics(test_episodes)

    # Initialize model
    logger.info("\nInitializing model...")
    model = LearningDetector(
        input_dim=embedding_dim,
        hidden_dim=256,
        num_layers=2,
        dropout=0.1
    )

    # Load checkpoint
    logger.info(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint_path = Path(__file__).parent.parent / "models" / args.checkpoint

    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    logger.info("✓ Model loaded successfully")

    # Create trainer for evaluation
    trainer = LearningDetectorTrainer(
        model=model,
        lm_client=lm_client,
        config=config,
        device=device
    )

    # Create test dataset
    test_dataset = LearningEpisodeDataset(test_episodes)
    from torch.utils.data import DataLoader
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Evaluate
    logger.info("\n" + "="*70)
    logger.info("RUNNING EVALUATION...")
    logger.info("="*70)

    test_metrics = trainer.evaluate(test_loader)

    # Print results
    logger.info("\n" + "="*70)
    logger.info("TEST SET RESULTS")
    logger.info("="*70)
    logger.info(f"Loss:      {test_metrics['loss']:.4f}")
    logger.info(f"Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    logger.info(f"Precision: {test_metrics['precision']:.4f}")
    logger.info(f"Recall:    {test_metrics['recall']:.4f}")
    logger.info(f"F1 Score:  {test_metrics['f1']:.4f}")
    logger.info("="*70)

    # Get predictions for confusion matrix
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            before_embeds, after_embeds, task_embeds = trainer.prepare_batch_embeddings(batch)
            labels = torch.tensor(batch["learning_occurred"], dtype=torch.float32).to(device).unsqueeze(1)

            outputs = model(before_embeds, after_embeds, task_embeds)
            preds = (outputs["learning_prob"] > 0.5).float()

            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Classification report
    logger.info("\nDetailed Classification Report:")
    logger.info("\n" + classification_report(
        all_labels, all_preds,
        target_names=['No Learning', 'Learning'],
        digits=4
    ))

    # Save confusion matrix
    plots_dir = Path("logs/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(all_labels, all_preds, plots_dir / "test_confusion_matrix.png")

    # Save results to file
    results_path = plots_dir / "test_results.txt"
    with open(results_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Test Episodes: {len(test_episodes)}\n\n")
        f.write(f"Loss:      {test_metrics['loss']:.4f}\n")
        f.write(f"Accuracy:  {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Precision: {test_metrics['precision']:.4f}\n")
        f.write(f"Recall:    {test_metrics['recall']:.4f}\n")
        f.write(f"F1 Score:  {test_metrics['f1']:.4f}\n\n")
        f.write("="*70 + "\n")
        f.write("\nClassification Report:\n\n")
        f.write(classification_report(
            all_labels, all_preds,
            target_names=['No Learning', 'Learning'],
            digits=4
        ))
        f.write("\n" + "="*70 + "\n")

    logger.info(f"\n✓ Results saved to: {results_path}")
    logger.info("\n" + "="*70)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate learning detector model")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/synthetic/test_episodes.jsonl",
        help="Path to test data"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pt",
        help="Checkpoint filename to evaluate"
    )

    args = parser.parse_args()
    evaluate_model(args)


if __name__ == "__main__":
    main()
