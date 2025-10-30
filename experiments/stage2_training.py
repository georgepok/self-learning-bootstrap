"""
Stage 2 Training: Pattern Extraction

Trains the pattern extraction model to identify what was learned from episodes.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import logging
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import Dict, List
import json

from utils import load_config
from episode_generator import EpisodeGenerator, LearningEpisode
from local_model_client import create_local_client_from_config
from pattern_extractor import PatternExtractor, PatternExtractorTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PatternExtractionDataset(Dataset):
    """Dataset for training pattern extraction."""

    def __init__(self, episodes: List[LearningEpisode]):
        # Filter only positive learning episodes
        self.episodes = [ep for ep in episodes if ep.learning_occurred]
        logger.info(f"Filtered to {len(self.episodes)} positive learning episodes")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        episode = self.episodes[idx]

        # Map episode type to pattern type index
        pattern_type_map = {
            "rule_injection": 0,
            "pattern_learning": 1,
            "capability_gain": 2,
            "correction": 3
        }

        pattern_type = pattern_type_map.get(episode.episode_type, 0)

        return {
            "episode": episode,
            "pattern_type": pattern_type,
            "confidence": episode.learning_strength,
            "context_before": episode.context_before,
            "context_after": episode.context_after,
            "task": episode.task
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        "episodes": [item["episode"] for item in batch],
        "pattern_types": torch.tensor([item["pattern_type"] for item in batch]),
        "confidences": torch.tensor([item["confidence"] for item in batch], dtype=torch.float32),
        "context_before": [item["context_before"] for item in batch],
        "context_after": [item["context_after"] for item in batch],
        "task": [item["task"] for item in batch]
    }


def train_epoch(
    model: PatternExtractor,
    trainer: PatternExtractorTrainer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    total_type_loss = 0.0
    total_confidence_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in pbar:
        optimizer.zero_grad()

        # Get embeddings
        before_embeds, after_embeds, task_embeds = trainer.prepare_batch_embeddings(batch)

        # Forward pass
        outputs = model(before_embeds, after_embeds, task_embeds)

        # Compute loss
        pattern_types = batch["pattern_types"].to(device)
        confidences = batch["confidences"].unsqueeze(1).to(device)

        loss, loss_dict = trainer.compute_loss(
            outputs,
            pattern_types,
            confidences,
            target_embeddings=None  # No ground truth embeddings
        )

        # Backward pass
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss_dict['total']
        total_type_loss += loss_dict['type']
        total_confidence_loss += loss_dict['confidence']

        # Accuracy
        preds = outputs['pattern_type'].argmax(dim=1)
        total_correct += (preds == pattern_types).sum().item()
        total_samples += len(pattern_types)

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'acc': f"{total_correct/total_samples:.4f}"
        })

    return {
        'loss': total_loss / len(dataloader),
        'type_loss': total_type_loss / len(dataloader),
        'confidence_loss': total_confidence_loss / len(dataloader),
        'accuracy': total_correct / total_samples
    }


def evaluate(
    model: PatternExtractor,
    trainer: PatternExtractorTrainer,
    dataloader: DataLoader,
    device: str
) -> Dict[str, float]:
    """Evaluate model."""
    model.eval()

    total_loss = 0.0
    total_type_loss = 0.0
    total_confidence_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Get embeddings
            before_embeds, after_embeds, task_embeds = trainer.prepare_batch_embeddings(batch)

            # Forward pass
            outputs = model(before_embeds, after_embeds, task_embeds)

            # Compute loss
            pattern_types = batch["pattern_types"].to(device)
            confidences = batch["confidences"].unsqueeze(1).to(device)

            loss, loss_dict = trainer.compute_loss(
                outputs,
                pattern_types,
                confidences,
                target_embeddings=None
            )

            # Metrics
            total_loss += loss_dict['total']
            total_type_loss += loss_dict['type']
            total_confidence_loss += loss_dict['confidence']

            # Accuracy
            preds = outputs['pattern_type'].argmax(dim=1)
            total_correct += (preds == pattern_types).sum().item()
            total_samples += len(pattern_types)

    return {
        'loss': total_loss / len(dataloader),
        'type_loss': total_type_loss / len(dataloader),
        'confidence_loss': total_confidence_loss / len(dataloader),
        'accuracy': total_correct / total_samples
    }


def main():
    parser = argparse.ArgumentParser(description="Train Stage 2: Pattern Extraction")
    parser.add_argument("--config", default="config/config.yaml", help="Config file")
    parser.add_argument("--train-data", required=True, help="Training data path")
    parser.add_argument("--val-data", required=True, help="Validation data path")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--device", default="mps", help="Device (cpu/cuda/mps)")
    parser.add_argument("--checkpoint-dir", default="models", help="Checkpoint directory")

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("STAGE 2 TRAINING: PATTERN EXTRACTION")
    logger.info("=" * 80)

    # Load configuration
    logger.info("\n1. Loading configuration...")
    config = load_config(args.config)
    logger.info("   ✓ Configuration loaded")

    # Load data
    logger.info("\n2. Loading training data...")
    train_episodes = EpisodeGenerator.load_episodes(Path(args.train_data))
    val_episodes = EpisodeGenerator.load_episodes(Path(args.val_data))
    logger.info(f"   ✓ Loaded {len(train_episodes)} training episodes")
    logger.info(f"   ✓ Loaded {len(val_episodes)} validation episodes")

    # Create datasets
    train_dataset = PatternExtractionDataset(train_episodes)
    val_dataset = PatternExtractionDataset(val_episodes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # Initialize model client
    logger.info("\n3. Initializing model client...")
    lm_client = create_local_client_from_config(config)
    embedding_dim = lm_client.get_hidden_size()
    logger.info(f"   ✓ Model client loaded (embedding dim: {embedding_dim})")

    # Initialize pattern extractor
    logger.info("\n4. Initializing pattern extractor...")
    stage2_config = config.get("stage2", {})
    model = PatternExtractor(
        embedding_dim=embedding_dim,
        hidden_dim=stage2_config.get("hidden_dim", 512),
        num_heads=stage2_config.get("num_heads", 8),
        num_layers=stage2_config.get("num_layers", 3),
        dropout=stage2_config.get("dropout", 0.1)
    ).to(args.device)

    trainer = PatternExtractorTrainer(
        model,
        lm_client,
        config,
        args.device
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   ✓ Model initialized ({total_params:,} parameters)")

    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Training loop
    logger.info("\n5. Starting training...")
    logger.info("=" * 80)

    best_val_loss = float('inf')
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 80)

        # Train
        train_metrics = train_epoch(
            model, trainer, train_loader, optimizer, args.device, epoch
        )
        logger.info(f"Training:   Loss={train_metrics['loss']:.4f}, Acc={train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = evaluate(model, trainer, val_loader, args.device)
        logger.info(f"Validation: Loss={val_metrics['loss']:.4f}, Acc={val_metrics['accuracy']:.4f}")

        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            checkpoint_path = checkpoint_dir / "stage2_best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_accuracy': val_metrics['accuracy'],
                'config': config
            }, checkpoint_path)
            logger.info(f"   ✓ New best model saved (val_loss: {best_val_loss:.4f})")

    # Final checkpoint
    final_checkpoint_path = checkpoint_dir / "stage2_final_model.pt"
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, final_checkpoint_path)

    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Checkpoint saved to: {checkpoint_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
