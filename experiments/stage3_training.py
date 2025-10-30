"""
Stage 3 Training: Stability Assessment

Trains the stability assessment model to predict pattern durability and generalization.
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
import numpy as np

from utils import load_config
from episode_generator import EpisodeGenerator, LearningEpisode
from stability_assessor import StabilityAssessor, StabilityScore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class StabilityDataset(Dataset):
    """Dataset for training stability assessment.

    Generates synthetic stability labels based on learning strength and episode characteristics.
    """

    def __init__(self, episodes: List[LearningEpisode], pattern_embedding_dim: int = 2048):
        # Filter only positive learning episodes
        self.episodes = [ep for ep in episodes if ep.learning_occurred]
        self.pattern_embedding_dim = pattern_embedding_dim
        logger.info(f"Filtered to {len(self.episodes)} positive learning episodes")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        episode = self.episodes[idx]

        # Generate synthetic pattern embedding (random for now)
        # In production, this would come from Stage 2
        pattern_embedding = np.random.randn(self.pattern_embedding_dim).astype(np.float32)

        # Compute synthetic stability score based on learning strength
        stability_score = episode.learning_strength

        # Add noise and complexity adjustments
        if episode.difficulty == "complex":
            stability_score *= 0.8  # Complex patterns less stable
        elif episode.difficulty == "simple":
            stability_score *= 1.1  # Simple patterns more stable

        stability_score = np.clip(stability_score, 0.0, 1.0)

        # Map to stability class
        if stability_score < 0.4:
            stability_class = StabilityScore.UNSTABLE.value
        elif stability_score < 0.6:
            stability_class = StabilityScore.FRAGILE.value
        elif stability_score < 0.8:
            stability_class = StabilityScore.STABLE.value
        else:
            stability_class = StabilityScore.ROBUST.value

        # Generalization estimate (similar to stability with variance)
        generalization = stability_score + np.random.normal(0, 0.1)
        generalization = np.clip(generalization, 0.0, 1.0)

        # Generate synthetic risk factors
        risk_factors = np.zeros(8, dtype=np.float32)
        if stability_score < 0.5:
            risk_factors[0] = 1.0  # Overfitting risk
        if episode.difficulty == "complex":
            risk_factors[1] = 1.0  # Brittle rule risk

        return {
            "pattern_embedding": pattern_embedding,
            "stability_score": stability_score,
            "stability_class": stability_class,
            "generalization": generalization,
            "risk_factors": risk_factors,
            "confidence": episode.learning_strength
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        "pattern_embeddings": torch.stack([torch.from_numpy(item["pattern_embedding"]) for item in batch]),
        "stability_scores": torch.tensor([item["stability_score"] for item in batch], dtype=torch.float32),
        "stability_classes": torch.tensor([item["stability_class"] for item in batch], dtype=torch.long),
        "generalizations": torch.tensor([item["generalization"] for item in batch], dtype=torch.float32),
        "risk_factors": torch.stack([torch.from_numpy(item["risk_factors"]) for item in batch]),
        "confidences": torch.tensor([item["confidence"] for item in batch], dtype=torch.float32)
    }


def compute_loss(
    model_outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    config: Dict,
    device: str
) -> Dict[str, float]:
    """Compute multi-task loss for stability assessment."""

    stage3_config = config.get("stage3", {})
    score_weight = stage3_config.get("score_weight", 1.0)
    class_weight = stage3_config.get("class_weight", 0.8)
    gen_weight = stage3_config.get("generalization_weight", 1.2)
    risk_weight = stage3_config.get("risk_weight", 0.5)

    # Stability score regression loss
    score_loss = F.mse_loss(
        model_outputs['stability_score'],
        targets['stability_scores'].unsqueeze(1)
    )

    # Stability classification loss
    class_loss = F.cross_entropy(
        model_outputs['stability_class'],
        targets['stability_classes']
    )

    # Generalization estimation loss
    gen_loss = F.mse_loss(
        model_outputs['generalization'],
        targets['generalizations'].unsqueeze(1)
    )

    # Risk factor detection loss (multi-label)
    risk_loss = F.binary_cross_entropy_with_logits(
        model_outputs['risk_factors'],
        targets['risk_factors']
    )

    # Combined loss
    total_loss = (
        score_weight * score_loss +
        class_weight * class_loss +
        gen_weight * gen_loss +
        risk_weight * risk_loss
    )

    return {
        'total': total_loss.item(),
        'score': score_loss.item(),
        'class': class_loss.item(),
        'gen': gen_loss.item(),
        'risk': risk_loss.item()
    }, total_loss


def train_epoch(
    model: StabilityAssessor,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: Dict,
    device: str,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_losses = {'total': 0.0, 'score': 0.0, 'class': 0.0, 'gen': 0.0, 'risk': 0.0}
    total_correct = 0
    total_samples = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in pbar:
        optimizer.zero_grad()

        # Move to device
        pattern_embeds = batch["pattern_embeddings"].to(device)
        targets = {
            'stability_scores': batch["stability_scores"].to(device),
            'stability_classes': batch["stability_classes"].to(device),
            'generalizations': batch["generalizations"].to(device),
            'risk_factors': batch["risk_factors"].to(device)
        }

        # Forward pass
        outputs = model(pattern_embeds)

        # Compute loss
        loss_dict, total_loss = compute_loss(outputs, targets, config, device)

        # Backward pass
        total_loss.backward()
        optimizer.step()

        # Accumulate metrics
        for key in total_losses:
            total_losses[key] += loss_dict[key]

        # Classification accuracy
        preds = outputs['stability_class'].argmax(dim=1)
        total_correct += (preds == targets['stability_classes']).sum().item()
        total_samples += len(targets['stability_classes'])

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'acc': f"{total_correct/total_samples:.4f}"
        })

    # Average losses
    for key in total_losses:
        total_losses[key] /= len(dataloader)

    total_losses['accuracy'] = total_correct / total_samples
    return total_losses


def evaluate(
    model: StabilityAssessor,
    dataloader: DataLoader,
    config: Dict,
    device: str
) -> Dict[str, float]:
    """Evaluate model."""
    model.eval()

    total_losses = {'total': 0.0, 'score': 0.0, 'class': 0.0, 'gen': 0.0, 'risk': 0.0}
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move to device
            pattern_embeds = batch["pattern_embeddings"].to(device)
            targets = {
                'stability_scores': batch["stability_scores"].to(device),
                'stability_classes': batch["stability_classes"].to(device),
                'generalizations': batch["generalizations"].to(device),
                'risk_factors': batch["risk_factors"].to(device)
            }

            # Forward pass
            outputs = model(pattern_embeds)

            # Compute loss
            loss_dict, _ = compute_loss(outputs, targets, config, device)

            # Accumulate metrics
            for key in total_losses:
                total_losses[key] += loss_dict[key]

            # Classification accuracy
            preds = outputs['stability_class'].argmax(dim=1)
            total_correct += (preds == targets['stability_classes']).sum().item()
            total_samples += len(targets['stability_classes'])

    # Average losses
    for key in total_losses:
        total_losses[key] /= len(dataloader)

    total_losses['accuracy'] = total_correct / total_samples
    return total_losses


def main():
    parser = argparse.ArgumentParser(description="Train Stage 3: Stability Assessment")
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
    logger.info("STAGE 3 TRAINING: STABILITY ASSESSMENT")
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
    pattern_embedding_dim = 2048
    train_dataset = StabilityDataset(train_episodes, pattern_embedding_dim)
    val_dataset = StabilityDataset(val_episodes, pattern_embedding_dim)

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

    # Initialize stability assessor
    logger.info("\n3. Initializing stability assessor...")
    stage3_config = config.get("stage3", {})
    model = StabilityAssessor(
        pattern_embedding_dim=pattern_embedding_dim,
        hidden_dim=stage3_config.get("hidden_dim", 512),
        num_layers=stage3_config.get("num_layers", 3),
        dropout=stage3_config.get("dropout", 0.1)
    ).to(args.device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   ✓ Model initialized ({total_params:,} parameters)")

    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Training loop
    logger.info("\n4. Starting training...")
    logger.info("=" * 80)

    best_val_loss = float('inf')
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 80)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, config, args.device, epoch
        )
        logger.info(f"Training:   Loss={train_metrics['total']:.4f}, Acc={train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = evaluate(model, val_loader, config, args.device)
        logger.info(f"Validation: Loss={val_metrics['total']:.4f}, Acc={val_metrics['accuracy']:.4f}")

        # Save best model
        if val_metrics['total'] < best_val_loss:
            best_val_loss = val_metrics['total']
            checkpoint_path = checkpoint_dir / "stage3_best_model.pt"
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
    final_checkpoint_path = checkpoint_dir / "stage3_final_model.pt"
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
