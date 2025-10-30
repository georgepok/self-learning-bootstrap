"""
Stage 4 Training: Consolidation Policy (GRPO)

Trains the consolidation policy using Group Relative Policy Optimization.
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
from typing import Dict, List, Tuple
import json
import numpy as np

from utils import load_config
from episode_generator import EpisodeGenerator, LearningEpisode
from consolidation_policy import ConsolidationPolicy, ConsolidationAction
from stability_assessor import StabilityScore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ConsolidationDataset(Dataset):
    """Dataset for training consolidation policy.

    Generates synthetic states combining pattern embeddings and stability features.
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

        # Generate synthetic pattern embedding
        pattern_embedding = np.random.randn(self.pattern_embedding_dim).astype(np.float32)

        # Generate synthetic stability features (512-dim)
        stability_features = np.random.randn(512).astype(np.float32)

        # Combine into state
        state = np.concatenate([pattern_embedding, stability_features])

        # Compute synthetic stability score
        stability_score = episode.learning_strength
        if episode.difficulty == "complex":
            stability_score *= 0.8
        elif episode.difficulty == "simple":
            stability_score *= 1.1
        stability_score = np.clip(stability_score, 0.0, 1.0)

        # Determine optimal action based on stability
        if stability_score >= 0.8 and episode.learning_strength >= 0.8:
            optimal_action = ConsolidationAction.CONSOLIDATE_IMMEDIATE.value
        elif stability_score < 0.4:
            optimal_action = ConsolidationAction.DISCARD.value
        elif stability_score < 0.6:
            optimal_action = ConsolidationAction.TEST_MORE.value
        elif stability_score < 0.7:
            optimal_action = ConsolidationAction.GENERATE_VALIDATION.value
        else:
            optimal_action = ConsolidationAction.MARK_EPHEMERAL.value

        # Compute reward (simulated downstream performance)
        reward = stability_score * episode.learning_strength

        return {
            "state": state,
            "optimal_action": optimal_action,
            "reward": reward,
            "stability_score": stability_score,
            "learning_strength": episode.learning_strength
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        "states": torch.stack([torch.from_numpy(item["state"]) for item in batch]),
        "optimal_actions": torch.tensor([item["optimal_action"] for item in batch], dtype=torch.long),
        "rewards": torch.tensor([item["reward"] for item in batch], dtype=torch.float32),
        "stability_scores": torch.tensor([item["stability_score"] for item in batch], dtype=torch.float32),
        "learning_strengths": torch.tensor([item["learning_strength"] for item in batch], dtype=torch.float32)
    }


def compute_grpo_loss(
    policy_logits: torch.Tensor,
    old_policy_logits: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    group_size: int,
    kl_penalty: float,
    device: str
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute GRPO loss with group relative advantages."""

    batch_size = policy_logits.size(0)

    # Compute group advantages
    num_groups = batch_size // group_size
    advantages = []

    for i in range(num_groups):
        start_idx = i * group_size
        end_idx = start_idx + group_size
        group_rewards = rewards[start_idx:end_idx]
        group_values = values[start_idx:end_idx]

        # Group baseline
        group_baseline = group_rewards.mean()

        # Relative advantages
        group_advantages = group_rewards - group_baseline
        advantages.append(group_advantages)

    # Handle remaining samples
    if batch_size % group_size != 0:
        remaining_rewards = rewards[num_groups * group_size:]
        remaining_values = values[num_groups * group_size:]
        remaining_baseline = remaining_rewards.mean()
        remaining_advantages = remaining_rewards - remaining_baseline
        advantages.append(remaining_advantages)

    advantages = torch.cat(advantages)

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Policy gradients
    log_probs = F.log_softmax(policy_logits, dim=-1)
    action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    policy_loss = -(action_log_probs * advantages).mean()

    # Value loss
    value_targets = rewards
    value_loss = F.mse_loss(values.squeeze(), value_targets)

    # KL divergence penalty
    old_probs = F.softmax(old_policy_logits, dim=-1)
    new_probs = F.softmax(policy_logits, dim=-1)
    kl_div = (old_probs * (old_probs / (new_probs + 1e-8)).log()).sum(dim=-1).mean()

    # Total loss
    total_loss = policy_loss + 0.5 * value_loss + kl_penalty * kl_div

    loss_dict = {
        'total': total_loss.item(),
        'policy': policy_loss.item(),
        'value': value_loss.item(),
        'kl': kl_div.item()
    }

    return total_loss, loss_dict


def train_epoch(
    model: ConsolidationPolicy,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: Dict,
    device: str,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch using GRPO."""
    model.train()

    stage4_config = config.get("stage4", {})
    group_size = stage4_config.get("group_size", 4)
    kl_penalty = stage4_config.get("kl_penalty", 0.01)

    total_losses = {'total': 0.0, 'policy': 0.0, 'value': 0.0, 'kl': 0.0}
    total_correct = 0
    total_samples = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in pbar:
        # Skip if batch too small for grouping
        if batch["states"].size(0) < group_size:
            continue

        optimizer.zero_grad()

        # Move to device
        states = batch["states"].to(device)
        actions = batch["optimal_actions"].to(device)
        rewards = batch["rewards"].to(device)

        # Get old policy (before update)
        with torch.no_grad():
            old_outputs = model(states)
            old_policy_logits = old_outputs['action_logits']

        # Forward pass (new policy)
        outputs = model(states)
        policy_logits = outputs['action_logits']
        values = outputs['value']

        # Compute GRPO loss
        loss, loss_dict = compute_grpo_loss(
            policy_logits,
            old_policy_logits,
            actions,
            rewards,
            values,
            group_size,
            kl_penalty,
            device
        )

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Accumulate metrics
        for key in total_losses:
            total_losses[key] += loss_dict[key]

        # Action accuracy
        preds = policy_logits.argmax(dim=1)
        total_correct += (preds == actions).sum().item()
        total_samples += len(actions)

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
    model: ConsolidationPolicy,
    dataloader: DataLoader,
    config: Dict,
    device: str
) -> Dict[str, float]:
    """Evaluate model."""
    model.eval()

    total_correct = 0
    total_samples = 0
    total_value_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move to device
            states = batch["states"].to(device)
            actions = batch["optimal_actions"].to(device)
            rewards = batch["rewards"].to(device)

            # Forward pass
            outputs = model(states)
            policy_logits = outputs['action_logits']
            values = outputs['value']

            # Action accuracy
            preds = policy_logits.argmax(dim=1)
            total_correct += (preds == actions).sum().item()
            total_samples += len(actions)

            # Value prediction error
            value_loss = F.mse_loss(values.squeeze(), rewards)
            total_value_loss += value_loss.item()

    return {
        'accuracy': total_correct / total_samples,
        'value_loss': total_value_loss / len(dataloader)
    }


def main():
    parser = argparse.ArgumentParser(description="Train Stage 4: Consolidation Policy (GRPO)")
    parser.add_argument("--config", default="config/config.yaml", help="Config file")
    parser.add_argument("--train-data", required=True, help="Training data path")
    parser.add_argument("--val-data", required=True, help="Validation data path")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (should be multiple of group_size)")
    parser.add_argument("--lr", type=float, default=0.00003, help="Learning rate")
    parser.add_argument("--device", default="mps", help="Device (cpu/cuda/mps)")
    parser.add_argument("--checkpoint-dir", default="models", help="Checkpoint directory")

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("STAGE 4 TRAINING: CONSOLIDATION POLICY (GRPO)")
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
    state_dim = pattern_embedding_dim + 512

    train_dataset = ConsolidationDataset(train_episodes, pattern_embedding_dim)
    val_dataset = ConsolidationDataset(val_episodes, pattern_embedding_dim)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True  # Ensure batch size is consistent for grouping
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # Initialize consolidation policy
    logger.info("\n3. Initializing consolidation policy...")
    stage4_config = config.get("stage4", {})
    model = ConsolidationPolicy(
        state_dim=state_dim,
        hidden_dim=stage4_config.get("hidden_dim", 512),
        num_actions=5  # 5 consolidation actions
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

    best_val_acc = 0.0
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
        logger.info(f"Validation: Acc={val_metrics['accuracy']:.4f}, ValueLoss={val_metrics['value_loss']:.4f}")

        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            checkpoint_path = checkpoint_dir / "stage4_best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
                'config': config
            }, checkpoint_path)
            logger.info(f"   ✓ New best model saved (val_acc: {best_val_acc:.4f})")

    # Final checkpoint
    final_checkpoint_path = checkpoint_dir / "stage4_final_model.pt"
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, final_checkpoint_path)

    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Best validation accuracy: {best_val_acc:.4f}")
    logger.info(f"Checkpoint saved to: {checkpoint_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
