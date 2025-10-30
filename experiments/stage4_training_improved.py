"""
Stage 4 Training: Consolidation Policy (GRPO) - IMPROVED VERSION

Uses real embeddings from trained Stage 2 & 3 models instead of random noise.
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
from stability_assessor import StabilityScore, StabilityAssessor
from pattern_extractor import PatternExtractor
from local_model_client import LocalModelClient

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_stage2_model(checkpoint_path: str, config: Dict, device: str, embedding_dim: int):
    """Load trained Stage 2 model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Initialize model with same architecture as training
    stage2_config = config.get("stage2", {})
    model = PatternExtractor(
        embedding_dim=embedding_dim,
        hidden_dim=stage2_config.get("hidden_dim", 512),
        num_heads=stage2_config.get("num_heads", 8),
        num_layers=stage2_config.get("num_layers", 3),
        dropout=stage2_config.get("dropout", 0.1)
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    logger.info(f"Loaded Stage 2 model from {checkpoint_path}")
    return model


def load_stage3_model(checkpoint_path: str, config: Dict, device: str):
    """Load trained Stage 3 model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Initialize model with same architecture as training
    # Stage 3 was trained with pattern_embedding_dim=2048
    stage3_config = config.get("stage3", {})
    model = StabilityAssessor(
        pattern_embedding_dim=2048,
        hidden_dim=stage3_config.get("hidden_dim", 512),
        num_layers=stage3_config.get("num_layers", 3),
        dropout=stage3_config.get("dropout", 0.1)
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    logger.info(f"Loaded Stage 3 model from {checkpoint_path}")
    return model


class ConsolidationDatasetWithRealEmbeddings(Dataset):
    """Dataset for training consolidation policy with real embeddings."""

    def __init__(
        self,
        episodes: List[LearningEpisode],
        stage2_model: PatternExtractor,
        stage3_model: StabilityAssessor,
        lm_client: LocalModelClient,
        device: str = "mps",
        cache_embeddings: bool = True
    ):
        # Filter only positive learning episodes
        self.episodes = [ep for ep in episodes if ep.learning_occurred]
        self.stage2_model = stage2_model
        self.stage3_model = stage3_model
        self.lm_client = lm_client
        self.device = device

        logger.info(f"Filtered to {len(self.episodes)} positive learning episodes")

        # Pre-compute embeddings to speed up training
        self.embedding_cache = {}
        if cache_embeddings:
            logger.info("Pre-computing embeddings...")
            for idx in tqdm(range(len(self.episodes)), desc="Caching embeddings"):
                self.embedding_cache[idx] = self._compute_embeddings(idx)
            logger.info(f"Cached {len(self.embedding_cache)} episode embeddings")

    def _compute_embeddings(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Extract real embeddings using trained models."""
        episode = self.episodes[idx]

        with torch.no_grad():
            # Get LM embeddings
            before_embed = self.lm_client.get_embedding(
                episode.context_before,
                pooling="mean"
            )
            after_embed = self.lm_client.get_embedding(
                episode.context_after,
                pooling="mean"
            )
            task_embed = self.lm_client.get_embedding(
                episode.task,
                pooling="mean"
            )

            # Convert to tensors
            before_tensor = torch.from_numpy(before_embed).unsqueeze(0).to(self.device)
            after_tensor = torch.from_numpy(after_embed).unsqueeze(0).to(self.device)
            task_tensor = torch.from_numpy(task_embed).unsqueeze(0).to(self.device)

            # Extract pattern using Stage 2
            pattern_output = self.stage2_model(before_tensor, after_tensor, task_tensor)
            pattern_embedding = pattern_output['pattern_embedding'].cpu().numpy().squeeze()

            # Assess stability using Stage 3
            pattern_tensor = torch.from_numpy(pattern_embedding).unsqueeze(0).to(self.device)
            stability_output = self.stage3_model(pattern_tensor)

            # Concatenate stability features (all outputs from Stage 3)
            stability_features = torch.cat([
                stability_output['stability_score'],
                stability_output['generalization'],
                stability_output['confidence'],
                stability_output['risk_factors']
            ], dim=1).cpu().numpy().squeeze()

        return pattern_embedding.astype(np.float32), stability_features.astype(np.float32)

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        episode = self.episodes[idx]

        # Get embeddings (from cache or compute)
        if idx in self.embedding_cache:
            pattern_embedding, stability_features = self.embedding_cache[idx]
        else:
            pattern_embedding, stability_features = self._compute_embeddings(idx)

        # Pad stability features to 512 dims if needed
        if len(stability_features) < 512:
            stability_features = np.pad(
                stability_features,
                (0, 512 - len(stability_features)),
                mode='constant'
            )
        elif len(stability_features) > 512:
            stability_features = stability_features[:512]

        # Combine into state
        state = np.concatenate([pattern_embedding, stability_features])

        # Compute stability score for labeling
        stability_score = episode.learning_strength
        if episode.difficulty == "complex":
            stability_score *= 0.8
        elif episode.difficulty == "simple":
            stability_score *= 1.1
        stability_score = np.clip(stability_score, 0.0, 1.0)

        # Improved labeling logic with better class balance
        if stability_score >= 0.75 and episode.learning_strength >= 0.75:
            optimal_action = ConsolidationAction.CONSOLIDATE_IMMEDIATE.value
        elif stability_score < 0.3:  # Lower threshold for DISCARD
            optimal_action = ConsolidationAction.DISCARD.value
        elif stability_score < 0.5:
            optimal_action = ConsolidationAction.TEST_MORE.value
        elif stability_score < 0.65:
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
    class_weights: torch.Tensor,
    device: str
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute GRPO loss with group relative advantages and class weights."""

    batch_size = policy_logits.size(0)

    # Compute group advantages
    num_groups = batch_size // group_size
    advantages = []

    for i in range(num_groups):
        start_idx = i * group_size
        end_idx = start_idx + group_size
        group_rewards = rewards[start_idx:end_idx]

        # Group baseline
        group_baseline = group_rewards.mean()

        # Relative advantages
        group_advantages = group_rewards - group_baseline
        advantages.append(group_advantages)

    # Handle remaining samples
    if batch_size % group_size != 0:
        remaining_rewards = rewards[num_groups * group_size:]
        remaining_baseline = remaining_rewards.mean()
        remaining_advantages = remaining_rewards - remaining_baseline
        advantages.append(remaining_advantages)

    advantages = torch.cat(advantages)

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Policy gradients with class weights
    log_probs = F.log_softmax(policy_logits, dim=-1)
    action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    # Apply class weights
    action_weights = class_weights[actions]
    weighted_policy_loss = -(action_log_probs * advantages * action_weights).mean()

    # Value loss
    value_targets = rewards
    value_loss = F.mse_loss(values.squeeze(), value_targets)

    # KL divergence penalty
    old_probs = F.softmax(old_policy_logits, dim=-1)
    new_probs = F.softmax(policy_logits, dim=-1)
    kl_div = (old_probs * (old_probs / (new_probs + 1e-8)).log()).sum(dim=-1).mean()

    # Total loss
    total_loss = weighted_policy_loss + 0.5 * value_loss + kl_penalty * kl_div

    loss_dict = {
        'total': total_loss.item(),
        'policy': weighted_policy_loss.item(),
        'value': value_loss.item(),
        'kl': kl_div.item()
    }

    return total_loss, loss_dict


def train_epoch(
    model: ConsolidationPolicy,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: Dict,
    class_weights: torch.Tensor,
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
            class_weights,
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

    # Track per-class accuracy
    class_correct = [0] * 5
    class_total = [0] * 5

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

            # Per-class accuracy
            for i in range(len(actions)):
                label = actions[i].item()
                class_total[label] += 1
                if preds[i] == actions[i]:
                    class_correct[label] += 1

            # Value prediction error
            value_loss = F.mse_loss(values.squeeze(), rewards)
            total_value_loss += value_loss.item()

    # Compute per-class accuracy
    class_accuracies = {}
    for i in range(5):
        if class_total[i] > 0:
            class_accuracies[f'class_{i}'] = class_correct[i] / class_total[i]
        else:
            class_accuracies[f'class_{i}'] = 0.0

    return {
        'accuracy': total_correct / total_samples,
        'value_loss': total_value_loss / len(dataloader),
        **class_accuracies
    }


def main():
    parser = argparse.ArgumentParser(description="Train Stage 4: Consolidation Policy (IMPROVED)")
    parser.add_argument("--config", default="config/config.yaml", help="Config file")
    parser.add_argument("--train-data", required=True, help="Training data path")
    parser.add_argument("--val-data", required=True, help="Validation data path")
    parser.add_argument("--stage2-checkpoint", default="models/stage2_best_model.pt", help="Stage 2 checkpoint")
    parser.add_argument("--stage3-checkpoint", default="models/stage3_best_model.pt", help="Stage 3 checkpoint")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--device", default="mps", help="Device (cpu/cuda/mps)")
    parser.add_argument("--checkpoint-dir", default="models", help="Checkpoint directory")

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("STAGE 4 TRAINING (IMPROVED): CONSOLIDATION POLICY (GRPO)")
    logger.info("=" * 80)

    # Load configuration
    logger.info("\n1. Loading configuration...")
    config = load_config(args.config)
    logger.info("   ✓ Configuration loaded")

    # Initialize language model client
    logger.info("\n2. Initializing language model client...")
    lm_client = LocalModelClient(
        model_name=config.get("model_name", "Qwen/Qwen2.5-3B-Instruct"),
        device=args.device
    )
    embedding_dim = lm_client.get_hidden_size()
    logger.info(f"   ✓ Language model loaded (embedding dim: {embedding_dim})")

    # Load trained models
    logger.info("\n3. Loading trained Stage 2 & 3 models...")
    stage2_model = load_stage2_model(args.stage2_checkpoint, config, args.device, embedding_dim)
    stage3_model = load_stage3_model(args.stage3_checkpoint, config, args.device)

    # Load data
    logger.info("\n4. Loading training data...")
    train_episodes = EpisodeGenerator.load_episodes(Path(args.train_data))
    val_episodes = EpisodeGenerator.load_episodes(Path(args.val_data))
    logger.info(f"   ✓ Loaded {len(train_episodes)} training episodes")
    logger.info(f"   ✓ Loaded {len(val_episodes)} validation episodes")

    # Create datasets with real embeddings
    logger.info("\n5. Creating datasets with real embeddings...")
    train_dataset = ConsolidationDatasetWithRealEmbeddings(
        train_episodes, stage2_model, stage3_model, lm_client, args.device
    )
    val_dataset = ConsolidationDatasetWithRealEmbeddings(
        val_episodes, stage2_model, stage3_model, lm_client, args.device
    )

    # Compute class weights for imbalanced data
    logger.info("\n6. Computing class weights...")
    actions = [train_dataset[i]['optimal_action'] for i in range(len(train_dataset))]
    from collections import Counter
    action_counts = Counter(actions)
    total_samples = len(actions)
    class_weights = torch.zeros(5)
    for i in range(5):
        count = action_counts.get(i, 1)  # Avoid division by zero
        class_weights[i] = total_samples / (5 * count)
    class_weights = class_weights.to(args.device)
    logger.info(f"   ✓ Class weights: {class_weights.cpu().numpy()}")
    logger.info(f"   ✓ Action distribution: {dict(action_counts)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # Initialize consolidation policy
    logger.info("\n7. Initializing consolidation policy...")
    state_dim = 2048 + 512
    stage4_config = config.get("stage4", {})
    model = ConsolidationPolicy(
        state_dim=state_dim,
        hidden_dim=stage4_config.get("hidden_dim", 512),
        num_actions=5
    ).to(args.device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   ✓ Model initialized ({total_params:,} parameters)")

    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Training loop
    logger.info("\n8. Starting training...")
    logger.info("=" * 80)

    best_val_acc = 0.0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 80)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, config, class_weights, args.device, epoch
        )
        logger.info(f"Training:   Loss={train_metrics['total']:.4f}, Acc={train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = evaluate(model, val_loader, config, args.device)
        logger.info(f"Validation: Acc={val_metrics['accuracy']:.4f}, ValueLoss={val_metrics['value_loss']:.4f}")
        logger.info(f"Per-class: {', '.join([f'{k}={v:.3f}' for k, v in val_metrics.items() if k.startswith('class')])}")

        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            checkpoint_path = checkpoint_dir / "stage4_improved_best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
                'config': config
            }, checkpoint_path)
            logger.info(f"   ✓ New best model saved (val_acc: {best_val_acc:.4f})")

    # Final checkpoint
    final_checkpoint_path = checkpoint_dir / "stage4_improved_final_model.pt"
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
