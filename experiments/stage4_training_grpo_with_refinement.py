"""
Stage 4 Training: Consolidation Policy with LLM-scored GRPO and Hybrid Scorer Refinement

This integrates:
1. True GRPO training with LLM scoring
2. Outcome tracking for each decision
3. Periodic scorer refinement based on empirical outcomes
4. Independence validation to prevent reward hacking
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
from pattern_extractor import PatternExtractor
from stability_assessor import StabilityAssessor
from local_model_client import LocalModelClient
from models.hybrid_scorer_refinement import (
    OutcomeTracker,
    HybridScorerRefinement,
    ConsolidationOutcome,
    create_simulated_outcome,
    OutcomeQuality
)
from models.pytorch_scorer import PyTorchConsolidationScorer, initialize_scorer_with_heuristics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_stage2_model(checkpoint_path: str, config: Dict, device: str, embedding_dim: int):
    """Load trained Stage 2 model."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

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


# LLMConsolidationScorer class has been replaced with PyTorchConsolidationScorer
# See src/models/pytorch_scorer.py for the new implementation


class GRPODataset(Dataset):
    """Dataset for GRPO training with LLM scoring."""

    def __init__(
        self,
        episodes: List[LearningEpisode],
        stage2_model: PatternExtractor,
        stage3_model: StabilityAssessor,
        lm_client: LocalModelClient,
        device: str,
        samples_per_episode: int = 4
    ):
        self.episodes = [ep for ep in episodes if ep.learning_occurred]
        self.stage2_model = stage2_model
        self.stage3_model = stage3_model
        self.lm_client = lm_client
        self.device = device
        self.samples_per_episode = samples_per_episode

        logger.info(f"Filtered to {len(self.episodes)} positive learning episodes")
        logger.info(f"Will generate {samples_per_episode} samples per episode")

        # Pre-compute embeddings
        logger.info("Pre-computing embeddings...")
        self.cached_data = []
        for episode in tqdm(self.episodes, desc="Caching embeddings"):
            state = self._compute_state(episode)
            self.cached_data.append({
                'episode': episode,
                'state': state
            })

    def _compute_state(self, episode: LearningEpisode) -> np.ndarray:
        """Compute state representation for an episode."""
        with torch.no_grad():
            # Get LM embeddings
            before_embed = self.lm_client.get_embedding(episode.context_before, pooling="mean")
            after_embed = self.lm_client.get_embedding(episode.context_after, pooling="mean")
            task_embed = self.lm_client.get_embedding(episode.task, pooling="mean")

            before_tensor = torch.FloatTensor(before_embed).unsqueeze(0).to(self.device)
            after_tensor = torch.FloatTensor(after_embed).unsqueeze(0).to(self.device)
            task_tensor = torch.FloatTensor(task_embed).unsqueeze(0).to(self.device)

            # Extract pattern using Stage 2
            pattern_output = self.stage2_model(before_tensor, after_tensor, task_tensor)
            pattern_embedding = pattern_output['pattern_embedding'].cpu().numpy().squeeze()

            # Assess stability using Stage 3
            pattern_tensor = torch.FloatTensor(pattern_embedding).unsqueeze(0).to(self.device)
            stability_output = self.stage3_model(pattern_tensor)

            # Concatenate stability features (11 dims total)
            stability_features = torch.cat([
                stability_output['stability_score'],     # 1 dim
                stability_output['generalization'],      # 1 dim
                stability_output['confidence'],          # 1 dim
                stability_output['risk_factors']         # 8 dims
            ], dim=1).cpu().numpy().squeeze()

        # Combine into state (2048 + 11 = 2059 dims)
        state = np.concatenate([pattern_embedding, stability_features])
        return state.astype(np.float32)

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, idx):
        data = self.cached_data[idx]
        return {
            'state': data['state'],
            'episode': data['episode'],
            'episode_idx': idx
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        'states': torch.stack([torch.from_numpy(item['state']) for item in batch]),
        'episodes': [item['episode'] for item in batch],
        'episode_indices': [item['episode_idx'] for item in batch]
    }


def sample_and_score_actions(
    policy: ConsolidationPolicy,
    states: torch.Tensor,
    episodes: List[LearningEpisode],
    scorer: PyTorchConsolidationScorer,
    stage3_model: StabilityAssessor,
    outcome_tracker: OutcomeTracker,
    samples_per_state: int,
    device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample actions from policy and get PyTorch scorer scores.

    Also tracks outcomes for scorer refinement.

    Returns:
        sampled_actions: (batch_size * samples_per_state,) - sampled actions
        action_log_probs: (batch_size * samples_per_state,) - log probs of sampled actions
        scorer_scores: (batch_size * samples_per_state,) - PyTorch scorer scores for each action
    """

    batch_size = states.size(0)

    # Get policy outputs
    with torch.no_grad():
        outputs = policy(states)
        action_logits = outputs['action_logits']
        action_probs = F.softmax(action_logits, dim=-1)

    # Sample multiple actions per state
    all_actions = []
    all_log_probs = []
    all_scores = []

    for i in range(batch_size):
        episode = episodes[i]
        state = states[i]

        # Extract stability info from state
        stability_score = state[-11].item()  # Last 11 are stability features
        generalization_score = state[-10].item()

        # Sample K actions
        probs = action_probs[i]
        sampled_actions = torch.multinomial(probs, samples_per_state, replacement=True)
        sampled_log_probs = torch.log(probs[sampled_actions] + 1e-10)

        # Score each action with PyTorch scorer
        for action_idx, log_prob in zip(sampled_actions, sampled_log_probs):
            action = ConsolidationAction(action_idx.item())

            # Get PyTorch scorer score (pass state for efficient scoring)
            score = scorer.score_decision(
                episode,
                action,
                stability_score,
                generalization_score,
                state=state  # Pass pre-computed state
            )

            # Create simulated outcome for refinement tracking
            # In practice, this would be measured empirically
            outcome = create_simulated_outcome(
                episode,
                action,
                score  # decision_score parameter
            )
            outcome_tracker.add_outcome(outcome)

            all_actions.append(action_idx)
            all_log_probs.append(log_prob)
            all_scores.append(score)

    # Convert to tensors
    sampled_actions = torch.stack(all_actions).to(device)
    action_log_probs = torch.stack(all_log_probs).to(device)
    scorer_scores = torch.tensor(all_scores, dtype=torch.float32, device=device)

    return sampled_actions, action_log_probs, scorer_scores


def compute_grpo_loss(
    policy_logits: torch.Tensor,
    old_policy_logits: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    group_size: int,
    kl_penalty: float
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
        'kl': kl_div.item(),
        'mean_reward': rewards.mean().item(),
        'mean_advantage': advantages.mean().item()
    }

    return total_loss, loss_dict


def train_epoch(
    model: ConsolidationPolicy,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scorer: PyTorchConsolidationScorer,
    stage3_model: StabilityAssessor,
    outcome_tracker: OutcomeTracker,
    config: Dict,
    device: str,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch using GRPO with PyTorch scorer and outcome tracking."""
    model.train()

    stage4_config = config.get("stage4", {})
    group_size = stage4_config.get("group_size", 4)
    kl_penalty = stage4_config.get("kl_penalty", 0.01)
    samples_per_state = stage4_config.get("samples_per_state", 4)

    total_losses = {'total': 0.0, 'policy': 0.0, 'value': 0.0, 'kl': 0.0, 'mean_reward': 0.0}
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in pbar:
        optimizer.zero_grad()

        # Move to device
        states = batch['states'].to(device)
        episodes = batch['episodes']

        # Sample actions and get PyTorch scorer scores (also tracks outcomes)
        logger.info(f"Sampling {samples_per_state} actions per state and getting scorer scores...")
        sampled_actions, old_action_log_probs, scorer_scores = sample_and_score_actions(
            model, states, episodes, scorer, stage3_model, outcome_tracker, samples_per_state, device
        )

        # Expand states to match sampled actions
        expanded_states = states.repeat_interleave(samples_per_state, dim=0)

        # Forward pass with expanded states
        outputs = model(expanded_states)
        policy_logits = outputs['action_logits']
        values = outputs['value']

        # Get old policy logits (for KL penalty)
        with torch.no_grad():
            old_outputs = model(expanded_states)
            old_policy_logits = old_outputs['action_logits'].detach()

        # Compute GRPO loss
        loss, loss_dict = compute_grpo_loss(
            policy_logits,
            old_policy_logits,
            sampled_actions,
            scorer_scores,  # Use PyTorch scorer scores as rewards
            values,
            group_size,
            kl_penalty
        )

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Accumulate metrics
        for key in total_losses:
            total_losses[key] += loss_dict.get(key, 0.0)
        num_batches += 1

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'reward': f"{loss_dict.get('mean_reward', 0.0):.3f}"
        })

    # Average losses
    for key in total_losses:
        total_losses[key] /= max(num_batches, 1)

    return total_losses


def evaluate(
    model: ConsolidationPolicy,
    dataloader: DataLoader,
    scorer: PyTorchConsolidationScorer,
    stage3_model: StabilityAssessor,
    device: str
) -> Dict[str, float]:
    """Evaluate model by sampling greedy actions and getting PyTorch scorer scores."""
    model.eval()

    total_score = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            states = batch['states'].to(device)
            episodes = batch['episodes']

            # Get greedy actions
            outputs = model(states)
            action_logits = outputs['action_logits']
            greedy_actions = action_logits.argmax(dim=-1)

            # Score each greedy action
            for i, (action_idx, episode) in enumerate(zip(greedy_actions, episodes)):
                action = ConsolidationAction(action_idx.item())

                # Extract stability info
                stability_score = states[i, -11].item()
                generalization_score = states[i, -10].item()

                # Get PyTorch scorer score (pass state for efficient scoring)
                score = scorer.score_decision(
                    episode,
                    action,
                    stability_score,
                    generalization_score,
                    state=states[i]  # Pass pre-computed state
                )

                total_score += score
                num_samples += 1

    return {
        'mean_scorer_score': total_score / max(num_samples, 1)
    }


def refine_scorer_if_needed(
    hybrid_refinement: HybridScorerRefinement,
    outcome_tracker: OutcomeTracker,
    epoch: int,
    refinement_interval: int
) -> None:
    """Refine the scorer periodically based on tracked outcomes."""

    if (epoch + 1) % refinement_interval != 0:
        return

    if not hybrid_refinement.should_refine():
        logger.info(f"Skipping refinement at epoch {epoch+1} - insufficient examples")
        return

    logger.info("=" * 80)
    logger.info(f"REFINING SCORER (Epoch {epoch+1})")
    logger.info("=" * 80)

    # Get current statistics
    stats = outcome_tracker.get_statistics()
    logger.info(f"Outcome statistics before refinement:")
    logger.info(f"  Total outcomes: {stats['total_outcomes']}")
    logger.info(f"  Mean quality: {stats['mean_quality']:.3f} ± {stats['std_quality']:.3f}")

    # Perform refinement
    refinement_result = hybrid_refinement.refine_scorer(
        learning_rate=1e-4,
        num_epochs=3,
        batch_size=16,
        min_quality=0.65,  # High-quality positive examples
        max_quality=0.35   # Low-quality negative examples
    )

    if refinement_result:
        logger.info(f"Refinement completed:")
        logger.info(f"  Examples used: {refinement_result['num_examples']}")
        logger.info(f"  Final loss: {refinement_result['final_loss']:.4f}")
        logger.info(f"  Independence score: {refinement_result['independence_score']:.4f}")

        # Interpret independence score
        ind_score = refinement_result['independence_score']
        if ind_score < 0.3:
            logger.warning("  ⚠ LOW INDEPENDENCE - Scorer may be overfitting to policy")
        elif ind_score < 0.5:
            logger.info("  ⚠ MODERATE INDEPENDENCE - Monitor closely")
        elif ind_score < 0.7:
            logger.info("  ✓ GOOD INDEPENDENCE - Scorer maintains reasonable objectivity")
        else:
            logger.info("  ✓ HIGH INDEPENDENCE - Scorer maintains strong objectivity")

    logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Train Stage 4: GRPO with Hybrid Scorer Refinement")
    parser.add_argument("--config", default="config/config.yaml", help="Config file")
    parser.add_argument("--train-data", required=True, help="Training data path")
    parser.add_argument("--val-data", required=True, help="Validation data path")
    parser.add_argument("--stage2-checkpoint", required=True, help="Stage 2 checkpoint")
    parser.add_argument("--stage3-checkpoint", required=True, help="Stage 3 checkpoint")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (keep small for LLM scoring)")
    parser.add_argument("--lr", type=float, default=0.00003, help="Learning rate")
    parser.add_argument("--device", default="mps", help="Device (cpu/cuda/mps)")
    parser.add_argument("--checkpoint-dir", default="models", help="Checkpoint directory")
    parser.add_argument("--refinement-interval", type=int, default=2, help="Refine scorer every N epochs")

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("STAGE 4 TRAINING: GRPO WITH HYBRID SCORER REFINEMENT")
    logger.info("=" * 80)

    # Load configuration
    logger.info("\n1. Loading configuration...")
    config = load_config(args.config)
    logger.info("   ✓ Configuration loaded")

    # Initialize language model
    logger.info("\n2. Initializing language model client...")
    lm_client = LocalModelClient(device=args.device)
    logger.info(f"   ✓ Language model loaded (embedding dim: {lm_client.get_hidden_size()})")

    # Load trained Stage 2 & 3 models
    logger.info("\n3. Loading trained Stage 2 & 3 models...")
    embedding_dim = lm_client.get_hidden_size()
    stage2_model = load_stage2_model(args.stage2_checkpoint, config, args.device, embedding_dim)
    stage3_model = load_stage3_model(args.stage3_checkpoint, config, args.device)

    # Load data
    logger.info("\n4. Loading training data...")
    train_episodes = EpisodeGenerator.load_episodes(Path(args.train_data))
    val_episodes = EpisodeGenerator.load_episodes(Path(args.val_data))
    logger.info(f"   ✓ Loaded {len(train_episodes)} training episodes")
    logger.info(f"   ✓ Loaded {len(val_episodes)} validation episodes")

    # Create PyTorch scorer
    logger.info("\n5. Initializing PyTorch consolidation scorer...")
    pattern_embedding_dim = config['stage2']['pattern_embedding_dim']
    state_dim = pattern_embedding_dim + 11  # pattern + stability features
    scorer = PyTorchConsolidationScorer(input_dim=state_dim, hidden_dim=512, num_actions=5)
    scorer = scorer.to(args.device)
    scorer = initialize_scorer_with_heuristics(scorer, device=args.device)
    logger.info("   ✓ PyTorch scorer initialized with heuristic-based weights")

    # Initialize outcome tracking and hybrid refinement
    logger.info("\n6. Initializing hybrid scorer refinement system...")
    outcome_tracker = OutcomeTracker(max_buffer_size=10000)
    hybrid_refinement = HybridScorerRefinement(
        base_scorer=scorer,
        outcome_tracker=outcome_tracker,
        lora_rank=8,
        lora_alpha=16,
        kl_penalty_weight=0.1,
        diversity_bonus_weight=0.05,
        device=args.device,
        target_modules=['input_encoder', 'scoring_head']  # Target scorer's linear layers
    )
    logger.info("   ✓ Hybrid refinement system initialized")
    logger.info(f"   ✓ Will refine scorer every {args.refinement_interval} epochs")

    # Create datasets
    logger.info("\n7. Creating datasets with real embeddings...")
    samples_per_episode = config['stage4'].get('samples_per_state', 4)

    train_dataset = GRPODataset(
        train_episodes, stage2_model, stage3_model, lm_client, args.device, samples_per_episode
    )
    val_dataset = GRPODataset(
        val_episodes, stage2_model, stage3_model, lm_client, args.device, samples_per_episode
    )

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

    # Initialize consolidation policy
    logger.info("\n8. Initializing consolidation policy...")
    model = ConsolidationPolicy(
        state_dim=state_dim,
        hidden_dim=config['stage4']['hidden_dim'],
        num_actions=5  # 5 consolidation actions
    ).to(args.device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"   ✓ Model initialized ({total_params:,} parameters)")

    # Initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    logger.info("\n9. Starting training with hybrid scorer refinement...")
    logger.info("=" * 80)

    best_val_score = 0.0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")
        logger.info("-" * 80)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, scorer, stage3_model,
            outcome_tracker, config, args.device, epoch
        )
        logger.info(f"Training:   Loss={train_metrics['total']:.4f}, Reward={train_metrics['mean_reward']:.4f}")

        # Log outcome statistics
        stats = outcome_tracker.get_statistics()
        logger.info(f"Outcomes:   Total={stats['total_outcomes']}, Mean Quality={stats['mean_quality']:.3f}")

        # Periodic scorer refinement
        refine_scorer_if_needed(
            hybrid_refinement,
            outcome_tracker,
            epoch - 1,  # 0-indexed for refinement check
            args.refinement_interval
        )

        # Validate
        val_metrics = evaluate(model, val_loader, scorer, stage3_model, args.device)
        logger.info(f"Validation: LLM Score={val_metrics['mean_scorer_score']:.4f}")

        # Save best model
        if val_metrics['mean_scorer_score'] > best_val_score:
            best_val_score = val_metrics['mean_scorer_score']
            checkpoint_path = checkpoint_dir / "stage4_grpo_refined_best_model.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_llm_score': best_val_score,
                'config': config
            }, checkpoint_path)
            logger.info(f"   ✓ New best model saved (LLM score: {best_val_score:.4f})")

    # Final checkpoint
    final_checkpoint_path = checkpoint_dir / "stage4_grpo_refined_final_model.pt"
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, final_checkpoint_path)

    # Final outcome analysis
    logger.info("\n" + "=" * 80)
    logger.info("FINAL OUTCOME ANALYSIS")
    logger.info("=" * 80)

    final_stats = outcome_tracker.get_statistics()
    logger.info(f"Total outcomes collected: {final_stats['total_outcomes']}")
    logger.info(f"Overall mean quality: {final_stats['mean_quality']:.3f} ± {final_stats['std_quality']:.3f}")
    logger.info(f"Quality distribution:")
    for quality, count in final_stats['quality_distribution'].items():
        pct = 100.0 * count / final_stats['total_outcomes'] if final_stats['total_outcomes'] > 0 else 0
        logger.info(f"  {quality}: {count} ({pct:.1f}%)")

    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 80)
    logger.info(f"Best validation LLM score: {best_val_score:.4f}")
    logger.info(f"Best model saved to: {checkpoint_path}")
    logger.info(f"Final model saved to: {final_checkpoint_path}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
