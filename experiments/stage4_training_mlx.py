#!/usr/bin/env python3
"""
Stage 4 Training: Consolidation Policy with MLX Qwen Models

This is a simplified MLX-optimized version of Stage 4 training that uses:
1. MLXQwenPolicyNetwork - LoRA-adapted Qwen2.5 policy network
2. MLXQwenScorerNetwork - LoRA-adapted Qwen2.5 scorer network
3. GRPO-style training optimized for Apple Silicon

Key differences from PyTorch version:
- No device management (.to(device)) - MLX handles this automatically
- Uses MLX arrays instead of PyTorch tensors
- Optimized for M-series chip performance
- Simpler architecture leveraging Qwen2.5's built-in capabilities
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import warnings
# Suppress Pydantic warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')

import logging
import argparse
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from typing import Dict, List, Tuple
import json
import numpy as np
from tqdm import tqdm

from utils import load_config
from episode_generator import LearningEpisode
from consolidation_policy import ConsolidationAction
from models.mlx_qwen_policy import MLXQwenPolicyNetwork
from models.mlx_qwen_scorer import MLXQwenScorerNetwork

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_episodes(data_path: str) -> List[LearningEpisode]:
    """Load episodes from JSONL file."""
    episodes = []
    with open(data_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            episode = LearningEpisode(**data)
            if episode.learning_occurred:
                episodes.append(episode)
    logger.info(f"Loaded {len(episodes)} positive learning episodes from {data_path}")
    return episodes


def compute_state_from_episode(
    episode: LearningEpisode,
    lm_client
) -> np.ndarray:
    """
    Compute state representation for an episode using embeddings.

    For MLX models, we use a simplified state that combines:
    - Pattern embedding (2048 dims from Qwen embedding)
    - Stability features (512 dims for various metrics)

    Total: 2560 dimensions
    """
    # Get embeddings for context
    before_embed = lm_client.get_embedding(episode.context_before, pooling="mean")
    after_embed = lm_client.get_embedding(episode.context_after, pooling="mean")
    task_embed = lm_client.get_embedding(episode.task, pooling="mean")

    # Combine embeddings as pattern representation
    pattern_embedding = np.concatenate([
        before_embed[:683],  # First 683 dims from before
        after_embed[:683],   # First 683 dims from after
        task_embed[:682]     # First 682 dims from task
    ])  # Total: 2048 dims

    # Create stability features (512 dims)
    # In a full implementation, these would come from Stage 2 & 3 models
    # For now, we use simplified heuristics
    stability_features = np.zeros(512, dtype=np.float32)

    # Set key stability metrics (first few dims are most important)
    # Use simple heuristics based on episode properties
    stability_features[0] = 0.8 if episode.learning_occurred else 0.3  # quality_score
    stability_features[1] = 0.7  # stability_score (default)
    stability_features[2] = 1.0  # revision_count (simplified)
    stability_features[3] = 0.8  # test_pass_rate (default)
    stability_features[4] = 1.0  # validation_count (default)

    # Combine into full state
    state = np.concatenate([pattern_embedding, stability_features])
    return state.astype(np.float32)


def sample_and_score_actions_mlx(
    policy: MLXQwenPolicyNetwork,
    states: mx.array,
    scorer: MLXQwenScorerNetwork,
    samples_per_state: int = 4
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Sample actions from policy and score them using MLX scorer.

    Args:
        policy: MLX policy network
        states: Batch of states [batch_size, 2560]
        scorer: MLX scorer network
        samples_per_state: Number of action samples per state

    Returns:
        sampled_actions: [batch_size * samples_per_state] - sampled action indices
        action_log_probs: [batch_size * samples_per_state] - log probs
        scorer_scores: [batch_size * samples_per_state] - quality scores
    """
    batch_size = states.shape[0]

    # Get policy outputs (no gradient needed for sampling)
    action_logits, _ = policy.forward(states)
    action_probs = mx.softmax(action_logits, axis=-1)

    # Sample multiple actions per state
    all_actions = []
    all_log_probs = []
    all_scores = []

    for i in range(batch_size):
        state = states[i:i+1]  # Keep batch dimension
        probs = action_probs[i]

        # Sample actions
        probs_np = np.array(probs)
        sampled_action_indices = np.random.choice(
            5,  # num_actions
            size=samples_per_state,
            p=probs_np,
            replace=True
        )

        # Compute log probs
        log_probs = mx.log(probs + 1e-10)

        # Score each sampled action
        for action_idx in sampled_action_indices:
            # Convert to Python int for MLX compatibility
            action_idx = int(action_idx)

            # Get log prob
            log_prob = log_probs[action_idx]

            # Score with MLX scorer
            score = scorer.score_decision(state, action_idx)

            all_actions.append(action_idx)
            all_log_probs.append(float(log_prob))
            all_scores.append(float(score))

    return (
        mx.array(all_actions, dtype=mx.int32),
        mx.array(all_log_probs, dtype=mx.float32),
        mx.array(all_scores, dtype=mx.float32)
    )


def compute_grpo_loss(
    policy: MLXQwenPolicyNetwork,
    states: mx.array,
    actions: mx.array,
    advantages: mx.array
) -> mx.array:
    """
    Compute GRPO loss for policy optimization with numerical stability.

    Args:
        policy: MLX policy network
        states: Batch of states
        actions: Sampled actions
        advantages: Advantages computed from scorer scores

    Returns:
        loss: Scalar loss value
    """
    # Get policy outputs
    action_logits, state_values = policy.forward(states)

    # Compute log probabilities (MLX doesn't have log_softmax in core)
    log_probs_all = mx.log(mx.softmax(action_logits, axis=-1) + 1e-10)

    # Gather log probs for selected actions
    batch_indices = mx.arange(states.shape[0])
    log_probs = log_probs_all[batch_indices, actions]

    # Clip advantages to prevent extreme values
    advantages_clipped = mx.clip(advantages, -10.0, 10.0)

    # Policy loss (REINFORCE with advantage)
    policy_loss = -mx.mean(log_probs * advantages_clipped)

    # Value loss (MSE between predicted and actual returns)
    # Use clipped advantages as target
    value_targets = advantages_clipped
    value_errors = state_values.squeeze() - value_targets

    # Clip value errors to prevent explosion
    value_errors_clipped = mx.clip(value_errors, -10.0, 10.0)
    value_loss = mx.mean(value_errors_clipped ** 2)

    # Total loss with reduced value loss coefficient for stability
    loss = policy_loss + 0.1 * value_loss

    # Clip total loss to prevent extreme updates
    loss = mx.clip(loss, -100.0, 100.0)

    return loss


def train_epoch_mlx(
    policy: MLXQwenPolicyNetwork,
    scorer: MLXQwenScorerNetwork,
    episodes: List[LearningEpisode],
    lm_client,
    optimizer,
    batch_size: int = 4,
    samples_per_state: int = 4,
    log_interval: int = 1,  # Log every N batches
    max_batches: int = None  # Maximum batches to process (for testing)
) -> Dict[str, float]:
    """Train for one epoch using MLX with detailed per-batch logging."""

    total_loss = 0.0
    total_reward = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    num_batches = 0

    # Running averages for smooth visualization
    running_loss = 0.0
    running_reward = 0.0
    alpha = 0.9  # EMA smoothing factor

    # Shuffle episodes
    np.random.shuffle(episodes)

    # Process in batches
    total_steps = (len(episodes) + batch_size - 1) // batch_size

    logger.info(f"\nTraining on {len(episodes)} episodes ({total_steps} batches)")
    logger.info("=" * 100)

    for i in range(0, len(episodes), batch_size):
        batch_idx = i // batch_size + 1

        # Check if we've reached max_batches limit
        if max_batches is not None and batch_idx > max_batches:
            logger.info(f"\n⚠ Reached max_batches limit ({max_batches}), stopping early")
            break

        batch_episodes = episodes[i:i + batch_size]

        # Compute states
        states_np = np.stack([
            compute_state_from_episode(ep, lm_client)
            for ep in batch_episodes
        ])
        states = mx.array(states_np)

        # Sample and score actions
        actions, log_probs, scores = sample_and_score_actions_mlx(
            policy, states, scorer, samples_per_state
        )

        # Compute advantages (normalize scores with stability checks)
        score_mean = mx.mean(scores)
        score_std = mx.std(scores)

        # Ensure std is not too small to prevent division issues
        score_std = mx.maximum(score_std, 0.01)

        # Normalize advantages
        advantages = (scores - score_mean) / score_std

        # Clip advantages to prevent extreme values before loss computation
        advantages = mx.clip(advantages, -5.0, 5.0)

        # Expand states to match sampled actions
        states_expanded = mx.repeat(states, samples_per_state, axis=0)

        # Compute loss and gradients using nn.value_and_grad for module
        def loss_fn(model):
            return compute_grpo_loss(model, states_expanded, actions, advantages)

        loss, grads = nn.value_and_grad(policy, loss_fn)(policy)

        # Compute gradient norm for monitoring (before clipping)
        grad_norm = 0.0
        for param_name, grad in grads.items():
            if isinstance(grad, dict):
                for k, v in grad.items():
                    if isinstance(v, mx.array):
                        grad_norm += float(mx.sum(v ** 2))
            elif isinstance(grad, mx.array):
                grad_norm += float(mx.sum(grad ** 2))
        grad_norm = np.sqrt(grad_norm)

        # Clip gradients to prevent explosion
        max_grad_norm = 1.0
        if grad_norm > max_grad_norm:
            scale = max_grad_norm / grad_norm
            # Scale down gradients
            def clip_grads_recursive(grad_dict, scale):
                clipped = {}
                for key, value in grad_dict.items():
                    if isinstance(value, dict):
                        clipped[key] = clip_grads_recursive(value, scale)
                    elif isinstance(value, mx.array):
                        clipped[key] = value * scale
                    else:
                        clipped[key] = value
                return clipped

            grads = clip_grads_recursive(grads, scale)

        # Update policy
        optimizer.update(policy, grads)
        mx.eval(policy.parameters())  # Ensure updates are applied

        # Extract detailed metrics
        batch_loss = float(loss)
        batch_reward = float(mx.mean(scores))
        min_score = float(mx.min(scores))
        max_score = float(mx.max(scores))
        std_score = float(mx.std(scores))

        # Compute policy entropy for exploration monitoring
        action_logits, _ = policy.forward(states)
        action_probs = mx.softmax(action_logits, axis=-1)
        log_probs_dist = mx.log(action_probs + 1e-10)
        entropy = -mx.mean(mx.sum(action_probs * log_probs_dist, axis=-1))
        batch_entropy = float(entropy)

        # Update running averages
        if num_batches == 0:
            running_loss = batch_loss
            running_reward = batch_reward
        else:
            running_loss = alpha * running_loss + (1 - alpha) * batch_loss
            running_reward = alpha * running_reward + (1 - alpha) * batch_reward

        # Track metrics
        total_loss += batch_loss
        total_reward += batch_reward
        num_batches += 1

        # Log per-batch metrics
        if batch_idx % log_interval == 0 or batch_idx == total_steps:
            progress_pct = 100 * batch_idx / total_steps

            logger.info(f"\nBatch {batch_idx}/{total_steps} ({progress_pct:.1f}%)")
            logger.info("-" * 100)
            logger.info(f"  Loss:             {batch_loss:.4f}  (running avg: {running_loss:.4f})")
            logger.info(f"  Reward:           {batch_reward:.4f}  (running avg: {running_reward:.4f})")
            logger.info(f"  Score Range:      [{min_score:.3f}, {max_score:.3f}]  (std: {std_score:.3f})")
            logger.info(f"  Policy Entropy:   {batch_entropy:.4f}")
            logger.info(f"  Gradient Norm:    {grad_norm:.4f}")
            logger.info(f"  Avg Loss:         {total_loss / num_batches:.4f}")
            logger.info(f"  Avg Reward:       {total_reward / num_batches:.4f}")

    logger.info("\n" + "=" * 100)
    logger.info("Epoch Complete")
    logger.info("=" * 100)

    return {
        'loss': total_loss / num_batches,
        'avg_reward': total_reward / num_batches,
        'final_running_loss': running_loss,
        'final_running_reward': running_reward
    }


def evaluate_mlx(
    policy: MLXQwenPolicyNetwork,
    scorer: MLXQwenScorerNetwork,
    episodes: List[LearningEpisode],
    lm_client,
    batch_size: int = 4
) -> Dict[str, float]:
    """Evaluate policy on validation set."""

    total_reward = 0.0
    num_samples = 0
    action_counts = {action.name: 0 for action in ConsolidationAction}

    for i in range(0, len(episodes), batch_size):
        batch_episodes = episodes[i:i + batch_size]

        # Compute states
        states_np = np.stack([
            compute_state_from_episode(ep, lm_client)
            for ep in batch_episodes
        ])
        states = mx.array(states_np)

        # Select actions deterministically
        for j in range(len(batch_episodes)):
            state = states[j:j+1]
            action, _, _ = policy.select_action(state, deterministic=True)
            score = scorer.score_decision(state, action)

            total_reward += score
            num_samples += 1

            action_name = ConsolidationAction(action).name
            action_counts[action_name] += 1

    return {
        'avg_reward': total_reward / num_samples,
        'action_distribution': action_counts
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 4 MLX Training")
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--train-data', type=str, required=True)
    parser.add_argument('--val-data', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--samples-per-state', type=int, default=4)
    parser.add_argument('--save-dir', type=str, default='models')
    parser.add_argument('--max-batches', type=int, default=None,
                        help='Maximum batches per epoch (for testing)')
    parser.add_argument('--log-interval', type=int, default=1,
                        help='Log metrics every N batches')

    args = parser.parse_args()

    logger.info("="*80)
    logger.info("STAGE 4 TRAINING: MLX QWEN MODELS")
    logger.info("="*80)

    # Load config
    config = load_config(args.config)

    # Load episodes
    train_episodes = load_episodes(args.train_data)
    val_episodes = load_episodes(args.val_data)

    logger.info(f"Train episodes: {len(train_episodes)}")
    logger.info(f"Val episodes: {len(val_episodes)}")

    # Initialize LM client for embeddings
    from local_model_client import LocalModelClient
    lm_client = LocalModelClient()

    # Initialize MLX models
    logger.info("\nInitializing MLX Qwen models...")
    policy = MLXQwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    scorer = MLXQwenScorerNetwork(lora_rank=8, lora_alpha=16)

    # Log parameter counts
    policy_params = policy.count_parameters()
    scorer_params = scorer.count_parameters()
    logger.info(f"\nPolicy Network:")
    logger.info(f"  Total params: {policy_params['total']:,}")
    logger.info(f"  Trainable params: {policy_params['trainable']:,} ({policy_params['trainable_percent']:.2f}%)")
    logger.info(f"\nScorer Network:")
    logger.info(f"  Total params: {scorer_params['total']:,}")
    logger.info(f"  Trainable params: {scorer_params['trainable']:,} ({scorer_params['trainable_percent']:.2f}%)")

    # Initialize optimizer (Adam for policy only)
    optimizer = optim.Adam(learning_rate=args.learning_rate)

    # Training loop
    logger.info(f"\nStarting training for {args.epochs} epochs...")
    best_val_reward = float('-inf')

    for epoch in range(args.epochs):
        logger.info(f"\n{'='*80}")
        logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        logger.info(f"{'='*80}")

        # Train
        train_metrics = train_epoch_mlx(
            policy, scorer, train_episodes, lm_client,
            optimizer, args.batch_size, args.samples_per_state,
            args.log_interval, args.max_batches
        )

        logger.info(f"\nTrain Metrics:")
        logger.info(f"  Loss: {train_metrics['loss']:.4f}")
        logger.info(f"  Avg Reward: {train_metrics['avg_reward']:.4f}")

        # Evaluate
        val_metrics = evaluate_mlx(
            policy, scorer, val_episodes, lm_client, args.batch_size
        )

        logger.info(f"\nValidation Metrics:")
        logger.info(f"  Avg Reward: {val_metrics['avg_reward']:.4f}")
        logger.info(f"  Action Distribution:")
        for action, count in val_metrics['action_distribution'].items():
            logger.info(f"    {action}: {count}")

        # Save best model
        if val_metrics['avg_reward'] > best_val_reward:
            best_val_reward = val_metrics['avg_reward']
            save_path = Path(args.save_dir) / "stage4_mlx_policy_best.safetensors"
            policy.save_weights(save_path)
            logger.info(f"\n✓ Saved best model to {save_path}")

    logger.info(f"\n{'='*80}")
    logger.info("TRAINING COMPLETE!")
    logger.info(f"{'='*80}")
    logger.info(f"Best validation reward: {best_val_reward:.4f}")


if __name__ == "__main__":
    main()
