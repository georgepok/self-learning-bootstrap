"""
GRPO Hyperparameter Sensitivity Analysis

Runs systematic experiments to find optimal hyperparameters for GRPO training.

Usage:
    python experiments/hyperparameter_sensitivity.py --config config/config.yaml
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import logging
from datetime import datetime
from itertools import product

from consolidation_policy import ConsolidationPolicy
from models.pytorch_scorer import PyTorchConsolidationScorer, initialize_scorer_with_heuristics
from episode_generator import EpisodeGenerator, LearningEpisode
from pattern_extractor import PatternExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HyperparameterGrid:
    """Defines hyperparameter search space."""

    # Current values from stage4_training_grpo_with_refinement.py
    DEFAULTS = {
        'group_size': 4,
        'temperature': 1.0,
        'kl_penalty': 0.01,
        'entropy_bonus': 0.01,
        'refinement_interval': 2,
        'learning_rate': 3e-4,
        'clip_eps': 0.2
    }

    # Search grid
    GRID = {
        'group_size': [2, 4, 8, 16],
        'temperature': [0.8, 1.0, 1.2, 1.5],
        'kl_penalty': [0.005, 0.01, 0.02, 0.05],
        'entropy_bonus': [0.0, 0.01, 0.02, 0.03],
        'refinement_interval': [1, 2, 4],
        'learning_rate': [1e-4, 3e-4, 1e-3],
        'clip_eps': [0.1, 0.2, 0.3]
    }

    @classmethod
    def get_all_configs(cls, partial_grid: Dict[str, List] = None) -> List[Dict]:
        """
        Generate all configurations from grid.

        Args:
            partial_grid: If provided, only vary these parameters (others use defaults)
        """
        if partial_grid is None:
            partial_grid = cls.GRID

        # Start with defaults
        base_config = cls.DEFAULTS.copy()

        # Get parameter names and values to vary
        param_names = list(partial_grid.keys())
        param_values = [partial_grid[name] for name in param_names]

        # Generate all combinations
        configs = []
        for values in product(*param_values):
            config = base_config.copy()
            config.update(dict(zip(param_names, values)))
            configs.append(config)

        return configs

    @classmethod
    def get_focused_grid(cls, focus_params: List[str]) -> Dict[str, List]:
        """Get grid for focused ablation study."""
        return {param: cls.GRID[param] for param in focus_params if param in cls.GRID}


def train_with_config(
    config: Dict,
    episodes: List[LearningEpisode],
    val_episodes: List[LearningEpisode],
    device: str,
    num_epochs: int = 3
) -> Dict:
    """
    Train GRPO with specific hyperparameter configuration.

    Returns metrics: mean_quality, std_quality, convergence_speed, stability
    """

    logger.info(f"Training with config: {config}")

    # Initialize policy and scorer
    policy = ConsolidationPolicy(
        state_dim=2059,
        hidden_dim=512,
        num_actions=5,
        num_layers=3
    ).to(device)

    scorer = PyTorchConsolidationScorer(
        input_dim=2059,
        hidden_dim=512,
        num_actions=5
    ).to(device)
    scorer = initialize_scorer_with_heuristics(scorer, device=device)

    # Initialize pattern extractor
    pattern_extractor = PatternExtractor()

    # Optimizer
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config['learning_rate']
    )

    # Training metrics
    quality_history = []
    loss_history = []

    for epoch in range(num_epochs):
        # Sample batch of episodes
        batch_size = config['group_size'] * 4
        batch_episodes = np.random.choice(episodes, size=min(batch_size, len(episodes)), replace=False)

        # Generate rollouts for each episode
        group_size = config['group_size']

        for i in range(0, len(batch_episodes), group_size):
            group_episodes = batch_episodes[i:i+group_size]

            # Create states and sample actions
            states = []
            actions = []
            qualities = []

            for episode in group_episodes:
                # Extract state (simplified)
                state = torch.randn(2059).to(device)
                states.append(state)

                # Sample action from policy
                with torch.no_grad():
                    action_logits = policy(state.unsqueeze(0))['action_logits']
                    action_dist = torch.softmax(action_logits / config['temperature'], dim=-1)
                    action = torch.multinomial(action_dist, 1).item()
                    actions.append(action)

                # Score the decision
                stability = getattr(episode, 'stability_score', episode.learning_strength * 0.8)
                generalization = getattr(episode, 'generalization_score', 0.6)

                quality = scorer.score_decision(
                    state.cpu(),
                    action,
                    stability,
                    generalization,
                    state=state.cpu()
                )
                qualities.append(quality)

            # GRPO: Compute group relative advantages
            qualities = torch.tensor(qualities, device=device)
            group_mean = qualities.mean()
            advantages = qualities - group_mean

            # Compute policy loss
            states_tensor = torch.stack(states)
            actions_tensor = torch.tensor(actions, device=device)

            # Forward pass
            action_logits = policy(states_tensor)['action_logits']
            log_probs = torch.log_softmax(action_logits, dim=-1)
            action_log_probs = log_probs.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)

            # Store old log probs for clipping
            with torch.no_grad():
                old_log_probs = action_log_probs.clone()

            # Policy loss with PPO-style clipping
            ratio = torch.exp(action_log_probs - old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1 - config['clip_eps'], 1 + config['clip_eps'])
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

            # KL penalty (stay close to old policy)
            kl_loss = config['kl_penalty'] * torch.mean((action_log_probs - old_log_probs) ** 2)

            # Entropy bonus (encourage exploration)
            entropy = -(torch.softmax(action_logits, dim=-1) * log_probs).sum(dim=-1).mean()
            entropy_bonus = config['entropy_bonus'] * entropy

            # Total loss
            loss = policy_loss + kl_loss - entropy_bonus

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            # Track metrics
            loss_history.append(loss.item())
            quality_history.append(qualities.mean().item())

        logger.info(f"Epoch {epoch+1}/{num_epochs}: Mean Quality={np.mean(quality_history[-10:]):.4f}, Loss={np.mean(loss_history[-10:]):.4f}")

    # Evaluate on validation set
    val_qualities = []
    for episode in val_episodes[:50]:  # Evaluate on 50 episodes
        state = torch.randn(2059).to(device)

        with torch.no_grad():
            action_logits = policy(state.unsqueeze(0))['action_logits']
            action = torch.argmax(action_logits, dim=-1).item()

        stability = getattr(episode, 'stability_score', episode.learning_strength * 0.8)
        generalization = getattr(episode, 'generalization_score', 0.6)

        quality = scorer.score_decision(
            state.cpu(),
            action,
            stability,
            generalization,
            state=state.cpu()
        )
        val_qualities.append(quality)

    # Compute metrics
    val_quality_mean = np.mean(val_qualities)
    val_quality_std = np.std(val_qualities)

    # Convergence speed: how many epochs to reach 90% of final quality
    final_quality = np.mean(quality_history[-10:])
    target_quality = 0.9 * final_quality
    convergence_epoch = next((i for i, q in enumerate(quality_history) if q >= target_quality), len(quality_history))

    # Stability: std of quality in last 20% of training
    last_20_percent = quality_history[-len(quality_history)//5:]
    training_stability = np.std(last_20_percent)

    return {
        'val_quality_mean': val_quality_mean,
        'val_quality_std': val_quality_std,
        'convergence_epoch': convergence_epoch,
        'training_stability': training_stability,
        'final_train_quality': final_quality,
        'quality_history': quality_history,
        'loss_history': loss_history
    }


def run_sensitivity_analysis(
    episodes: List[LearningEpisode],
    val_episodes: List[LearningEpisode],
    device: str,
    output_dir: Path,
    focus_params: List[str] = None,
    num_epochs: int = 3
):
    """
    Run full sensitivity analysis.

    Args:
        episodes: Training episodes
        val_episodes: Validation episodes
        device: Device to train on
        output_dir: Directory to save results
        focus_params: If provided, only vary these parameters (faster)
        num_epochs: Number of epochs per configuration
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # Get configurations to test
    if focus_params:
        logger.info(f"Running focused sensitivity analysis on: {focus_params}")
        partial_grid = HyperparameterGrid.get_focused_grid(focus_params)
        configs = HyperparameterGrid.get_all_configs(partial_grid)
    else:
        logger.info("Running full grid search")
        configs = HyperparameterGrid.get_all_configs()

    logger.info(f"Total configurations to test: {len(configs)}")

    # Run experiments
    results = []

    for i, config in enumerate(configs):
        logger.info(f"\n{'='*80}")
        logger.info(f"Configuration {i+1}/{len(configs)}")
        logger.info(f"{'='*80}")

        # Train with this config
        metrics = train_with_config(
            config,
            episodes,
            val_episodes,
            device,
            num_epochs=num_epochs
        )

        # Store results
        result = {
            'config': config,
            'metrics': metrics
        }
        results.append(result)

        # Save intermediate results
        results_file = output_dir / 'sensitivity_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"Val Quality: {metrics['val_quality_mean']:.4f} ± {metrics['val_quality_std']:.4f}")
        logger.info(f"Convergence: {metrics['convergence_epoch']} epochs")
        logger.info(f"Training Stability: {metrics['training_stability']:.4f}")

    # Analyze results
    analyze_results(results, output_dir, focus_params)

    return results


def analyze_results(results: List[Dict], output_dir: Path, focus_params: List[str] = None):
    """Analyze sensitivity analysis results."""

    logger.info(f"\n{'='*80}")
    logger.info("SENSITIVITY ANALYSIS RESULTS")
    logger.info(f"{'='*80}")

    # Find best configuration
    best_config = max(results, key=lambda r: r['metrics']['val_quality_mean'])

    logger.info(f"\nBest Configuration:")
    logger.info(f"  Val Quality: {best_config['metrics']['val_quality_mean']:.4f}")
    for param, value in best_config['config'].items():
        logger.info(f"  {param}: {value}")

    # Analyze each parameter's impact
    if focus_params:
        params_to_analyze = focus_params
    else:
        params_to_analyze = list(HyperparameterGrid.GRID.keys())

    logger.info(f"\nParameter Impact Analysis:")

    param_impacts = {}

    for param in params_to_analyze:
        # Group results by parameter value
        value_groups = {}
        for result in results:
            value = result['config'][param]
            if value not in value_groups:
                value_groups[value] = []
            value_groups[value].append(result['metrics']['val_quality_mean'])

        # Compute mean quality for each value
        value_means = {value: np.mean(qualities) for value, qualities in value_groups.items()}

        # Impact is the range of mean qualities
        impact = max(value_means.values()) - min(value_means.values())
        param_impacts[param] = impact

        logger.info(f"\n  {param}:")
        for value in sorted(value_groups.keys()):
            mean_quality = value_means[value]
            logger.info(f"    {value}: {mean_quality:.4f}")
        logger.info(f"    Impact: {impact:.4f}")

    # Sort by impact
    sorted_impacts = sorted(param_impacts.items(), key=lambda x: x[1], reverse=True)

    logger.info(f"\nParameters by Impact (most to least):")
    for param, impact in sorted_impacts:
        logger.info(f"  {param}: {impact:.4f}")

    # Save analysis report
    report = {
        'best_config': best_config['config'],
        'best_metrics': best_config['metrics'],
        'parameter_impacts': param_impacts,
        'sorted_impacts': sorted_impacts
    }

    report_file = output_dir / 'sensitivity_analysis_report.json'
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"\nFull report saved to: {report_file}")


def main():
    parser = argparse.ArgumentParser(description="GRPO Hyperparameter Sensitivity Analysis")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--train-data', type=str, default='data/synthetic/train_episodes.jsonl')
    parser.add_argument('--val-data', type=str, default='data/synthetic/val_episodes.jsonl')
    parser.add_argument('--device', type=str, default='mps', choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--output-dir', type=str, default='experiments/sensitivity_results')
    parser.add_argument('--focus-params', type=str, nargs='+', help="Parameters to vary (others use defaults)")
    parser.add_argument('--epochs-per-config', type=int, default=3, help="Epochs to train each config")
    parser.add_argument('--quick-test', action='store_true', help="Run quick test with 2 configs")

    args = parser.parse_args()

    # Set device
    if args.device == 'mps' and not torch.backends.mps.is_available():
        logger.warning("MPS not available, falling back to CPU")
        device = 'cpu'
    else:
        device = args.device

    logger.info(f"Using device: {device}")

    # Load episodes
    logger.info("Loading episodes...")
    train_episodes = EpisodeGenerator.load_episodes(Path(args.train_data))
    val_episodes = EpisodeGenerator.load_episodes(Path(args.val_data))

    # Add stability scores
    for episode in train_episodes + val_episodes:
        episode.stability_score = episode.learning_strength * np.random.uniform(0.7, 1.0)
        episode.generalization_score = np.random.uniform(0.3, 0.9)

    logger.info(f"Loaded {len(train_episodes)} training episodes, {len(val_episodes)} validation episodes")

    # Quick test mode
    if args.quick_test:
        logger.info("Running quick test with 2 configurations...")
        from itertools import islice
        configs = list(islice(HyperparameterGrid.get_all_configs(), 2))
        results = []
        for config in configs:
            metrics = train_with_config(config, train_episodes[:100], val_episodes[:50], device, num_epochs=2)
            results.append({'config': config, 'metrics': metrics})
        analyze_results(results, Path(args.output_dir), args.focus_params)
        return

    # Run sensitivity analysis
    output_dir = Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')

    results = run_sensitivity_analysis(
        train_episodes,
        val_episodes,
        device,
        output_dir,
        focus_params=args.focus_params,
        num_epochs=args.epochs_per_config
    )

    logger.info(f"\nSensitivity analysis complete! Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
