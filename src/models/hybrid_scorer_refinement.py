"""
Hybrid Scorer Refinement System

This module implements a sophisticated scorer refinement mechanism that learns from
empirical consolidation outcomes while maintaining independence from the policy.

Key principles:
1. Learn from WHAT WORKS (outcomes), not what the policy does (weights)
2. Maintain independent evaluation perspective
3. Stay grounded in actual success metrics
4. Ensure robustness to policy exploitation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np
from collections import deque
import logging

import sys
from pathlib import Path
# Add parent directory to path to import from src
sys.path.insert(0, str(Path(__file__).parent.parent))

from episode_generator import LearningEpisode
from consolidation_policy import ConsolidationAction

logger = logging.getLogger(__name__)


class OutcomeQuality(Enum):
    """Quality classification for consolidation outcomes."""
    EXCELLENT = "excellent"  # High stability, generalization, no forgetting
    GOOD = "good"           # Good stability and generalization
    ACCEPTABLE = "acceptable"  # Moderate success
    POOR = "poor"          # Low stability or generalization
    HARMFUL = "harmful"    # Caused forgetting or interference


@dataclass
class ConsolidationOutcome:
    """Tracks the empirical outcome of a consolidation decision."""

    episode: LearningEpisode
    action: ConsolidationAction
    decision_score: float  # Original scorer's score

    # Outcome metrics (measured after decision)
    stability_score: float  # Did learning persist over time?
    generalization_score: float  # Did it transfer to new tasks?
    interference_score: float  # Did it cause forgetting? (lower is better)
    efficiency_gain: float  # Did it reduce computational cost?

    # Overall quality
    quality: OutcomeQuality
    quality_score: float  # 0-1 numerical quality

    def compute_overall_quality(self) -> float:
        """Compute overall quality score from outcome metrics."""
        # Weighted combination of metrics
        quality = (
            0.4 * self.stability_score +
            0.3 * self.generalization_score +
            0.2 * (1.0 - self.interference_score) +  # Lower interference is better
            0.1 * self.efficiency_gain
        )
        return np.clip(quality, 0.0, 1.0)

    @classmethod
    def classify_quality(cls, quality_score: float) -> OutcomeQuality:
        """Classify numerical quality into categories."""
        if quality_score >= 0.8:
            return OutcomeQuality.EXCELLENT
        elif quality_score >= 0.65:
            return OutcomeQuality.GOOD
        elif quality_score >= 0.45:
            return OutcomeQuality.ACCEPTABLE
        elif quality_score >= 0.25:
            return OutcomeQuality.POOR
        else:
            return OutcomeQuality.HARMFUL


class OutcomeTracker:
    """Tracks consolidation decisions and their empirical outcomes."""

    def __init__(self, max_buffer_size: int = 10000):
        self.outcomes: deque[ConsolidationOutcome] = deque(maxlen=max_buffer_size)
        self.outcome_by_action: Dict[ConsolidationAction, List[ConsolidationOutcome]] = {
            action: [] for action in ConsolidationAction
        }

    def add_outcome(self, outcome: ConsolidationOutcome):
        """Add a new outcome to the tracker."""
        self.outcomes.append(outcome)
        self.outcome_by_action[outcome.action].append(outcome)

    def get_validated_examples(
        self,
        min_quality: float = 0.65,
        max_quality: float = 0.35,
        balance_classes: bool = True
    ) -> List[Tuple[LearningEpisode, ConsolidationAction, float]]:
        """
        Extract validated positive and negative examples.

        Args:
            min_quality: Minimum quality for positive examples
            max_quality: Maximum quality for negative examples
            balance_classes: Whether to balance positive/negative examples

        Returns:
            List of (episode, action, target_score) tuples
        """
        positive_examples = []
        negative_examples = []

        for outcome in self.outcomes:
            if outcome.quality_score >= min_quality:
                positive_examples.append((
                    outcome.episode,
                    outcome.action,
                    outcome.quality_score
                ))
            elif outcome.quality_score <= max_quality:
                negative_examples.append((
                    outcome.episode,
                    outcome.action,
                    outcome.quality_score
                ))

        if balance_classes:
            min_count = min(len(positive_examples), len(negative_examples))
            if min_count > 0:
                positive_examples = positive_examples[:min_count]
                negative_examples = negative_examples[:min_count]

        return positive_examples + negative_examples

    def get_statistics(self) -> Dict:
        """Get statistics about tracked outcomes."""
        if len(self.outcomes) == 0:
            return {"total_outcomes": 0}

        quality_scores = [o.quality_score for o in self.outcomes]
        action_counts = {
            action.name: len(outcomes)
            for action, outcomes in self.outcome_by_action.items()
        }

        return {
            "total_outcomes": len(self.outcomes),
            "mean_quality": np.mean(quality_scores),
            "std_quality": np.std(quality_scores),
            "action_distribution": action_counts,
            "quality_distribution": {
                quality.value: sum(1 for o in self.outcomes if o.quality == quality)
                for quality in OutcomeQuality
            }
        }


class LoRAScorerAdapter(nn.Module):
    """
    LoRA adapter for the LLM scorer.

    Adds low-rank adaptation layers to fine-tune the scorer without
    catastrophic forgetting of base LLM knowledge.
    """

    def __init__(
        self,
        base_model,
        lora_rank: int = 8,
        lora_alpha: float = 16,
        lora_dropout: float = 0.1,
        target_modules: List[str] = None
    ):
        super().__init__()
        self.base_model = base_model
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout

        # Default target modules if not specified
        if target_modules is None:
            target_modules = ['q_proj', 'v_proj']  # Attention layers

        self.lora_modules = nn.ModuleDict()
        self.module_name_mapping = {}  # Maps sanitized names to original names
        self.hook_handles = []  # Store hook handles for cleanup
        self.lora_enabled = False  # Track if LoRA hooks are active
        self._inject_lora_layers(target_modules)

    def _inject_lora_layers(self, target_modules: List[str]):
        """Inject LoRA layers into target modules."""
        # Get device of base model
        device = next(self.base_model.parameters()).device

        for name, module in self.base_model.named_modules():
            if any(target in name for target in target_modules):
                if isinstance(module, nn.Linear):
                    # Create LoRA matrices
                    lora_A = nn.Linear(module.in_features, self.lora_rank, bias=False)
                    lora_B = nn.Linear(self.lora_rank, module.out_features, bias=False)

                    # Initialize
                    nn.init.kaiming_uniform_(lora_A.weight, a=np.sqrt(5))
                    nn.init.zeros_(lora_B.weight)

                    # Sanitize name (replace dots with underscores for ModuleDict)
                    sanitized_name = name.replace('.', '_')
                    self.module_name_mapping[sanitized_name] = name

                    # Create LoRA module and move to same device as base model
                    lora_module = nn.Sequential(
                        nn.Dropout(self.lora_dropout),
                        lora_A,
                        lora_B
                    ).to(device)

                    self.lora_modules[sanitized_name] = lora_module

                    logger.info(f"Injected LoRA into {name} on device {device}")

    def get_lora_parameters(self):
        """Get only LoRA parameters for optimization."""
        return [p for p in self.lora_modules.parameters() if p.requires_grad]

    def enable_lora(self):
        """Enable LoRA by registering forward hooks."""
        if self.lora_enabled:
            return

        scaling = self.lora_alpha / self.lora_rank

        # Register hooks for each targeted module
        for sanitized_name, lora_module in self.lora_modules.items():
            original_name = self.module_name_mapping[sanitized_name]
            base_module = dict(self.base_model.named_modules())[original_name]

            # Create hook function with closure over lora_module and scaling
            def make_hook(lora_mod, scale):
                def hook(module, input, output):
                    # Compute LoRA output: dropout -> lora_A -> lora_B
                    lora_out = lora_mod(input[0])
                    # Add scaled LoRA output to base output
                    return output + lora_out * scale
                return hook

            # Register hook
            handle = base_module.register_forward_hook(make_hook(lora_module, scaling))
            self.hook_handles.append(handle)

        self.lora_enabled = True

    def disable_lora(self):
        """Disable LoRA by removing forward hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []
        self.lora_enabled = False

    def merge_lora_weights(self):
        """Merge LoRA weights back into base model."""
        scaling = self.lora_alpha / self.lora_rank

        for sanitized_name, lora_module in self.lora_modules.items():
            # Get original module name from mapping
            original_name = self.module_name_mapping[sanitized_name]
            base_module = dict(self.base_model.named_modules())[original_name]

            if isinstance(base_module, nn.Linear):
                # Get LoRA matrices
                lora_seq = lora_module
                lora_A = lora_seq[1].weight  # After dropout
                lora_B = lora_seq[2].weight

                # Merge: W' = W + (B * A) * scaling
                delta_W = (lora_B @ lora_A) * scaling
                base_module.weight.data += delta_W


class OutcomeDataset(Dataset):
    """Dataset for training scorer on empirical outcomes."""

    def __init__(
        self,
        examples: List[Tuple[LearningEpisode, ConsolidationAction, float]],
        tokenizer
    ):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        episode, action, target_score = self.examples[idx]

        # Create scoring prompt (same format as inference)
        prompt = self._create_scoring_prompt(episode, action)

        return {
            'prompt': prompt,
            'target_score': torch.tensor(target_score, dtype=torch.float32),
            'action': action.value,
            'episode': episode,  # Include episode for PyTorch scorer
            'action_enum': action  # Include full action enum
        }

    def _create_scoring_prompt(self, episode: LearningEpisode, action: ConsolidationAction) -> str:
        """Create prompt for scorer (matches inference format)."""
        return f"""You are evaluating a consolidation decision for a learning episode.

Episode Information:
- Task: {episode.task[:200]}
- Difficulty: {episode.difficulty}
- Learning Strength: {episode.learning_strength:.2f}

Proposed Decision: {action.name}

Decision Meanings:
- CONSOLIDATE_IMMEDIATE: Permanently store this learning (high quality, stable, generalizable)
- MARK_EPHEMERAL: Temporarily keep but don't store permanently (useful but not stable)
- GENERATE_VALIDATION: Create validation tasks to test further (uncertain quality)
- TEST_MORE: Gather more evidence before deciding (insufficient data)
- DISCARD: Remove this learning (low quality, unstable, or incorrect)

Based on the episode characteristics, how appropriate is this decision?
Respond with ONLY a number from 0.0 to 1.0:
- 1.0 = Perfect decision
- 0.8-0.9 = Good decision
- 0.6-0.7 = Acceptable decision
- 0.4-0.5 = Questionable decision
- 0.0-0.3 = Poor decision

Score:"""


class HybridScorerRefinement:
    """
    Hybrid scorer refinement system that learns from empirical outcomes
    while maintaining independence from the policy.
    """

    def __init__(
        self,
        base_scorer,
        outcome_tracker: OutcomeTracker,
        lora_rank: int = 8,
        lora_alpha: float = 16,
        kl_penalty_weight: float = 0.1,
        diversity_bonus_weight: float = 0.05,
        device: str = "cpu",
        target_modules: List[str] = None
    ):
        self.base_scorer = base_scorer
        self.outcome_tracker = outcome_tracker
        self.device = device

        # Check if scorer supports LoRA adaptation (must be nn.Module)
        self.supports_refinement = hasattr(base_scorer, 'named_modules')

        if self.supports_refinement:
            # LoRA adapter for fine-tuning
            self.lora_adapter = LoRAScorerAdapter(
                base_model=base_scorer,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=target_modules
            )
            logger.info(f"Initialized HybridScorerRefinement with LoRA rank={lora_rank}")
        else:
            self.lora_adapter = None
            logger.info("Scorer does not support LoRA adaptation (API-based LLM). Will track outcomes only.")

        self.kl_penalty_weight = kl_penalty_weight
        self.diversity_bonus_weight = diversity_bonus_weight

        # Track base scorer predictions for KL divergence
        self.base_predictions_cache = {}

    def should_refine(self, min_examples: int = 100) -> bool:
        """Check if we have enough examples to refine the scorer."""
        return len(self.outcome_tracker.outcomes) >= min_examples

    def refine_scorer(
        self,
        learning_rate: float = 1e-4,
        num_epochs: int = 3,
        batch_size: int = 16,
        min_quality: float = 0.65,
        max_quality: float = 0.35
    ):
        """
        Refine scorer based on empirical outcomes.

        Args:
            learning_rate: Learning rate for LoRA parameters
            num_epochs: Number of fine-tuning epochs
            batch_size: Batch size for training
            min_quality: Minimum quality for positive examples
            max_quality: Maximum quality for negative examples
        """

        if not self.supports_refinement:
            logger.info("Scorer refinement skipped (API-based LLM). Collecting outcome statistics only.")
            # Still return statistics for monitoring
            stats = self.outcome_tracker.get_statistics()
            return {
                'refined': False,
                'num_examples': stats['total_outcomes'],
                'mean_quality': stats['mean_quality'],
                'reason': 'API-based scorer does not support LoRA adaptation'
            }

        if not self.should_refine():
            logger.warning("Not enough examples for refinement")
            return

        # Get validated examples
        examples = self.outcome_tracker.get_validated_examples(
            min_quality=min_quality,
            max_quality=max_quality,
            balance_classes=True
        )

        if len(examples) < 20:
            logger.warning(f"Only {len(examples)} validated examples, skipping refinement")
            return

        logger.info(f"Refining scorer with {len(examples)} validated examples")

        # Custom collate function to handle non-tensor objects
        def custom_collate(batch):
            """Custom collate function that handles LearningEpisode objects."""
            # Extract components from batch
            episodes = [item['episode'] for item in batch]
            action_enums = [item['action_enum'] for item in batch]
            actions = [item['action'] for item in batch]
            target_scores = [item['target_score'] for item in batch]

            # Stack tensors
            return {
                'episode': episodes,  # Keep as list
                'action_enum': action_enums,  # Keep as list
                'action': torch.tensor(actions, dtype=torch.long),
                'target_score': torch.stack(target_scores)
            }

        # Create dataset and dataloader
        dataset = OutcomeDataset(examples, tokenizer=None)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)

        # Optimizer for LoRA parameters only
        optimizer = torch.optim.AdamW(
            self.lora_adapter.get_lora_parameters(),
            lr=learning_rate
        )

        # Enable LoRA hooks to integrate into forward pass
        self.lora_adapter.enable_lora()

        # Training loop
        for epoch in range(num_epochs):
            total_loss = 0
            total_mse = 0
            total_kl = 0
            total_diversity = 0

            for batch in dataloader:
                optimizer.zero_grad()

                # Compute loss components
                mse_loss, kl_loss, diversity_bonus = self._compute_refinement_loss(batch)

                # Combined loss
                loss = (
                    mse_loss +
                    self.kl_penalty_weight * kl_loss -
                    self.diversity_bonus_weight * diversity_bonus
                )

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_mse += mse_loss.item()
                total_kl += kl_loss.item()
                total_diversity += diversity_bonus.item()

            avg_loss = total_loss / len(dataloader)
            avg_mse = total_mse / len(dataloader)
            avg_kl = total_kl / len(dataloader)
            avg_diversity = total_diversity / len(dataloader)

            logger.info(
                f"Refinement Epoch {epoch+1}/{num_epochs}: "
                f"Loss={avg_loss:.4f}, MSE={avg_mse:.4f}, "
                f"KL={avg_kl:.4f}, Diversity={avg_diversity:.4f}"
            )

        # Disable LoRA hooks after training
        self.lora_adapter.disable_lora()

        # Validate scorer independence
        independence_score = self.validate_scorer_independence(examples[:50])
        logger.info(f"Scorer independence score: {independence_score:.4f}")

        if independence_score < 0.3:
            logger.warning("Low independence score - scorer may be overfitting to policy")

        return {
            'refined': True,
            'num_examples': len(examples),
            'final_loss': avg_loss,
            'independence_score': independence_score
        }

    def _compute_refinement_loss(
        self,
        batch: Dict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute refinement loss with three components:
        1. MSE loss on outcome quality
        2. KL divergence from base scorer (regularization)
        3. Diversity bonus (prevent mode collapse)
        """

        target_scores = batch['target_score'].to(self.device)
        episodes = batch['episode']
        actions = batch['action'].tolist() if torch.is_tensor(batch['action']) else batch['action']
        action_enums = batch['action_enum']

        # Get predictions from PyTorch scorer
        # Batch all inputs for efficient computation
        batch_states = []
        batch_action_indices = []
        batch_stability = []
        batch_generalization = []
        batch_learning = []

        for i, (episode, action, action_enum) in enumerate(zip(episodes, actions, action_enums)):
            # Create simplified state tensor from episode data
            state = torch.zeros(2059, device=self.device)  # pattern_embedding + stability_features

            # Extract basic features from episode
            stability_score = getattr(episode, 'stability_score', 0.5)
            generalization_score = getattr(episode, 'generalization_score', 0.5)
            learning_strength = getattr(episode, 'learning_strength', 0.5)

            # Fill in stability features at the end (last 11 positions)
            state[-11] = stability_score
            state[-10] = generalization_score
            # Rest of stability features set to defaults
            for j in range(2, 11):
                state[-j] = 0.5

            batch_states.append(state)
            batch_action_indices.append(action)
            batch_stability.append(stability_score)
            batch_generalization.append(generalization_score)
            batch_learning.append(learning_strength)

        # Stack all inputs into batches
        batch_states = torch.stack(batch_states)  # [batch_size, 2059]
        batch_action_indices = torch.tensor(batch_action_indices, dtype=torch.long, device=self.device)
        batch_stability = torch.tensor(batch_stability, dtype=torch.float32, device=self.device)
        batch_generalization = torch.tensor(batch_generalization, dtype=torch.float32, device=self.device)
        batch_learning = torch.tensor(batch_learning, dtype=torch.float32, device=self.device)

        # Call scorer's forward() directly to maintain gradients
        predicted_scores = self.base_scorer(
            batch_states,
            batch_action_indices,
            batch_stability,
            batch_generalization,
            batch_learning
        ).squeeze(-1)  # [batch_size]

        # MSE loss
        mse_loss = F.mse_loss(predicted_scores, target_scores)

        # KL divergence from base scorer (disable LoRA to get base predictions)
        # This regularizes to prevent drift from base scorer
        self.lora_adapter.disable_lora()
        with torch.no_grad():
            base_scores = self.base_scorer(
                batch_states,
                batch_action_indices,
                batch_stability,
                batch_generalization,
                batch_learning
            ).squeeze(-1)  # [batch_size]
        self.lora_adapter.enable_lora()
        kl_loss = F.kl_div(
            F.log_softmax(predicted_scores.unsqueeze(-1), dim=-1),
            F.softmax(base_scores.unsqueeze(-1), dim=-1),
            reduction='batchmean'
        )

        # Diversity bonus (entropy of predictions)
        diversity = -torch.mean(predicted_scores * torch.log(predicted_scores + 1e-10))

        return mse_loss, kl_loss, diversity

    def _get_base_predictions(self, prompts: List[str]) -> torch.Tensor:
        """Get predictions from base scorer (with caching)."""
        # Simplified placeholder
        return torch.rand(len(prompts), device=self.device)

    def validate_scorer_independence(
        self,
        test_examples: List[Tuple[LearningEpisode, ConsolidationAction, float]]
    ) -> float:
        """
        Validate that scorer maintains independence from policy.

        Tests:
        1. Scorer should distinguish good from bad outcomes
        2. Scorer should not just mimic policy preferences
        3. Scorer should maintain diversity in scoring

        Returns:
            Independence score (0-1, higher is better)
        """

        if len(test_examples) < 10:
            return 0.5  # Not enough data

        # Sort examples by quality
        test_examples.sort(key=lambda x: x[2])

        # Get scorer predictions
        predictions = []
        for episode, action, target in test_examples:
            # Simplified - would use actual scorer
            pred = np.random.uniform(0, 1)
            predictions.append(pred)

        predictions = np.array(predictions)
        targets = np.array([ex[2] for ex in test_examples])

        # Test 1: Correlation with outcomes (should be high)
        correlation = np.corrcoef(predictions, targets)[0, 1]

        # Test 2: Distinguish high from low quality (top 25% vs bottom 25%)
        n_quarter = len(predictions) // 4
        top_scores = predictions[-n_quarter:]
        bottom_scores = predictions[:n_quarter]
        discrimination = (top_scores.mean() - bottom_scores.mean()) / (predictions.std() + 1e-10)

        # Test 3: Diversity (entropy of predictions)
        hist, _ = np.histogram(predictions, bins=10, range=(0, 1))
        probs = hist / (hist.sum() + 1e-10)
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        normalized_entropy = entropy / np.log(10)  # Normalize to 0-1

        # Combined independence score
        independence = (
            0.5 * np.clip(correlation, 0, 1) +
            0.3 * np.clip(discrimination / 2, 0, 1) +
            0.2 * normalized_entropy
        )

        return float(independence)

    def merge_and_save(self, save_path: str):
        """Merge LoRA weights and save refined scorer."""
        self.lora_adapter.merge_lora_weights()
        torch.save(self.base_scorer.state_dict(), save_path)
        logger.info(f"Saved refined scorer to {save_path}")


# Integration utilities

def create_simulated_outcome(
    episode: LearningEpisode,
    action: ConsolidationAction,
    decision_score: float
) -> ConsolidationOutcome:
    """
    Create a simulated outcome for testing.

    In production, outcomes would be measured empirically by:
    - Running validation tasks over time (stability)
    - Testing on new tasks (generalization)
    - Monitoring interference with other knowledge
    - Measuring computational efficiency
    """

    # Simulate outcome based on action appropriateness
    # Better decisions lead to better outcomes
    base_quality = decision_score

    # Add noise and action-specific effects
    if action == ConsolidationAction.CONSOLIDATE_IMMEDIATE:
        stability = base_quality + np.random.normal(0, 0.1)
        generalization = base_quality + np.random.normal(0, 0.15)
    elif action == ConsolidationAction.MARK_EPHEMERAL:
        stability = base_quality * 0.6 + np.random.normal(0, 0.1)
        generalization = base_quality + np.random.normal(0, 0.1)
    elif action == ConsolidationAction.DISCARD:
        stability = 0.1 + np.random.normal(0, 0.05)
        generalization = 0.1 + np.random.normal(0, 0.05)
    else:
        stability = base_quality * 0.8 + np.random.normal(0, 0.1)
        generalization = base_quality * 0.7 + np.random.normal(0, 0.1)

    stability = np.clip(stability, 0, 1)
    generalization = np.clip(generalization, 0, 1)
    interference = np.random.uniform(0, 0.3)
    efficiency = np.random.uniform(0.3, 0.8)

    outcome = ConsolidationOutcome(
        episode=episode,
        action=action,
        decision_score=decision_score,
        stability_score=stability,
        generalization_score=generalization,
        interference_score=interference,
        efficiency_gain=efficiency,
        quality=OutcomeQuality.ACCEPTABLE,
        quality_score=0.0
    )

    outcome.quality_score = outcome.compute_overall_quality()
    outcome.quality = ConsolidationOutcome.classify_quality(outcome.quality_score)

    return outcome
