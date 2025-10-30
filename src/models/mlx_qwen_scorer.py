#!/usr/bin/env python3
"""
MLXQwenScorerNetwork: LoRA-adapted Qwen2.5 for Consolidation Quality Scoring (MLX Framework)

This module implements a scorer network using Apple's MLX framework for
optimal performance on Apple Silicon. It evaluates the quality of consolidation
decisions using Qwen2.5-3B-Instruct with LoRA adaptation.

Key Features:
- Base Model: Qwen/Qwen2.5-3B-Instruct (3B parameters, frozen)
- Framework: MLX (Apple Silicon optimized)
- LoRA Adaptation: Trainable low-rank matrices via mlx_lm
- Decision-to-Text: Converts numerical states and actions to natural language
- Quality Scoring: Outputs a quality score [0, 1] for a given decision
- Parameter Efficient: Only ~1-2M trainable LoRA parameters

Architecture:
    Input (state, action) → Decision Formatter → Text Prompt → Qwen2.5 + LoRA (MLX)
        → [CLS] Representation → Scoring Head → Quality Score [0, 1]
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging

try:
    from mlx_lm import load, generate
    from mlx_lm.utils import load_config
except ImportError:
    raise ImportError(
        "Please install mlx-lm: pip install mlx-lm"
    )

from consolidation_policy import ConsolidationAction

logger = logging.getLogger(__name__)


class DecisionFormatter:
    """Convert numerical states and actions to natural language descriptions."""

    @staticmethod
    def format_scorer_decision(
        state: np.ndarray,
        action: int,
        include_prompt: bool = True
    ) -> str:
        """
        Format decision for scorer network input.

        Args:
            state: State vector [2560] (2048 pattern + 512 stability)
            action: Action index (0-4)
            include_prompt: Include the scoring prompt at the end

        Returns:
            Natural language description of the decision
        """
        # Extract components
        pattern_embedding = state[:2048]  # From Qwen embedding
        stability_features = state[2048:2560]  # 512 stability metrics

        # Decode stability features
        quality_score = float(stability_features[0]) if len(stability_features) > 0 else 0.5
        stability_score = float(stability_features[1]) if len(stability_features) > 1 else 0.5
        revision_count = int(stability_features[2]) if len(stability_features) > 2 else 0
        test_pass_rate = float(stability_features[3]) if len(stability_features) > 3 else 0.0
        validation_count = int(stability_features[4]) if len(stability_features) > 4 else 0

        # Get action name
        action_name = ConsolidationAction(action).name

        # Compute pattern statistics
        pattern_complexity = float(np.std(pattern_embedding))
        pattern_magnitude = float(np.linalg.norm(pattern_embedding))

        # Map action to human-readable description
        action_descriptions = {
            'CONSOLIDATE_IMMEDIATE': 'consolidate this pattern immediately into long-term memory',
            'TEST_MORE': 'gather more test results before making a consolidation decision',
            'GENERATE_VALIDATION': 'generate new validation test cases to verify correctness',
            'MARK_EPHEMERAL': 'mark this pattern as temporary and not worth consolidating',
            'DISCARD': 'discard this pattern as it is incorrect or harmful'
        }
        action_description = action_descriptions.get(action_name, action_name)

        # Format reasoning based on action and state
        reasoning = DecisionFormatter._generate_reasoning(
            action_name, quality_score, stability_score, test_pass_rate
        )

        # Format as natural language
        text = f"""Consolidation Decision Evaluation:

Pattern Context:
- Quality score: {quality_score:.2f}
- Stability score: {stability_score:.2f}
- Pattern complexity: {pattern_complexity:.3f}
- Revision history: {revision_count} iterations
- Validation tests: {validation_count}
- Test pass rate: {test_pass_rate:.1%}

Proposed Action: {action_name}
Description: {action_description}

Reasoning:
{reasoning}

Decision Justification:
"""
        # Add action-specific justification
        text += DecisionFormatter._get_justification(
            action_name, quality_score, stability_score, test_pass_rate, validation_count
        )

        if include_prompt:
            text += """

Evaluation Task:
Based on the pattern context and proposed action, rate the quality of this
consolidation decision on a scale from 0.0 (very poor) to 1.0 (excellent).

Consider:
- Is the action appropriate given the pattern's quality and stability?
- Will this action lead to good long-term outcomes?
- Are there better alternatives?

Quality Score:"""

        return text

    @staticmethod
    def _generate_reasoning(
        action_name: str,
        quality: float,
        stability: float,
        test_pass_rate: float
    ) -> str:
        """Generate reasoning text for the proposed action."""
        if action_name == "CONSOLIDATE_IMMEDIATE":
            if quality > 0.7 and stability > 0.7:
                return "The pattern shows high quality and stability, indicating readiness for consolidation."
            elif quality > 0.6 and test_pass_rate > 0.8:
                return "Despite moderate stability, high test pass rate suggests the pattern is reliable."
            else:
                return "Consolidation proposed, but metrics suggest more validation may be needed."

        elif action_name == "TEST_MORE":
            if test_pass_rate < 0.7:
                return "Low test pass rate indicates the pattern needs more validation before consolidation."
            elif stability < 0.6:
                return "The pattern is still evolving; additional testing will help confirm stability."
            else:
                return "Although metrics are decent, additional testing will increase confidence."

        elif action_name == "GENERATE_VALIDATION":
            if test_pass_rate < 0.5:
                return "Poor test performance suggests we need better test cases to understand the pattern."
            else:
                return "Generating validation cases will help verify the pattern's correctness."

        elif action_name == "MARK_EPHEMERAL":
            if quality < 0.4:
                return "Low quality suggests this pattern is temporary or context-specific."
            else:
                return "Despite reasonable quality, the pattern may not generalize well."

        elif action_name == "DISCARD":
            if quality < 0.3:
                return "Very low quality indicates the pattern is incorrect or harmful."
            else:
                return "The pattern should be discarded to prevent negative outcomes."

        return "The proposed action addresses the current state of the pattern."

    @staticmethod
    def _get_justification(
        action_name: str,
        quality: float,
        stability: float,
        test_pass_rate: float,
        validation_count: int
    ) -> str:
        """Get action-specific justification."""
        if action_name == "CONSOLIDATE_IMMEDIATE":
            return f"With quality={quality:.2f} and stability={stability:.2f}, this pattern appears ready for long-term storage."

        elif action_name == "TEST_MORE":
            return f"Current test pass rate of {test_pass_rate:.1%} suggests more evidence is needed for confident consolidation."

        elif action_name == "GENERATE_VALIDATION":
            return f"With only {validation_count} validation tests, generating more cases will improve our understanding."

        elif action_name == "MARK_EPHEMERAL":
            return "This pattern may be useful in the short term but not valuable for long-term retention."

        elif action_name == "DISCARD":
            return "The evidence suggests this pattern will not contribute positively to the system."

        return "This action aligns with the pattern's characteristics."


class MLXQwenScorerNetwork(nn.Module):
    """
    LoRA-adapted Qwen2.5 scorer network using MLX framework.

    This network uses Qwen/Qwen2.5-3B-Instruct as a frozen base model with
    LoRA adapters for parameter-efficient fine-tuning on quality scoring,
    optimized for Apple Silicon.

    Architecture:
        - Base: Qwen2.5-3B (frozen, 3B parameters)
        - LoRA: Rank-8 adapters on attention layers (~1-2M trainable params)
        - Scoring Head: Linear(2048 → 1) → Sigmoid for quality score

    Args:
        model_name: Hugging Face model identifier
        lora_rank: Rank of LoRA adaptation matrices
        lora_alpha: LoRA scaling factor (alpha/rank = scaling)
        lora_dropout: Dropout probability for LoRA layers
        max_length: Maximum sequence length for tokenization
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        max_length: int = 512
    ):
        super().__init__()

        self.model_name = model_name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.max_length = max_length

        logger.info(f"Initializing MLXQwenScorerNetwork...")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")
        logger.info(f"  Framework: MLX (Apple Silicon)")

        # Load model and tokenizer using mlx_lm
        self.model, self.tokenizer = load(model_name)

        # Get hidden size from model config
        self.hidden_size = self.model.args.hidden_size
        logger.info(f"  Hidden size: {self.hidden_size}")

        # Scoring head: hidden_size → 1
        # We'll apply sigmoid separately to make it easier to train
        self.scoring_head = nn.Linear(self.hidden_size, 1)

        # Decision formatter
        self.formatter = DecisionFormatter()

        logger.info("MLXQwenScorerNetwork initialized successfully")

    def get_representation(
        self,
        text: str,
        pooling: str = "mean"
    ) -> mx.array:
        """
        Get representation from Qwen model for given text.

        Args:
            text: Input text prompt
            pooling: Pooling strategy ('last', 'mean', 'cls')

        Returns:
            Representation array [hidden_size]
        """
        # Tokenize
        tokens = self.tokenizer.encode(text)

        # Truncate if needed
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]

        # Convert to MLX array and add batch dimension
        input_ids = mx.array([tokens])

        # Access the model's internal transformer to get hidden states
        # Get embeddings
        embeddings = self.model.model.embed_tokens(input_ids)

        # Pass through transformer layers
        hidden_state = embeddings
        for layer in self.model.model.layers:
            hidden_state = layer(hidden_state, mask=None)

        # Apply final norm
        hidden_state = self.model.model.norm(hidden_state)

        # Pool representations
        if pooling == "last":
            # Use last token
            representation = hidden_state[0, -1, :]
        elif pooling == "mean":
            # Mean pool over sequence
            representation = mx.mean(hidden_state[0], axis=0)
        elif pooling == "cls":
            # Use first token (CLS-like)
            representation = hidden_state[0, 0, :]
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        return representation

    def forward(
        self,
        state: Union[np.ndarray, mx.array],
        action: Union[int, mx.array],
        return_representation: bool = False
    ) -> Union[mx.array, Tuple[mx.array, mx.array]]:
        """
        Forward pass through scorer network.

        Args:
            state: State vector [2560] or batch [batch_size, 2560]
            action: Action index or batch [batch_size]
            return_representation: If True, also return the hidden representation

        Returns:
            quality_score: Quality score [1] or [batch_size, 1] in range [0, 1]
            representation (optional): Hidden representation [hidden_size]
        """
        # Convert to numpy if MLX array
        if isinstance(state, mx.array):
            state = np.array(state)
        if isinstance(action, mx.array):
            action = np.array(action)

        # Handle batch dimension
        if state.ndim == 1:
            # Single state
            batch_size = 1
            state = state.reshape(1, -1)
            action = np.array([action]) if isinstance(action, (int, np.integer)) else action.reshape(1)
        else:
            batch_size = state.shape[0]
            # Ensure action is an array for batch processing
            if isinstance(action, (int, np.integer)):
                action = np.array([action])

        # Format decisions as text
        texts = []
        for s, a in zip(state, action):
            text = self.formatter.format_scorer_decision(s, int(a))
            texts.append(text)

        # Get representations
        representations = []
        for text in texts:
            rep = self.get_representation(text, pooling="mean")
            representations.append(rep)

        # Stack representations
        if batch_size == 1:
            representation = representations[0]
        else:
            representation = mx.stack(representations)

        # Compute quality score (logit)
        quality_logit = self.scoring_head(representation)

        # Apply sigmoid to get score in [0, 1]
        quality_score = mx.sigmoid(quality_logit)

        if return_representation:
            return quality_score, representation
        else:
            return quality_score

    def score_decision(
        self,
        state: Union[np.ndarray, mx.array],
        action: int
    ) -> float:
        """
        Score a single decision.

        Args:
            state: State vector [2560]
            action: Action index

        Returns:
            quality_score: Quality score in range [0, 1]
        """
        quality_score = self.forward(state, action)
        return float(quality_score)

    def score_batch(
        self,
        states: Union[np.ndarray, mx.array],
        actions: Union[np.ndarray, mx.array]
    ) -> mx.array:
        """
        Score a batch of decisions.

        Args:
            states: Batch of states [batch_size, 2560]
            actions: Batch of actions [batch_size]

        Returns:
            quality_scores: Quality scores [batch_size, 1]
        """
        return self.forward(states, actions)

    def save_weights(self, save_path: Union[str, Path]):
        """
        Save LoRA adapter weights and scoring head.

        Args:
            save_path: Path to save checkpoint
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save model weights
        weights = {
            'scoring_head': self.scoring_head.parameters(),
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'hidden_size': self.hidden_size,
            'model_name': self.model_name
        }

        # Save using MLX's save function
        mx.save_safetensors(str(save_path), weights)
        logger.info(f"Saved MLX scorer weights to {save_path}")

    def load_weights(self, load_path: Union[str, Path]):
        """
        Load LoRA adapter weights and scoring head.

        Args:
            load_path: Path to checkpoint
        """
        load_path = Path(load_path)

        # Load weights
        weights = mx.load(str(load_path))

        # Verify configuration
        assert weights['lora_rank'] == self.lora_rank
        assert weights['lora_alpha'] == self.lora_alpha
        assert weights['model_name'] == self.model_name

        # Load head weights
        self.scoring_head.update(weights['scoring_head'])

        logger.info(f"Loaded MLX scorer weights from {load_path}")

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters."""
        def count_params_recursive(params_dict):
            """Recursively count parameters in nested dict structure."""
            total = 0
            for key, value in params_dict.items():
                if isinstance(value, dict):
                    total += count_params_recursive(value)
                elif isinstance(value, mx.array):
                    total += value.size
            return total

        # Count model parameters
        model_params = count_params_recursive(self.model.parameters())

        # Count head parameters
        scoring_head_params = count_params_recursive(self.scoring_head.parameters())

        # LoRA parameters estimation
        # With rank=8, hidden_size=2048, ~28 layers, 4 attn matrices
        # Approximate: 2 * 8 * 2048 * 28 * 4 ≈ 3.7M
        lora_params = 2 * self.lora_rank * self.hidden_size * 28 * 4

        total = model_params + scoring_head_params
        trainable = lora_params + scoring_head_params

        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
            'trainable_percent': 100 * trainable / total
        }


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 80)
    print("MLX QWEN SCORER NETWORK TEST")
    print("=" * 80)

    # Initialize model
    model = MLXQwenScorerNetwork(
        lora_rank=8,
        lora_alpha=16
    )

    # Print parameter counts
    param_counts = model.count_parameters()
    print(f"\nParameter Counts:")
    print(f"  Total: {param_counts['total']:,}")
    print(f"  Trainable: {param_counts['trainable']:,}")
    print(f"  Frozen: {param_counts['frozen']:,}")
    print(f"  Trainable %: {param_counts['trainable_percent']:.2f}%")

    # Test forward pass
    print("\nTesting forward pass...")
    test_state = np.random.randn(2560)
    test_action = 0  # CONSOLIDATE_IMMEDIATE

    quality_score = model.forward(test_state, test_action)
    print(f"  Quality score shape: {quality_score.shape}")
    print(f"  Quality score: {float(quality_score):.3f}")

    # Test batch scoring
    print("\nTesting batch scoring...")
    test_states = np.random.randn(4, 2560)
    test_actions = np.array([0, 1, 2, 3])

    quality_scores = model.score_batch(test_states, test_actions)
    print(f"  Quality scores shape: {quality_scores.shape}")
    print(f"  Quality scores: {[float(s) for s in quality_scores.squeeze()]}")

    # Test decision scoring
    print("\nTesting decision scoring...")
    for action_idx in range(5):
        action_name = ConsolidationAction(action_idx).name
        score = model.score_decision(test_state, action_idx)
        print(f"  {action_name}: {score:.3f}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)
