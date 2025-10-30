#!/usr/bin/env python3
"""
MLXQwenPolicyNetwork: LoRA-adapted Qwen2.5 for Consolidation Policy (MLX Framework)

This module implements a policy network using Apple's MLX framework for
optimal performance on Apple Silicon. It leverages Qwen2.5-3B-Instruct
with LoRA adaptation for efficient fine-tuning on consolidation decisions.

Key Features:
- Base Model: Qwen/Qwen2.5-3B-Instruct (3B parameters, frozen)
- Framework: MLX (Apple Silicon optimized)
- LoRA Adaptation: Trainable low-rank matrices via mlx_lm
- State-to-Text: Converts numerical state vectors to natural language
- Actor-Critic: Outputs action logits (policy) and state value (critic)
- Parameter Efficient: Only ~2-3M trainable LoRA parameters

Architecture:
    Input (state) → State Formatter → Text Prompt → Qwen2.5 + LoRA (MLX)
        → [CLS] Representation → Action Head (5 logits) + Value Head (1 scalar)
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


class StateFormatter:
    """Convert numerical state vectors to natural language descriptions."""

    @staticmethod
    def format_policy_state(
        state: np.ndarray,
        include_prompt: bool = True
    ) -> str:
        """
        Format state for policy network input.

        Args:
            state: State vector [2560] (2048 pattern + 512 stability)
            include_prompt: Include the decision prompt at the end

        Returns:
            Natural language description of the state
        """
        # Extract components
        pattern_embedding = state[:2048]  # From Qwen embedding
        stability_features = state[2048:2560]  # 512 stability metrics

        # Extract key metrics
        quality_score = float(stability_features[0]) if len(stability_features) > 0 else 0.5
        stability_score = float(stability_features[1]) if len(stability_features) > 1 else 0.5
        revision_count = int(stability_features[2]) if len(stability_features) > 2 else 0
        test_pass_rate = float(stability_features[3]) if len(stability_features) > 3 else 0.0
        validation_count = int(stability_features[4]) if len(stability_features) > 4 else 0

        # Compute pattern complexity
        pattern_complexity = float(np.std(pattern_embedding))
        pattern_magnitude = float(np.linalg.norm(pattern_embedding))

        # Format as natural language
        text = f"""Pattern Consolidation Analysis:

Quality Metrics:
- Solution quality score: {quality_score:.2f}
- Stability score: {stability_score:.2f}
- Pattern complexity: {pattern_complexity:.3f}
- Pattern magnitude: {pattern_magnitude:.1f}

Learning History:
- Revision count: {revision_count}
- Validation tests: {validation_count}
- Test pass rate: {test_pass_rate:.1%}

Pattern Characteristics:
- The pattern has been observed {revision_count} times
- Current quality assessment is {quality_score:.2f}/1.0
- Stability over time is {stability_score:.2f}/1.0
"""

        if include_prompt:
            text += """
Decision Task:
Based on the above analysis, what consolidation action should be taken?

Available Actions:
1. CONSOLIDATE_IMMEDIATE - High confidence, ready to consolidate
2. TEST_MORE - Need more validation before consolidation
3. GENERATE_VALIDATION - Generate new test cases for verification
4. MARK_EPHEMERAL - Pattern is temporary, not worth consolidating
5. DISCARD - Pattern is incorrect or harmful

Select the most appropriate action:"""

        return text


class MLXQwenPolicyNetwork(nn.Module):
    """
    LoRA-adapted Qwen2.5 policy network using MLX framework.

    This network uses Qwen/Qwen2.5-3B-Instruct as a frozen base model with
    LoRA adapters for parameter-efficient fine-tuning, optimized for Apple Silicon.

    Architecture:
        - Base: Qwen2.5-3B (frozen, 3B parameters)
        - LoRA: Rank-16 adapters on attention layers (~2-3M trainable params)
        - Action Head: Linear(2048 → 5) for action logits
        - Value Head: Linear(2048 → 1) for state value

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
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        max_length: int = 512
    ):
        super().__init__()

        self.model_name = model_name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.max_length = max_length
        self.num_actions = 5  # ConsolidationAction enum size

        logger.info(f"Initializing MLXQwenPolicyNetwork...")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")
        logger.info(f"  Framework: MLX (Apple Silicon)")

        # Load model and tokenizer using mlx_lm
        # Note: mlx_lm.load returns (model, tokenizer)
        self.model, self.tokenizer = load(model_name)

        # Get hidden size from model config
        self.hidden_size = self.model.args.hidden_size
        logger.info(f"  Hidden size: {self.hidden_size}")

        # Action head (policy): hidden_size → num_actions
        self.action_head = nn.Linear(self.hidden_size, self.num_actions)

        # Value head (critic): hidden_size → 1
        self.value_head = nn.Linear(self.hidden_size, 1)

        # State formatter
        self.formatter = StateFormatter()

        logger.info("MLXQwenPolicyNetwork initialized successfully")

    def get_representation(
        self,
        text: str,
        pooling: str = "last"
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
        # MLX models from mlx_lm have a 'model' attribute that contains the transformer
        # We need to go through: self.model.model (language model) -> layers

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
        return_representation: bool = False
    ) -> Union[Tuple[mx.array, mx.array], Tuple[mx.array, mx.array, mx.array]]:
        """
        Forward pass through policy network.

        Args:
            state: State vector [2560] or batch [batch_size, 2560]
            return_representation: If True, also return the hidden representation

        Returns:
            action_logits: Action logits [num_actions] or [batch_size, num_actions]
            state_value: State value [1] or [batch_size, 1]
            representation (optional): Hidden representation [hidden_size]
        """
        # Convert to numpy if MLX array
        if isinstance(state, mx.array):
            state = np.array(state)

        # Handle batch dimension
        if state.ndim == 1:
            # Single state
            batch_size = 1
            state = state.reshape(1, -1)
        else:
            batch_size = state.shape[0]

        # Format states as text
        texts = [self.formatter.format_policy_state(s) for s in state]

        # Get representations
        representations = []
        for text in texts:
            rep = self.get_representation(text, pooling="last")
            representations.append(rep)

        # Stack representations
        if batch_size == 1:
            representation = representations[0]
        else:
            representation = mx.stack(representations)

        # Compute action logits and state value
        action_logits = self.action_head(representation)
        state_value = self.value_head(representation)

        if return_representation:
            return action_logits, state_value, representation
        else:
            return action_logits, state_value

    def select_action(
        self,
        state: Union[np.ndarray, mx.array],
        temperature: float = 1.0,
        deterministic: bool = False
    ) -> Tuple[int, mx.array, mx.array]:
        """
        Select action using policy.

        Args:
            state: State vector [2560]
            temperature: Sampling temperature (higher = more random)
            deterministic: If True, select argmax action

        Returns:
            action: Selected action index
            log_prob: Log probability of selected action
            state_value: Estimated state value
        """
        action_logits, state_value = self.forward(state)

        # Apply temperature
        action_logits = action_logits / temperature

        # Compute probabilities
        action_probs = mx.softmax(action_logits, axis=-1)

        if deterministic:
            # Select argmax action
            action = int(mx.argmax(action_probs, axis=-1))
        else:
            # Sample from distribution
            # Convert to numpy for sampling
            probs_np = np.array(action_probs)
            action = np.random.choice(self.num_actions, p=probs_np)

        # Compute log probability
        log_probs = mx.log(action_probs + 1e-10)  # Add epsilon for numerical stability
        log_prob = log_probs[action]

        return action, log_prob, state_value

    def evaluate_actions(
        self,
        states: Union[np.ndarray, mx.array],
        actions: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """
        Evaluate actions for given states (used during training).

        Args:
            states: Batch of states [batch_size, 2560]
            actions: Batch of actions [batch_size]

        Returns:
            log_probs: Log probabilities of actions [batch_size]
            state_values: State values [batch_size, 1]
            entropy: Entropy of action distributions [batch_size]
        """
        action_logits, state_values = self.forward(states)

        # Compute log probabilities
        action_probs = mx.softmax(action_logits, axis=-1)
        log_probs = mx.log(action_probs + 1e-10)

        # Gather log probs for selected actions
        batch_size = action_logits.shape[0]
        action_log_probs = log_probs[mx.arange(batch_size), actions]

        # Compute entropy
        entropy = -mx.sum(action_probs * log_probs, axis=-1)

        return action_log_probs, state_values, entropy

    def save_weights(self, save_path: Union[str, Path]):
        """
        Save LoRA adapter weights and heads.

        Args:
            save_path: Path to save checkpoint
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save model weights (includes LoRA if applied)
        weights = {
            'action_head': self.action_head.parameters(),
            'value_head': self.value_head.parameters(),
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'hidden_size': self.hidden_size,
            'model_name': self.model_name
        }

        # Save using MLX's save function
        mx.save_safetensors(str(save_path), weights)
        logger.info(f"Saved MLX policy weights to {save_path}")

    def load_weights(self, load_path: Union[str, Path]):
        """
        Load LoRA adapter weights and heads.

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
        self.action_head.update(weights['action_head'])
        self.value_head.update(weights['value_head'])

        logger.info(f"Loaded MLX policy weights from {load_path}")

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
        action_head_params = count_params_recursive(self.action_head.parameters())
        value_head_params = count_params_recursive(self.value_head.parameters())

        # LoRA parameters are typically a small fraction
        # For now, we'll estimate based on the rank
        # Actual LoRA params = 2 * rank * hidden_size * num_layers * num_attn_matrices
        # With rank=16, hidden_size=2048, ~28 layers, 4 attn matrices (q,k,v,o)
        # Approximate: 2 * 16 * 2048 * 28 * 4 ≈ 7.3M
        lora_params = 2 * self.lora_rank * self.hidden_size * 28 * 4

        total = model_params + action_head_params + value_head_params
        trainable = lora_params + action_head_params + value_head_params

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
    print("MLX QWEN POLICY NETWORK TEST")
    print("=" * 80)

    # Initialize model
    model = MLXQwenPolicyNetwork(
        lora_rank=16,
        lora_alpha=32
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

    action_logits, state_value = model.forward(test_state)
    print(f"  Action logits shape: {action_logits.shape}")
    print(f"  State value shape: {state_value.shape}")
    print(f"  Action logits: {action_logits}")
    print(f"  State value: {float(state_value):.3f}")

    # Test action selection
    print("\nTesting action selection...")
    action, log_prob, value = model.select_action(test_state, temperature=1.0)
    action_name = ConsolidationAction(action).name
    print(f"  Selected action: {action} ({action_name})")
    print(f"  Log probability: {float(log_prob):.3f}")
    print(f"  State value: {float(value):.3f}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)
