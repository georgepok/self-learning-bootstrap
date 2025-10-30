"""
Consolidation Policy - Stage 4 Implementation

GRPO-based policy for deciding when to consolidate learned patterns to model weights.
Optimizes meta-learning decisions using Group Relative Policy Optimization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import logging
import numpy as np
from dataclasses import dataclass
from enum import Enum

from pattern_extractor import ExtractedPattern
from stability_assessor import StabilityAssessment

logger = logging.getLogger(__name__)


class ConsolidationAction(Enum):
    """Available consolidation actions."""
    CONSOLIDATE_IMMEDIATE = 0  # Apply to weights now
    TEST_MORE = 1              # Gather more evidence
    GENERATE_VALIDATION = 2    # Create validation tasks
    MARK_EPHEMERAL = 3         # Keep in episodic memory only
    DISCARD = 4                # Pattern is not valuable


@dataclass
class ConsolidationDecision:
    """Decision output from consolidation policy."""
    action: ConsolidationAction
    confidence: float
    reasoning: str
    expected_reward: float


class ConsolidationPolicy(nn.Module):
    """
    Policy network for consolidation decisions.

    Uses combined state from pattern extraction and stability assessment
    to decide optimal action.
    """

    def __init__(
        self,
        state_dim: int = 2048 + 512,  # pattern embedding + stability features
        hidden_dim: int = 512,
        num_actions: int = 5,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()

        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Policy network (actor)
        policy_layers = []
        for _ in range(num_layers):
            policy_layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

        policy_layers.append(nn.Linear(hidden_dim, num_actions))

        self.policy_head = nn.Sequential(*policy_layers)

        # Value network (critic)
        value_layers = []
        for _ in range(num_layers):
            value_layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

        value_layers.extend([
            nn.Linear(hidden_dim, 1)
        ])

        self.value_head = nn.Sequential(*value_layers)

        # Old policy (for KL penalty)
        self.old_policy_logits = None

    def forward(
        self,
        state: torch.Tensor,
        return_value: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through policy and value networks.

        Args:
            state: State representation [batch, state_dim]
            return_value: Whether to compute value estimate

        Returns:
            Dictionary containing:
            - action_logits: Policy logits [batch, num_actions]
            - action_probs: Action probabilities [batch, num_actions]
            - value: State value estimate [batch, 1] (if return_value=True)
        """
        # Encode state
        encoded = self.state_encoder(state)

        # Policy network
        action_logits = self.policy_head(encoded)
        action_probs = F.softmax(action_logits, dim=-1)

        outputs = {
            'action_logits': action_logits,
            'action_probs': action_probs
        }

        # Value network
        if return_value:
            value = self.value_head(encoded)
            outputs['value'] = value

        return outputs

    def sample_action(
        self,
        state: torch.Tensor,
        temperature: float = 1.0
    ) -> Tuple[int, float]:
        """
        Sample action from policy.

        Args:
            state: State representation [1, state_dim]
            temperature: Sampling temperature

        Returns:
            action: Sampled action index
            log_prob: Log probability of action
        """
        with torch.no_grad():
            outputs = self.forward(state, return_value=False)
            action_logits = outputs['action_logits'] / temperature
            action_probs = F.softmax(action_logits, dim=-1)

            # Sample action
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)

        return action.item(), log_prob.item()

    def save_old_policy(self):
        """Save current policy for KL penalty computation."""
        self.old_policy_logits = self.policy_head[-1].weight.data.clone()

    def load_old_policy(self):
        """Restore old policy."""
        if self.old_policy_logits is not None:
            self.policy_head[-1].weight.data.copy_(self.old_policy_logits)


class GRPOTrainer:
    """
    Group Relative Policy Optimization trainer.

    Implements GRPO algorithm for training consolidation policy.
    """

    def __init__(
        self,
        policy: ConsolidationPolicy,
        config: Dict,
        device: str = "mps"
    ):
        self.policy = policy.to(device)
        self.config = config
        self.device = device

        # GRPO hyperparameters
        self.kl_penalty = config.get("stage4", {}).get("kl_penalty", 0.01)
        self.group_size = config.get("stage4", {}).get("group_size", 4)
        self.advantage_normalization = config.get("stage4", {}).get("advantage_normalization", True)

        # Optimizer
        lr = config.get("stage4", {}).get("learning_rate", 3e-5)
        self.optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

        # Training history
        self.train_history = []

    def prepare_state(
        self,
        pattern: ExtractedPattern,
        stability: StabilityAssessment
    ) -> torch.Tensor:
        """
        Prepare state representation from pattern and stability.

        Args:
            pattern: Extracted pattern
            stability: Stability assessment

        Returns:
            State tensor [1, state_dim]
        """
        # Pattern embedding (2048-dim)
        pattern_embed = torch.from_numpy(pattern.embedding)

        # Stability features (simplified to scalars)
        stability_features = torch.tensor([
            stability.stability_score,
            stability.generalization_estimate,
            stability.confidence,
            float(stability.stability_class.value) / 3.0,  # Normalize to [0, 1]
            len(stability.risk_factors) / 8.0,  # Risk density
            pattern.confidence,
            float(['rule', 'example', 'capability', 'correction'].index(pattern.pattern_type)) / 3.0
        ], dtype=torch.float32)

        # Pad stability features to match dimensions
        # We need 512 dims, currently have 7
        stability_padded = F.pad(stability_features, (0, 512 - 7))

        # Concatenate
        state = torch.cat([pattern_embed, stability_padded]).unsqueeze(0)

        return state.to(self.device)

    def compute_reward(
        self,
        action: ConsolidationAction,
        pattern: ExtractedPattern,
        stability: StabilityAssessment,
        downstream_performance: Optional[float] = None
    ) -> float:
        """
        Compute reward for consolidation action.

        Args:
            action: Action taken
            pattern: Pattern being considered
            stability: Stability assessment
            downstream_performance: Optional actual task performance after action

        Returns:
            Reward value
        """
        # Base reward from downstream performance
        if downstream_performance is not None:
            base_reward = downstream_performance
        else:
            # Simulate reward based on stability and action match
            if action == ConsolidationAction.CONSOLIDATE_IMMEDIATE:
                if stability.stability_score > 0.8:
                    base_reward = 1.0  # Good consolidation
                else:
                    base_reward = -0.5  # Premature consolidation
            elif action == ConsolidationAction.TEST_MORE:
                if 0.4 < stability.stability_score < 0.8:
                    base_reward = 0.5  # Good caution
                else:
                    base_reward = -0.2  # Unnecessary delay
            elif action == ConsolidationAction.DISCARD:
                if stability.stability_score < 0.4:
                    base_reward = 0.3  # Good filtering
                else:
                    base_reward = -0.8  # Discarded good pattern
            else:
                base_reward = 0.0

        # Reward shaping
        # Penalize high-risk consolidations
        risk_penalty = len(stability.risk_factors) * -0.1

        # Bonus for high-confidence decisions
        confidence_bonus = pattern.confidence * 0.2

        total_reward = base_reward + risk_penalty + confidence_bonus

        return total_reward

    def compute_group_advantages(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute group relative advantages (key GRPO component).

        Args:
            rewards: Rewards for group [group_size]
            values: Value estimates [group_size]

        Returns:
            Advantages [group_size]
        """
        # Group baseline is mean reward
        group_baseline = rewards.mean()

        # Relative advantages
        advantages = rewards - group_baseline

        # Normalize if configured
        if self.advantage_normalization and advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages

    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor
    ) -> Dict[str, float]:
        """
        Single GRPO training step.

        Args:
            states: Batch of states [batch, state_dim]
            actions: Actions taken [batch]
            rewards: Rewards received [batch]

        Returns:
            Loss dictionary
        """
        batch_size = states.shape[0]

        # Ensure batch size is multiple of group size
        assert batch_size % self.group_size == 0

        # Forward pass
        outputs = self.policy(states, return_value=True)
        action_logits = outputs['action_logits']
        values = outputs['value'].squeeze(-1)

        # Compute log probs
        action_probs = F.softmax(action_logits, dim=-1)
        log_probs = F.log_softmax(action_logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute advantages in groups
        num_groups = batch_size // self.group_size
        all_advantages = []

        for i in range(num_groups):
            start_idx = i * self.group_size
            end_idx = start_idx + self.group_size

            group_rewards = rewards[start_idx:end_idx]
            group_values = values[start_idx:end_idx]

            group_advantages = self.compute_group_advantages(
                group_rewards,
                group_values
            )

            all_advantages.append(group_advantages)

        advantages = torch.cat(all_advantages)

        # Policy loss (REINFORCE with advantages)
        policy_loss = -(action_log_probs * advantages.detach()).mean()

        # Value loss
        value_loss = F.mse_loss(values, rewards)

        # KL penalty (entropy regularization)
        entropy = -(action_probs * log_probs).sum(dim=-1).mean()
        kl_loss = -self.kl_penalty * entropy

        # Total loss
        total_loss = policy_loss + 0.5 * value_loss + kl_loss

        # Optimization step
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.item(),
            'mean_advantage': advantages.mean().item(),
            'mean_reward': rewards.mean().item()
        }

    def decide_consolidation(
        self,
        pattern: ExtractedPattern,
        stability: StabilityAssessment,
        temperature: float = 1.0
    ) -> ConsolidationDecision:
        """
        Make consolidation decision for a pattern.

        Args:
            pattern: Extracted pattern
            stability: Stability assessment
            temperature: Sampling temperature

        Returns:
            Consolidation decision
        """
        self.policy.eval()

        # Prepare state
        state = self.prepare_state(pattern, stability)

        # Sample action
        action_idx, log_prob = self.policy.sample_action(state, temperature)
        action = ConsolidationAction(action_idx)

        # Get value estimate
        with torch.no_grad():
            outputs = self.policy(state, return_value=True)
            expected_reward = outputs['value'].item()
            confidence = outputs['action_probs'][0, action_idx].item()

        # Generate reasoning
        reasoning = self._generate_reasoning(action, pattern, stability)

        return ConsolidationDecision(
            action=action,
            confidence=confidence,
            reasoning=reasoning,
            expected_reward=expected_reward
        )

    def _generate_reasoning(
        self,
        action: ConsolidationAction,
        pattern: ExtractedPattern,
        stability: StabilityAssessment
    ) -> str:
        """Generate human-readable reasoning for decision."""
        reasons = []

        if action == ConsolidationAction.CONSOLIDATE_IMMEDIATE:
            reasons.append(f"High stability ({stability.stability_score:.2f})")
            reasons.append(f"Strong generalization potential ({stability.generalization_estimate:.2f})")
        elif action == ConsolidationAction.TEST_MORE:
            reasons.append(f"Moderate stability ({stability.stability_score:.2f})")
            reasons.append("Need more evidence")
        elif action == ConsolidationAction.DISCARD:
            reasons.append(f"Low stability ({stability.stability_score:.2f})")
            if stability.risk_factors:
                reasons.append(f"Risk factors: {', '.join(stability.risk_factors[:2])}")

        return " | ".join(reasons)


def load_consolidation_policy_from_checkpoint(
    checkpoint_path: str,
    state_dim: int,
    device: str = "mps"
) -> ConsolidationPolicy:
    """Load consolidation policy from checkpoint."""
    model = ConsolidationPolicy(state_dim=state_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Test consolidation policy
    print("Testing Consolidation Policy...")

    policy = ConsolidationPolicy(state_dim=2048 + 512)

    # Create dummy state
    batch_size = 8  # Must be multiple of group_size (4)
    state = torch.randn(batch_size, 2048 + 512)

    # Forward pass
    outputs = policy(state)

    print(f"\nAction logits shape: {outputs['action_logits'].shape}")
    print(f"Action probs shape: {outputs['action_probs'].shape}")
    print(f"Value shape: {outputs['value'].shape}")

    # Test GRPO trainer
    print("\nTesting GRPO Trainer...")
    config = {"stage4": {"kl_penalty": 0.01, "group_size": 4}}
    trainer = GRPOTrainer(policy, config)

    # Create dummy training data
    actions = torch.randint(0, 5, (batch_size,))
    rewards = torch.randn(batch_size)

    losses = trainer.train_step(state, actions, rewards)
    print(f"\nLosses: {losses}")

    print("\n✓ Consolidation policy test complete!")
