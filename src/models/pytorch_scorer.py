"""
PyTorch-based Consolidation Scorer

A neural network-based scorer that can be refined with LoRA.
Replaces the API-based LLM scorer with a trainable PyTorch model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class PyTorchConsolidationScorer(nn.Module):
    """
    PyTorch-based consolidation scorer.

    This is a neural network that scores consolidation decisions.
    Unlike the API-based LLM scorer, this can be refined with LoRA.
    """

    def __init__(
        self,
        input_dim: int = 2059,  # pattern_embedding (2048) + stability_features (11)
        hidden_dim: int = 512,
        num_actions: int = 5,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        # Action embedding layer
        self.action_embedding = nn.Embedding(num_actions, 64)

        # Combined input: state + action_embedding + metadata
        combined_dim = input_dim + 64 + 3  # state + action_embed + 3 metadata features

        # Input encoder
        self.input_encoder = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Scoring network
        scoring_layers = []
        for _ in range(num_layers):
            scoring_layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

        scoring_layers.extend([
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Output score in [0, 1]
        ])

        self.scoring_head = nn.Sequential(*scoring_layers)

        logger.info(f"Initialized PyTorchConsolidationScorer with input_dim={input_dim}, hidden_dim={hidden_dim}")

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        stability_score: torch.Tensor,
        generalization_score: torch.Tensor,
        learning_strength: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass to score a consolidation decision.

        Args:
            state: State representation [batch, input_dim]
            action: Action indices [batch]
            stability_score: Stability scores [batch]
            generalization_score: Generalization scores [batch]
            learning_strength: Learning strength scores [batch]

        Returns:
            scores: Decision quality scores [batch, 1] in range [0, 1]
        """
        # Embed action
        action_embed = self.action_embedding(action)  # [batch, 64]

        # Combine metadata
        metadata = torch.stack([
            stability_score,
            generalization_score,
            learning_strength
        ], dim=1)  # [batch, 3]

        # Concatenate all features
        combined = torch.cat([state, action_embed, metadata], dim=1)  # [batch, combined_dim]

        # Encode
        encoded = self.input_encoder(combined)  # [batch, hidden_dim]

        # Score
        score = self.scoring_head(encoded)  # [batch, 1]

        return score

    def score_decision(
        self,
        episode_or_state,  # Can be episode object or state tensor/array
        action,  # Can be ConsolidationAction or int
        stability_score: float,
        generalization_score: float,
        state: Optional[torch.Tensor] = None  # Optional explicit state
    ) -> float:
        """
        Score a single decision (compatible with LLMConsolidationScorer interface).

        Args:
            episode_or_state: Either a LearningEpisode object or state tensor/array
            action: ConsolidationAction enum or action index
            stability_score: Stability score
            generalization_score: Generalization score
            state: Optional pre-computed state tensor (if episode_or_state is an episode)

        Returns:
            score: Decision quality score in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            # Handle episode vs state
            if hasattr(episode_or_state, 'learning_strength'):
                # It's an episode object
                learning_strength = episode_or_state.learning_strength
                if state is not None:
                    state_tensor = state
                else:
                    raise ValueError("When passing episode, must also provide pre-computed state tensor")
            else:
                # It's a state tensor/array
                state_tensor = episode_or_state
                learning_strength = 0.5  # Default if not available

            # Handle action type
            if hasattr(action, 'value'):
                # It's ConsolidationAction enum
                action_idx = action.value
            else:
                # It's already an int
                action_idx = action

            # Convert state to tensor if needed
            if not isinstance(state_tensor, torch.Tensor):
                state_tensor = torch.from_numpy(state_tensor).float()

            # Ensure state is 2D [1, input_dim]
            if state_tensor.dim() == 1:
                state_tensor = state_tensor.unsqueeze(0)

            # Move to same device as model
            device = next(self.parameters()).device
            state_tensor = state_tensor.to(device)

            # Create tensor inputs
            action_tensor = torch.tensor([action_idx], dtype=torch.long, device=device)
            stability_tensor = torch.tensor([stability_score], dtype=torch.float, device=device)
            generalization_tensor = torch.tensor([generalization_score], dtype=torch.float, device=device)
            learning_tensor = torch.tensor([learning_strength], dtype=torch.float, device=device)

            # Forward pass
            score = self.forward(
                state_tensor,
                action_tensor,
                stability_tensor,
                generalization_tensor,
                learning_tensor
            )

            return score.item()

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_actions': self.num_actions
        }, path)
        logger.info(f"Saved scorer checkpoint to {path}")

    @classmethod
    def load_from_checkpoint(cls, path: str, device: str = "cpu"):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        model = cls(
            input_dim=checkpoint['input_dim'],
            hidden_dim=checkpoint['hidden_dim'],
            num_actions=checkpoint['num_actions']
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        logger.info(f"Loaded scorer checkpoint from {path}")
        return model


def initialize_scorer_with_heuristics(
    scorer: PyTorchConsolidationScorer,
    device: str = "cpu"
) -> PyTorchConsolidationScorer:
    """
    Initialize scorer weights with heuristic-based examples.

    This gives the scorer a reasonable starting point based on the
    decision heuristics that should be approximately correct.
    """
    scorer.train()
    scorer = scorer.to(device)

    # Create synthetic training data based on heuristics
    num_examples = 1000
    states = torch.randn(num_examples, scorer.input_dim, device=device)

    # Sample actions uniformly
    actions = torch.randint(0, scorer.num_actions, (num_examples,), device=device)

    # Sample scores
    stability_scores = torch.rand(num_examples, device=device)
    generalization_scores = torch.rand(num_examples, device=device)
    learning_strengths = torch.rand(num_examples, device=device)

    # Compute target scores based on heuristics
    target_scores = torch.zeros(num_examples, 1, device=device)

    for i in range(num_examples):
        action = actions[i].item()
        stability = stability_scores[i].item()
        generalization = generalization_scores[i].item()
        learning = learning_strengths[i].item()

        # Heuristic scoring rules
        if action == 0:  # CONSOLIDATE_IMMEDIATE
            if stability > 0.8 and generalization > 0.7 and learning > 0.7:
                target_scores[i] = 0.9 + torch.rand(1, device=device) * 0.1
            elif stability > 0.6:
                target_scores[i] = 0.6 + torch.rand(1, device=device) * 0.2
            else:
                target_scores[i] = 0.2 + torch.rand(1, device=device) * 0.3

        elif action == 1:  # TEST_MORE
            if 0.4 < stability < 0.7:
                target_scores[i] = 0.7 + torch.rand(1, device=device) * 0.2
            else:
                target_scores[i] = 0.3 + torch.rand(1, device=device) * 0.3

        elif action == 2:  # GENERATE_VALIDATION
            if 0.5 < stability < 0.8:
                target_scores[i] = 0.7 + torch.rand(1, device=device) * 0.2
            else:
                target_scores[i] = 0.4 + torch.rand(1, device=device) * 0.3

        elif action == 3:  # MARK_EPHEMERAL
            if 0.3 < stability < 0.6:
                target_scores[i] = 0.6 + torch.rand(1, device=device) * 0.2
            else:
                target_scores[i] = 0.3 + torch.rand(1, device=device) * 0.3

        elif action == 4:  # DISCARD
            if stability < 0.4 and learning < 0.5:
                target_scores[i] = 0.8 + torch.rand(1, device=device) * 0.2
            elif stability < 0.3:
                target_scores[i] = 0.6 + torch.rand(1, device=device) * 0.2
            else:
                target_scores[i] = 0.2 + torch.rand(1, device=device) * 0.3

    # Train for a few steps
    optimizer = torch.optim.Adam(scorer.parameters(), lr=1e-3)

    logger.info("Initializing scorer with heuristic-based examples...")
    batch_size = 64
    num_steps = 50

    for step in range(num_steps):
        # Sample batch
        indices = torch.randint(0, num_examples, (batch_size,))
        batch_states = states[indices]
        batch_actions = actions[indices]
        batch_stability = stability_scores[indices]
        batch_generalization = generalization_scores[indices]
        batch_learning = learning_strengths[indices]
        batch_targets = target_scores[indices]

        # Forward pass
        predictions = scorer(
            batch_states,
            batch_actions,
            batch_stability,
            batch_generalization,
            batch_learning
        )

        # Loss
        loss = F.mse_loss(predictions, batch_targets)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 10 == 0:
            logger.info(f"  Step {step+1}/{num_steps}, Loss: {loss.item():.4f}")

    logger.info("Scorer initialization complete")
    scorer.eval()
    return scorer


if __name__ == "__main__":
    # Test the scorer
    print("Testing PyTorchConsolidationScorer...")

    scorer = PyTorchConsolidationScorer(input_dim=2059)

    # Initialize with heuristics
    scorer = initialize_scorer_with_heuristics(scorer, device="cpu")

    # Test forward pass
    batch_size = 4
    states = torch.randn(batch_size, 2059)
    actions = torch.randint(0, 5, (batch_size,))
    stability = torch.rand(batch_size)
    generalization = torch.rand(batch_size)
    learning = torch.rand(batch_size)

    scores = scorer(states, actions, stability, generalization, learning)
    print(f"\nBatch scores shape: {scores.shape}")
    print(f"Batch scores: {scores.squeeze().tolist()}")

    # Test single decision scoring
    state_single = torch.randn(2059)
    score_single = scorer.score_decision(
        state_single,
        action=0,  # CONSOLIDATE_IMMEDIATE
        stability_score=0.9,
        generalization_score=0.85,
        learning_strength=0.9
    )
    print(f"\nSingle decision score (high quality): {score_single:.3f}")

    score_single = scorer.score_decision(
        state_single,
        action=4,  # DISCARD
        stability_score=0.2,
        generalization_score=0.3,
        learning_strength=0.25
    )
    print(f"Single decision score (low quality): {score_single:.3f}")

    print("\n✓ PyTorchConsolidationScorer test complete!")
