"""
Stability Assessor - Stage 3 Implementation

Predicts pattern durability and generalization potential.
Uses self-supervised learning to assess pattern stability.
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

logger = logging.getLogger(__name__)


class StabilityScore(Enum):
    """Stability classification levels."""
    UNSTABLE = 0      # Likely to fail on similar tasks
    FRAGILE = 1       # Works but may not generalize
    STABLE = 2        # Generalizes to similar contexts
    ROBUST = 3        # Highly reliable across contexts


@dataclass
class StabilityAssessment:
    """Assessment of pattern stability."""
    stability_score: float  # 0-1 continuous score
    stability_class: StabilityScore
    generalization_estimate: float  # Expected performance on new tasks
    confidence: float
    risk_factors: List[str]  # Potential failure modes
    recommended_action: str  # 'consolidate', 'test_more', 'discard'


class StabilityAssessor(nn.Module):
    """
    Neural network for assessing pattern stability.

    Predicts how well a learned pattern will generalize.
    """

    def __init__(
        self,
        pattern_embedding_dim: int = 2048,
        hidden_dim: int = 512,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()

        self.pattern_embedding_dim = pattern_embedding_dim
        self.hidden_dim = hidden_dim

        # Encoder for pattern representation
        self.pattern_encoder = nn.Sequential(
            nn.Linear(pattern_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Temporal reasoning layers (LSTM to model stability over time)
        self.temporal_model = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Stability prediction heads
        self.stability_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 0-1 stability score
        )

        self.stability_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 4)  # 4 stability levels
        )

        # Generalization estimator
        self.generalization_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Risk factor detector (multi-label)
        self.risk_detector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 8),  # 8 risk factors
            nn.Sigmoid()  # Multi-label
        )

    def forward(
        self,
        pattern_embedding: torch.Tensor,
        pattern_history: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Assess pattern stability.

        Args:
            pattern_embedding: Pattern representation [batch, embed_dim]
            pattern_history: Optional sequence of pattern applications [batch, seq_len, embed_dim]

        Returns:
            Dictionary containing:
            - stability_score: Continuous stability [batch, 1]
            - stability_class: Classification logits [batch, 4]
            - generalization: Expected generalization [batch, 1]
            - confidence: Assessment confidence [batch, 1]
            - risk_factors: Risk probabilities [batch, 8]
        """
        batch_size = pattern_embedding.shape[0]

        # Encode pattern
        pattern_encoded = self.pattern_encoder(pattern_embedding)

        # If we have temporal history, use LSTM
        if pattern_history is not None:
            # Encode history
            history_encoded = self.pattern_encoder(pattern_history)

            # Process temporal sequence
            lstm_out, (hidden, cell) = self.temporal_model(history_encoded)

            # Use final hidden state
            features = hidden[-1]  # Last layer's hidden state
        else:
            # Single-step assessment
            features = pattern_encoded

        # Generate predictions
        stability_score = self.stability_regressor(features)
        stability_class = self.stability_classifier(features)
        generalization = self.generalization_head(features)
        confidence = self.confidence_head(features)
        risk_factors = self.risk_detector(features)

        return {
            'stability_score': stability_score,
            'stability_class': stability_class,
            'generalization': generalization,
            'confidence': confidence,
            'risk_factors': risk_factors
        }


class StabilityAssessorTrainer:
    """Trainer for stability assessment model."""

    RISK_FACTOR_NAMES = [
        "overfitting_to_context",
        "brittle_rule",
        "domain_specific",
        "insufficient_evidence",
        "conflicting_patterns",
        "low_signal_to_noise",
        "task_misalignment",
        "spurious_correlation"
    ]

    def __init__(
        self,
        model: StabilityAssessor,
        config: Dict,
        device: str = "mps"
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # Optimizer
        lr = config.get("stage3", {}).get("learning_rate", 1e-4)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        # Loss weights
        self.score_weight = config.get("stage3", {}).get("score_weight", 1.0)
        self.class_weight = config.get("stage3", {}).get("class_weight", 0.8)
        self.generalization_weight = config.get("stage3", {}).get("generalization_weight", 1.2)
        self.confidence_weight = config.get("stage3", {}).get("confidence_weight", 0.5)
        self.risk_weight = config.get("stage3", {}).get("risk_weight", 0.7)

        # Training history
        self.train_history = []
        self.val_history = []

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        true_stability: torch.Tensor,
        true_stability_class: torch.Tensor,
        true_generalization: torch.Tensor,
        true_confidence: torch.Tensor,
        true_risk_factors: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute multi-task loss for stability assessment."""

        # Stability score loss (regression)
        score_loss = F.mse_loss(
            outputs['stability_score'],
            true_stability
        )

        # Stability classification loss
        class_loss = F.cross_entropy(
            outputs['stability_class'],
            true_stability_class.long()
        )

        # Generalization loss
        gen_loss = F.mse_loss(
            outputs['generalization'],
            true_generalization
        )

        # Confidence loss
        conf_loss = F.mse_loss(
            outputs['confidence'],
            true_confidence
        )

        # Risk factors loss (multi-label BCE)
        risk_loss = F.binary_cross_entropy(
            outputs['risk_factors'],
            true_risk_factors
        )

        # Combined loss
        total_loss = (
            self.score_weight * score_loss +
            self.class_weight * class_loss +
            self.generalization_weight * gen_loss +
            self.confidence_weight * conf_loss +
            self.risk_weight * risk_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'score': score_loss.item(),
            'class': class_loss.item(),
            'generalization': gen_loss.item(),
            'confidence': conf_loss.item(),
            'risk': risk_loss.item()
        }

        return total_loss, loss_dict

    def assess_pattern(
        self,
        pattern: ExtractedPattern,
        pattern_history: Optional[List[ExtractedPattern]] = None
    ) -> StabilityAssessment:
        """Assess stability of an extracted pattern."""
        self.model.eval()

        with torch.no_grad():
            # Prepare pattern embedding
            pattern_embedding = torch.from_numpy(pattern.embedding).unsqueeze(0).to(self.device)

            # Prepare history if available
            if pattern_history:
                history_embeds = [torch.from_numpy(p.embedding) for p in pattern_history]
                pattern_history_tensor = torch.stack(history_embeds).unsqueeze(0).to(self.device)
            else:
                pattern_history_tensor = None

            # Forward pass
            outputs = self.model(pattern_embedding, pattern_history_tensor)

            # Extract predictions
            stability_score = outputs['stability_score'].item()

            stability_class_idx = outputs['stability_class'].argmax(dim=1).item()
            stability_class = StabilityScore(stability_class_idx)

            generalization_estimate = outputs['generalization'].item()
            confidence = outputs['confidence'].item()

            # Extract risk factors
            risk_probs = outputs['risk_factors'].cpu().numpy()[0]
            risk_factors = [
                self.RISK_FACTOR_NAMES[i]
                for i, prob in enumerate(risk_probs)
                if prob > 0.5  # Threshold for flagging risk
            ]

            # Determine recommended action
            if stability_score > 0.8 and generalization_estimate > 0.7:
                recommended_action = "consolidate"
            elif stability_score > 0.5:
                recommended_action = "test_more"
            else:
                recommended_action = "discard"

        return StabilityAssessment(
            stability_score=stability_score,
            stability_class=stability_class,
            generalization_estimate=generalization_estimate,
            confidence=confidence,
            risk_factors=risk_factors,
            recommended_action=recommended_action
        )

    def generate_synthetic_stability_data(
        self,
        patterns: List[ExtractedPattern],
        num_test_contexts: int = 5
    ) -> List[Dict]:
        """
        Generate synthetic stability labels by testing patterns.

        In production, this would test patterns on actual tasks.
        For now, we use heuristics based on pattern properties.
        """
        stability_data = []

        for pattern in patterns:
            # Heuristic stability estimation
            # High confidence patterns are more likely stable
            base_stability = pattern.confidence

            # Pattern type affects stability
            type_stability = {
                'rule': 0.8,
                'capability': 0.7,
                'example': 0.6,
                'correction': 0.75
            }.get(pattern.pattern_type, 0.5)

            # Combine factors
            stability_score = (base_stability + type_stability) / 2

            # Classify
            if stability_score > 0.75:
                stability_class = StabilityScore.ROBUST
            elif stability_score > 0.6:
                stability_class = StabilityScore.STABLE
            elif stability_score > 0.4:
                stability_class = StabilityScore.FRAGILE
            else:
                stability_class = StabilityScore.UNSTABLE

            # Generalization estimate (with noise)
            generalization = stability_score * (0.8 + np.random.uniform(-0.1, 0.1))
            generalization = np.clip(generalization, 0, 1)

            # Confidence (inverse of variance)
            confidence = 1.0 - abs(stability_score - generalization)

            # Risk factors (randomly sample based on stability)
            num_risks = int((1 - stability_score) * 4)  # Lower stability = more risks
            risk_factors = np.zeros(8)
            if num_risks > 0:
                risk_indices = np.random.choice(8, size=min(num_risks, 8), replace=False)
                risk_factors[risk_indices] = 1.0

            stability_data.append({
                'pattern': pattern,
                'stability_score': stability_score,
                'stability_class': stability_class.value,
                'generalization': generalization,
                'confidence': confidence,
                'risk_factors': risk_factors
            })

        return stability_data


def load_stability_assessor_from_checkpoint(
    checkpoint_path: str,
    pattern_embedding_dim: int,
    device: str = "mps"
) -> StabilityAssessor:
    """Load stability assessor from checkpoint."""
    model = StabilityAssessor(pattern_embedding_dim=pattern_embedding_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Test stability assessor
    print("Testing Stability Assessor...")

    model = StabilityAssessor(pattern_embedding_dim=2048)

    # Create dummy pattern embedding
    batch_size = 4
    pattern_embed = torch.randn(batch_size, 2048)

    # Test with and without history
    print("\n1. Single pattern assessment:")
    outputs1 = model(pattern_embed)
    print(f"  Stability score shape: {outputs1['stability_score'].shape}")
    print(f"  Stability class shape: {outputs1['stability_class'].shape}")
    print(f"  Generalization shape: {outputs1['generalization'].shape}")
    print(f"  Confidence shape: {outputs1['confidence'].shape}")
    print(f"  Risk factors shape: {outputs1['risk_factors'].shape}")

    print("\n2. With temporal history:")
    history = torch.randn(batch_size, 5, 2048)  # 5 historical applications
    outputs2 = model(pattern_embed, history)
    print(f"  Stability score shape: {outputs2['stability_score'].shape}")

    print("\n✓ Stability assessor test complete!")
