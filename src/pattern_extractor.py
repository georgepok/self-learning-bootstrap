"""
Pattern Extractor - Stage 2 Implementation

Extracts learned patterns from episodes where learning was detected.
Uses attention mechanisms to identify what specifically was learned.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import logging
import numpy as np
from dataclasses import dataclass

from episode_generator import LearningEpisode
from local_model_client import LocalModelClient

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPattern:
    """Represents an extracted learning pattern."""
    pattern_type: str  # 'rule', 'example', 'capability', 'correction'
    description: str
    confidence: float
    evidence: List[str]  # Supporting text spans
    embedding: np.ndarray  # Pattern representation


class PatternExtractor(nn.Module):
    """
    Neural network for extracting patterns from learning episodes.

    Uses cross-attention between before/after states to identify what changed.
    """

    def __init__(
        self,
        embedding_dim: int = 2048,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        # Project embeddings to hidden dimension
        self.input_proj = nn.Linear(embedding_dim, hidden_dim)

        # Cross-attention layers to compare before/after
        self.cross_attention = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
            for _ in range(num_layers)
        ])

        # Self-attention to refine pattern representation
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        # Pattern type classifier
        self.pattern_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 4)  # 4 pattern types
        )

        # Confidence estimator
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        # Pattern embedding generator
        self.pattern_embedding = nn.Linear(hidden_dim, embedding_dim)

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        before_embed: torch.Tensor,
        after_embed: torch.Tensor,
        task_embed: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Extract pattern from episode.

        Args:
            before_embed: Context before learning [batch, embed_dim]
            after_embed: Context after learning [batch, embed_dim]
            task_embed: Task description [batch, embed_dim]

        Returns:
            Dictionary containing:
            - pattern_type: Pattern classification logits [batch, 4]
            - confidence: Extraction confidence [batch, 1]
            - pattern_embedding: Extracted pattern representation [batch, embed_dim]
            - attention_weights: Cross-attention weights [batch, seq, seq]
        """
        batch_size = before_embed.shape[0]

        # Project embeddings
        before_proj = self.input_proj(before_embed).unsqueeze(1)  # [batch, 1, hidden]
        after_proj = self.input_proj(after_embed).unsqueeze(1)
        task_proj = self.input_proj(task_embed).unsqueeze(1)

        # Stack for sequence processing
        sequence = torch.cat([before_proj, after_proj, task_proj], dim=1)  # [batch, 3, hidden]

        # Apply cross-attention layers
        attn_weights_list = []
        x = sequence
        for cross_attn in self.cross_attention:
            # Attend from after to before (what changed?)
            attn_output, attn_weights = cross_attn(
                query=x,
                key=x,
                value=x,
                need_weights=True
            )
            attn_weights_list.append(attn_weights)

            # Residual connection
            x = self.layer_norm(x + self.dropout(attn_output))

            # Feed-forward
            x = self.layer_norm(x + self.dropout(self.ffn(x)))

        # Self-attention to integrate all information
        self_attn_output, _ = self.self_attention(x, x, x)
        x = self.layer_norm(x + self.dropout(self_attn_output))

        # Pool across sequence (mean pooling)
        pattern_repr = x.mean(dim=1)  # [batch, hidden]

        # Generate outputs
        pattern_type_logits = self.pattern_classifier(pattern_repr)
        confidence = self.confidence_head(pattern_repr)
        pattern_embed = self.pattern_embedding(pattern_repr)

        # Average attention weights across layers
        avg_attn_weights = torch.stack(attn_weights_list).mean(dim=0)

        return {
            'pattern_type': pattern_type_logits,
            'confidence': confidence,
            'pattern_embedding': pattern_embed,
            'attention_weights': avg_attn_weights
        }


class PatternExtractorTrainer:
    """Trainer for pattern extraction model."""

    def __init__(
        self,
        model: PatternExtractor,
        lm_client: LocalModelClient,
        config: Dict,
        device: str = "mps"
    ):
        self.model = model.to(device)
        self.lm_client = lm_client
        self.config = config
        self.device = device

        # Optimizer
        lr = config.get("stage2", {}).get("learning_rate", 1e-4)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        # Loss weights
        self.type_weight = config.get("stage2", {}).get("type_weight", 1.0)
        self.confidence_weight = config.get("stage2", {}).get("confidence_weight", 0.5)
        self.embedding_weight = config.get("stage2", {}).get("embedding_weight", 0.3)

        # Training history
        self.train_history = []
        self.val_history = []

    def prepare_batch_embeddings(self, batch: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract embeddings for a batch of episodes."""
        batch_size = len(batch["context_before"])

        before_embeds = []
        after_embeds = []
        task_embeds = []

        for i in range(batch_size):
            # Get embeddings from LM client
            before_embed = self.lm_client.get_embedding(
                batch["context_before"][i],
                pooling="mean"
            )
            after_embed = self.lm_client.get_embedding(
                batch["context_after"][i],
                pooling="mean"
            )
            task_embed = self.lm_client.get_embedding(
                batch["task"][i],
                pooling="mean"
            )

            before_embeds.append(torch.from_numpy(before_embed))
            after_embeds.append(torch.from_numpy(after_embed))
            task_embeds.append(torch.from_numpy(task_embed))

        # Stack into tensors
        before_tensor = torch.stack(before_embeds).to(self.device)
        after_tensor = torch.stack(after_embeds).to(self.device)
        task_tensor = torch.stack(task_embeds).to(self.device)

        return before_tensor, after_tensor, task_tensor

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        pattern_types: torch.Tensor,
        true_confidences: torch.Tensor,
        target_embeddings: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute multi-task loss."""

        # Pattern type classification loss
        type_loss = F.cross_entropy(
            outputs['pattern_type'],
            pattern_types.long()
        )

        # Confidence estimation loss
        confidence_loss = F.mse_loss(
            outputs['confidence'],
            true_confidences
        )

        # Embedding similarity loss (if ground truth available)
        if target_embeddings is not None:
            embedding_loss = F.mse_loss(
                outputs['pattern_embedding'],
                target_embeddings
            )
        else:
            embedding_loss = torch.tensor(0.0).to(self.device)

        # Combined loss
        total_loss = (
            self.type_weight * type_loss +
            self.confidence_weight * confidence_loss +
            self.embedding_weight * embedding_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'type': type_loss.item(),
            'confidence': confidence_loss.item(),
            'embedding': embedding_loss.item()
        }

        return total_loss, loss_dict

    def extract_pattern_description(
        self,
        episode: LearningEpisode,
        attention_weights: torch.Tensor
    ) -> str:
        """
        Generate natural language description of extracted pattern.

        Uses attention weights to identify important parts of the episode.
        """
        # Find highest attention regions
        attn_matrix = attention_weights.cpu().numpy()[0]  # [3, 3]

        # Check what after-state attends to most
        after_to_before_attn = attn_matrix[1, 0]  # after -> before
        after_to_task_attn = attn_matrix[1, 2]  # after -> task

        # Generate description based on attention pattern
        if after_to_task_attn > after_to_before_attn:
            description = f"Learned task-specific pattern for: {episode.task[:100]}"
        else:
            description = f"Learned from context transformation"

        return description

    def extract_from_episode(
        self,
        episode: LearningEpisode
    ) -> ExtractedPattern:
        """Extract pattern from a single episode."""
        self.model.eval()

        with torch.no_grad():
            # Get embeddings
            before_embed = torch.from_numpy(
                self.lm_client.get_embedding(episode.context_before, pooling="mean")
            ).unsqueeze(0).to(self.device)

            after_embed = torch.from_numpy(
                self.lm_client.get_embedding(episode.context_after, pooling="mean")
            ).unsqueeze(0).to(self.device)

            task_embed = torch.from_numpy(
                self.lm_client.get_embedding(episode.task, pooling="mean")
            ).unsqueeze(0).to(self.device)

            # Forward pass
            outputs = self.model(before_embed, after_embed, task_embed)

            # Get predictions
            pattern_type_idx = outputs['pattern_type'].argmax(dim=1).item()
            pattern_types = ['rule', 'example', 'capability', 'correction']
            pattern_type = pattern_types[pattern_type_idx]

            confidence = outputs['confidence'].item()
            pattern_embedding = outputs['pattern_embedding'].cpu().numpy()[0]

            # Generate description
            description = self.extract_pattern_description(
                episode,
                outputs['attention_weights']
            )

            # Extract evidence (for now, use episode type as evidence)
            evidence = [
                f"Episode type: {episode.episode_type}",
                f"Domain: {episode.domain}",
                f"Performance gain: {episode.performance_after - episode.performance_before:.2f}"
            ]

        return ExtractedPattern(
            pattern_type=pattern_type,
            description=description,
            confidence=confidence,
            evidence=evidence,
            embedding=pattern_embedding
        )


def load_pattern_extractor_from_checkpoint(
    checkpoint_path: str,
    embedding_dim: int,
    device: str = "mps"
) -> PatternExtractor:
    """Load pattern extractor from checkpoint."""
    model = PatternExtractor(embedding_dim=embedding_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Test pattern extractor
    print("Testing Pattern Extractor...")

    model = PatternExtractor(embedding_dim=2048)

    # Create dummy inputs
    batch_size = 4
    before = torch.randn(batch_size, 2048)
    after = torch.randn(batch_size, 2048)
    task = torch.randn(batch_size, 2048)

    # Forward pass
    outputs = model(before, after, task)

    print(f"\nPattern type logits shape: {outputs['pattern_type'].shape}")
    print(f"Confidence shape: {outputs['confidence'].shape}")
    print(f"Pattern embedding shape: {outputs['pattern_embedding'].shape}")
    print(f"Attention weights shape: {outputs['attention_weights'].shape}")

    print("\n✓ Pattern extractor test complete!")
