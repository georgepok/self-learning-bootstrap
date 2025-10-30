#!/usr/bin/env python3
"""
QwenScorerNetwork: LoRA-adapted Qwen2.5 for Consolidation Quality Scoring

This module implements a scorer network that evaluates the quality of
consolidation decisions using Qwen2.5-3B-Instruct with LoRA adaptation.

Key Features:
- Base Model: Qwen/Qwen2.5-3B-Instruct (3B parameters, frozen)
- LoRA Adaptation: Trainable low-rank matrices injected into attention layers
- Decision-to-Text: Converts numerical states and actions to natural language
- Quality Scoring: Outputs a quality score [0, 1] for a given decision
- Parameter Efficient: Only ~1-2M trainable LoRA parameters

Architecture:
    Input (state, action) → Decision Formatter → Text Prompt → Qwen2.5 + LoRA
        → [CLS] Representation → Scoring Head → Quality Score [0, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel
except ImportError:
    raise ImportError(
        "Please install required packages: pip install transformers peft accelerate"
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


class QwenScorerNetwork(nn.Module):
    """
    LoRA-adapted Qwen2.5 scorer network for consolidation decision quality.

    This network uses Qwen/Qwen2.5-3B-Instruct as a frozen base model with
    LoRA adapters for parameter-efficient fine-tuning on quality scoring.

    Architecture:
        - Base: Qwen2.5-3B (frozen, 3B parameters)
        - LoRA: Rank-8 adapters on attention layers (~1-2M trainable params)
        - Scoring Head: Linear(2048 → 1) → Sigmoid for quality score

    Args:
        model_name: Hugging Face model identifier
        lora_rank: Rank of LoRA adaptation matrices
        lora_alpha: LoRA scaling factor (alpha/rank = scaling)
        lora_dropout: Dropout probability for LoRA layers
        target_modules: Which modules to apply LoRA to
        device: Device to load model on ('cuda', 'mps', 'cpu')
        quantization: Quantization config ('4bit', 'fp16', None)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        device: str = "mps",
        quantization: Optional[str] = "fp16",
        max_length: int = 512
    ):
        super().__init__()

        self.model_name = model_name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.device = device
        self.max_length = max_length

        # Default LoRA target modules (attention layers)
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        self.target_modules = target_modules

        logger.info(f"Initializing QwenScorerNetwork...")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")
        logger.info(f"  Device: {device}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model with quantization
        load_kwargs = {
            "trust_remote_code": True,
            "device_map": device if device != "mps" else None
        }

        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )
        elif quantization == "fp16":
            load_kwargs["torch_dtype"] = torch.float16

        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **load_kwargs
        )

        # Move to MPS if specified
        if device == "mps":
            self.base_model = self.base_model.to(device)

        # Get hidden size from model config
        self.hidden_size = self.base_model.config.hidden_size
        logger.info(f"  Hidden size: {self.hidden_size}")

        # Configure LoRA
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )

        # Apply LoRA adapters
        self.model = get_peft_model(self.base_model, lora_config)
        self.model.print_trainable_parameters()

        # Scoring head: hidden_size → 1 → sigmoid
        self.scoring_head = nn.Sequential(
            nn.Linear(self.hidden_size, 1),
            nn.Sigmoid()
        )

        # Move head to device
        self.scoring_head = self.scoring_head.to(device)

        # Initialize head
        nn.init.xavier_uniform_(self.scoring_head[0].weight)
        nn.init.zeros_(self.scoring_head[0].bias)

        # Decision formatter
        self.formatter = DecisionFormatter()

        logger.info("QwenScorerNetwork initialized successfully")

    def get_representation(
        self,
        text: str,
        pooling: str = "mean"
    ) -> torch.Tensor:
        """
        Get representation from Qwen model for given text.

        Args:
            text: Input text prompt
            pooling: Pooling strategy ('last', 'mean', 'cls')

        Returns:
            Representation tensor [hidden_size]
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True
        ).to(self.device)

        # Get hidden states
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            # Extract last layer hidden states
            hidden_states = outputs.hidden_states[-1]  # [batch, seq_len, hidden_size]

            # Pool representations
            if pooling == "last":
                # Use last non-padding token
                attention_mask = inputs['attention_mask']
                seq_lengths = attention_mask.sum(dim=1) - 1
                representation = hidden_states[0, seq_lengths[0], :]
            elif pooling == "mean":
                # Mean pool over sequence
                attention_mask = inputs['attention_mask'].unsqueeze(-1)
                masked_hidden = hidden_states * attention_mask
                representation = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1)
                representation = representation[0]
            elif pooling == "cls":
                # Use first token (CLS-like)
                representation = hidden_states[0, 0, :]
            else:
                raise ValueError(f"Unknown pooling: {pooling}")

        return representation

    def forward(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: Union[int, torch.Tensor],
        return_representation: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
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
        # Convert to numpy if tensor
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()

        # Handle batch dimension
        if state.ndim == 1:
            # Single state
            batch_size = 1
            state = state.reshape(1, -1)
            action = np.array([action]) if isinstance(action, (int, np.integer)) else action.reshape(1)
        else:
            batch_size = state.shape[0]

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
            representation = torch.stack(representations)

        # Compute quality score
        quality_score = self.scoring_head(representation)

        if return_representation:
            return quality_score, representation
        else:
            return quality_score

    def score_decision(
        self,
        state: Union[np.ndarray, torch.Tensor],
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
        with torch.no_grad():
            quality_score = self.forward(state, action)
            return quality_score.item()

    def score_batch(
        self,
        states: Union[np.ndarray, torch.Tensor],
        actions: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """
        Score a batch of decisions.

        Args:
            states: Batch of states [batch_size, 2560]
            actions: Batch of actions [batch_size]

        Returns:
            quality_scores: Quality scores [batch_size, 1]
        """
        return self.forward(states, actions)

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get list of trainable parameters (LoRA + head)."""
        params = []

        # LoRA parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                params.append(param)

        # Head parameters
        params.extend(self.scoring_head.parameters())

        return params

    def save_lora_weights(self, save_path: Union[str, Path]):
        """
        Save LoRA adapter weights and scoring head.

        Args:
            save_path: Path to save checkpoint
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'lora_rank': self.lora_rank,
            'lora_alpha': self.lora_alpha,
            'target_modules': self.target_modules,
            'hidden_size': self.hidden_size,
            'model_name': self.model_name,
            'scoring_head_state': self.scoring_head.state_dict()
        }

        # Save LoRA adapter
        self.model.save_pretrained(save_path.parent / "scorer_lora_adapter")

        # Save checkpoint
        torch.save(checkpoint, save_path)
        logger.info(f"Saved scorer LoRA weights to {save_path}")

    def load_lora_weights(self, load_path: Union[str, Path]):
        """
        Load LoRA adapter weights and scoring head.

        Args:
            load_path: Path to checkpoint
        """
        load_path = Path(load_path)

        # Load checkpoint
        checkpoint = torch.load(load_path, map_location=self.device)

        # Verify configuration
        assert checkpoint['lora_rank'] == self.lora_rank
        assert checkpoint['lora_alpha'] == self.lora_alpha
        assert checkpoint['model_name'] == self.model_name

        # Load LoRA adapter
        adapter_path = load_path.parent / "scorer_lora_adapter"
        if adapter_path.exists():
            self.model = PeftModel.from_pretrained(
                self.base_model,
                adapter_path,
                is_trainable=True
            )

        # Load head
        self.scoring_head.load_state_dict(checkpoint['scoring_head_state'])

        logger.info(f"Loaded scorer LoRA weights from {load_path}")

    def merge_lora_weights(self):
        """
        Merge LoRA weights into base model for deployment.

        After merging:
        - Base model contains adapted weights
        - LoRA modules can be discarded
        - Inference is faster (no LoRA overhead)
        """
        logger.info("Merging scorer LoRA weights into base model...")
        self.model = self.model.merge_and_unload()
        logger.info("Scorer LoRA weights merged successfully")

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        trainable += sum(p.numel() for p in self.scoring_head.parameters())

        total = sum(p.numel() for p in self.model.parameters())
        total += sum(p.numel() for p in self.scoring_head.parameters())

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
    print("QWEN SCORER NETWORK TEST")
    print("=" * 80)

    # Initialize model
    model = QwenScorerNetwork(
        lora_rank=8,
        lora_alpha=16,
        device="mps",
        quantization="fp16"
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
    print(f"  Quality score: {quality_score.item():.3f}")

    # Test batch scoring
    print("\nTesting batch scoring...")
    test_states = np.random.randn(4, 2560)
    test_actions = np.array([0, 1, 2, 3])

    quality_scores = model.score_batch(test_states, test_actions)
    print(f"  Quality scores shape: {quality_scores.shape}")
    print(f"  Quality scores: {quality_scores.squeeze().tolist()}")

    # Test decision scoring
    print("\nTesting decision scoring...")
    for action_idx in range(5):
        action_name = ConsolidationAction(action_idx).name
        score = model.score_decision(test_state, action_idx)
        print(f"  {action_name}: {score:.3f}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)
