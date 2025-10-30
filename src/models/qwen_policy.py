#!/usr/bin/env python3
"""
QwenPolicyNetwork: LoRA-adapted Qwen2.5 for Consolidation Policy

This module implements a policy network that leverages Qwen2.5-3B-Instruct
with LoRA (Low-Rank Adaptation) for efficient fine-tuning on consolidation decisions.

Key Features:
- Base Model: Qwen/Qwen2.5-3B-Instruct (3B parameters, frozen)
- LoRA Adaptation: Trainable low-rank matrices injected into attention layers
- State-to-Text: Converts numerical state vectors to natural language descriptions
- Actor-Critic: Outputs action logits (policy) and state value (critic)
- Parameter Efficient: Only ~2-3M trainable LoRA parameters

Architecture:
    Input (state) → State Formatter → Text Prompt → Qwen2.5 + LoRA
        → [CLS] Representation → Action Head (5 logits) + Value Head (1 scalar)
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

        # Decode stability features (assuming known structure)
        # NOTE: These indices depend on the actual feature engineering in the system
        # This is a template - adjust based on actual feature layout

        # Extract key metrics (example mapping)
        quality_score = float(stability_features[0]) if len(stability_features) > 0 else 0.5
        stability_score = float(stability_features[1]) if len(stability_features) > 1 else 0.5
        revision_count = int(stability_features[2]) if len(stability_features) > 2 else 0
        test_pass_rate = float(stability_features[3]) if len(stability_features) > 3 else 0.0
        validation_count = int(stability_features[4]) if len(stability_features) > 4 else 0

        # Compute pattern complexity (using embedding statistics)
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

    @staticmethod
    def extract_features(state: np.ndarray) -> Dict[str, float]:
        """Extract interpretable features from state vector."""
        pattern_embedding = state[:2048]
        stability_features = state[2048:2560]

        return {
            'quality': float(stability_features[0]) if len(stability_features) > 0 else 0.5,
            'stability': float(stability_features[1]) if len(stability_features) > 1 else 0.5,
            'revision_count': int(stability_features[2]) if len(stability_features) > 2 else 0,
            'test_pass_rate': float(stability_features[3]) if len(stability_features) > 3 else 0.0,
            'validation_count': int(stability_features[4]) if len(stability_features) > 4 else 0,
            'pattern_complexity': float(np.std(pattern_embedding)),
            'pattern_magnitude': float(np.linalg.norm(pattern_embedding))
        }


class QwenPolicyNetwork(nn.Module):
    """
    LoRA-adapted Qwen2.5 policy network for consolidation decisions.

    This network uses Qwen/Qwen2.5-3B-Instruct as a frozen base model with
    LoRA adapters for parameter-efficient fine-tuning.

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
        target_modules: Which modules to apply LoRA to
        device: Device to load model on ('cuda', 'mps', 'cpu')
        quantization: Quantization config ('4bit', 'fp16', None)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        lora_rank: int = 16,
        lora_alpha: int = 32,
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
        self.num_actions = 5  # ConsolidationAction enum size

        # Default LoRA target modules (attention layers)
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        self.target_modules = target_modules

        logger.info(f"Initializing QwenPolicyNetwork...")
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

        # Move to MPS if specified (device_map doesn't support MPS)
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

        # Action head (policy): hidden_size → num_actions
        self.action_head = nn.Linear(self.hidden_size, self.num_actions)

        # Value head (critic): hidden_size → 1
        self.value_head = nn.Linear(self.hidden_size, 1)

        # Move heads to device
        self.action_head = self.action_head.to(device)
        self.value_head = self.value_head.to(device)

        # Initialize heads
        nn.init.xavier_uniform_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)
        nn.init.xavier_uniform_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

        # State formatter
        self.formatter = StateFormatter()

        logger.info("QwenPolicyNetwork initialized successfully")

    def get_representation(
        self,
        text: str,
        pooling: str = "last"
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
        return_representation: bool = False
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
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
        # Convert to numpy if tensor
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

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
            representation = torch.stack(representations)

        # Compute action logits and state value
        action_logits = self.action_head(representation)
        state_value = self.value_head(representation)

        if return_representation:
            return action_logits, state_value, representation
        else:
            return action_logits, state_value

    def select_action(
        self,
        state: Union[np.ndarray, torch.Tensor],
        temperature: float = 1.0,
        deterministic: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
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
        with torch.no_grad():
            action_logits, state_value = self.forward(state)

            # Apply temperature
            action_logits = action_logits / temperature

            # Compute probabilities
            action_probs = F.softmax(action_logits, dim=-1)

            if deterministic:
                # Select argmax action
                action = torch.argmax(action_probs, dim=-1).item()
            else:
                # Sample from distribution
                dist = torch.distributions.Categorical(probs=action_probs)
                action = dist.sample().item()

            # Compute log probability
            log_probs = F.log_softmax(action_logits, dim=-1)
            log_prob = log_probs[action]

        return action, log_prob, state_value

    def evaluate_actions(
        self,
        states: Union[np.ndarray, torch.Tensor],
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        log_probs = F.log_softmax(action_logits, dim=-1)
        action_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute entropy
        probs = F.softmax(action_logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)

        return action_log_probs, state_values, entropy

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get list of trainable parameters (LoRA + heads)."""
        params = []

        # LoRA parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                params.append(param)

        # Head parameters
        params.extend(self.action_head.parameters())
        params.extend(self.value_head.parameters())

        return params

    def save_lora_weights(self, save_path: Union[str, Path]):
        """
        Save LoRA adapter weights and heads.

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
            'action_head_state': self.action_head.state_dict(),
            'value_head_state': self.value_head.state_dict()
        }

        # Save LoRA adapter
        self.model.save_pretrained(save_path.parent / "lora_adapter")

        # Save checkpoint
        torch.save(checkpoint, save_path)
        logger.info(f"Saved LoRA weights to {save_path}")

    def load_lora_weights(self, load_path: Union[str, Path]):
        """
        Load LoRA adapter weights and heads.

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
        adapter_path = load_path.parent / "lora_adapter"
        if adapter_path.exists():
            self.model = PeftModel.from_pretrained(
                self.base_model,
                adapter_path,
                is_trainable=True
            )

        # Load heads
        self.action_head.load_state_dict(checkpoint['action_head_state'])
        self.value_head.load_state_dict(checkpoint['value_head_state'])

        logger.info(f"Loaded LoRA weights from {load_path}")

    def merge_lora_weights(self):
        """
        Merge LoRA weights into base model for deployment.

        After merging:
        - Base model contains adapted weights
        - LoRA modules can be discarded
        - Inference is faster (no LoRA overhead)
        """
        logger.info("Merging LoRA weights into base model...")
        self.model = self.model.merge_and_unload()
        logger.info("LoRA weights merged successfully")

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        trainable += sum(p.numel() for p in self.action_head.parameters())
        trainable += sum(p.numel() for p in self.value_head.parameters())

        total = sum(p.numel() for p in self.model.parameters())
        total += sum(p.numel() for p in self.action_head.parameters())
        total += sum(p.numel() for p in self.value_head.parameters())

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
    print("QWEN POLICY NETWORK TEST")
    print("=" * 80)

    # Initialize model
    model = QwenPolicyNetwork(
        lora_rank=16,
        lora_alpha=32,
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

    action_logits, state_value = model.forward(test_state)
    print(f"  Action logits shape: {action_logits.shape}")
    print(f"  State value shape: {state_value.shape}")
    print(f"  Action logits: {action_logits}")
    print(f"  State value: {state_value.item():.3f}")

    # Test action selection
    print("\nTesting action selection...")
    action, log_prob, value = model.select_action(test_state, temperature=1.0)
    action_name = ConsolidationAction(action).name
    print(f"  Selected action: {action} ({action_name})")
    print(f"  Log probability: {log_prob.item():.3f}")
    print(f"  State value: {value.item():.3f}")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)
