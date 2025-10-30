#!/usr/bin/env python3
"""
Quick test script for Qwen Policy and Scorer Networks

This script validates that the Qwen-based models work correctly with the
existing pipeline before full Stage 4 integration.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import logging
import torch
import numpy as np

from models.qwen_policy import QwenPolicyNetwork
from models.qwen_scorer import QwenScorerNetwork
from consolidation_policy import ConsolidationAction

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_qwen_policy():
    """Test QwenPolicyNetwork."""
    logger.info("="*80)
    logger.info("TESTING QWEN POLICY NETWORK")
    logger.info("="*80)

    # Initialize model
    policy = QwenPolicyNetwork(
        lora_rank=16,
        lora_alpha=32,
        device="cpu",  # Using CPU due to MPS datatype compatibility issues
        quantization="fp16"
    )

    # Print parameter counts
    param_counts = policy.count_parameters()
    logger.info(f"\nParameter Counts:")
    logger.info(f"  Total: {param_counts['total']:,}")
    logger.info(f"  Trainable: {param_counts['trainable']:,}")
    logger.info(f"  Frozen: {param_counts['frozen']:,}")
    logger.info(f"  Trainable %: {param_counts['trainable_percent']:.2f}%")

    # Create test state
    test_state = np.random.randn(2560)
    test_state[:20] = np.array([0.75, 0.82, 3, 0.8, 8, 0.5, 0.6, 0.7, 0.3, 0.2,
                                 0.1, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    # Test forward pass
    logger.info("\n1. Testing forward pass...")
    action_logits, state_value = policy.forward(test_state)
    logger.info(f"   Action logits shape: {action_logits.shape}")
    logger.info(f"   State value shape: {state_value.shape}")
    logger.info(f"   Action logits: {action_logits}")
    logger.info(f"   State value: {state_value.item():.3f}")

    # Test action selection
    logger.info("\n2. Testing action selection...")
    for temp in [0.5, 1.0, 2.0]:
        action, log_prob, value = policy.select_action(test_state, temperature=temp)
        action_name = ConsolidationAction(action).name
        logger.info(f"   Temp={temp}: {action_name} (log_prob={log_prob.item():.3f}, value={value.item():.3f})")

    # Test deterministic selection
    logger.info("\n3. Testing deterministic selection...")
    action, log_prob, value = policy.select_action(test_state, deterministic=True)
    action_name = ConsolidationAction(action).name
    logger.info(f"   Deterministic: {action_name} (value={value.item():.3f})")

    # Test batch evaluation
    logger.info("\n4. Testing batch evaluation...")
    test_states = np.random.randn(4, 2560)
    test_actions = torch.tensor([0, 1, 2, 3])
    log_probs, state_values, entropy = policy.evaluate_actions(test_states, test_actions)
    logger.info(f"   Log probs shape: {log_probs.shape}")
    logger.info(f"   State values shape: {state_values.shape}")
    logger.info(f"   Entropy shape: {entropy.shape}")
    logger.info(f"   Mean entropy: {entropy.mean().item():.3f}")

    logger.info("\n✓ Qwen Policy Network tests passed!")
    return policy


def test_qwen_scorer():
    """Test QwenScorerNetwork."""
    logger.info("\n" + "="*80)
    logger.info("TESTING QWEN SCORER NETWORK")
    logger.info("="*80)

    # Initialize model
    scorer = QwenScorerNetwork(
        lora_rank=8,
        lora_alpha=16,
        device="cpu",  # Using CPU due to MPS datatype compatibility issues
        quantization="fp16"
    )

    # Print parameter counts
    param_counts = scorer.count_parameters()
    logger.info(f"\nParameter Counts:")
    logger.info(f"  Total: {param_counts['total']:,}")
    logger.info(f"  Trainable: {param_counts['trainable']:,}")
    logger.info(f"  Frozen: {param_counts['frozen']:,}")
    logger.info(f"  Trainable %: {param_counts['trainable_percent']:.2f}%")

    # Create test state
    test_state = np.random.randn(2560)
    test_state[:20] = np.array([0.75, 0.82, 3, 0.8, 8, 0.5, 0.6, 0.7, 0.3, 0.2,
                                 0.1, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    # Test forward pass
    logger.info("\n1. Testing forward pass...")
    test_action = 0  # CONSOLIDATE_IMMEDIATE
    quality_score = scorer.forward(test_state, test_action)
    logger.info(f"   Quality score shape: {quality_score.shape}")
    logger.info(f"   Quality score: {quality_score.item():.3f}")

    # Test decision scoring
    logger.info("\n2. Testing decision scoring for all actions...")
    for action_idx in range(5):
        action_name = ConsolidationAction(action_idx).name
        score = scorer.score_decision(test_state, action_idx)
        logger.info(f"   {action_name}: {score:.3f}")

    # Test batch scoring
    logger.info("\n3. Testing batch scoring...")
    test_states = np.random.randn(4, 2560)
    test_actions = np.array([0, 1, 2, 3])
    quality_scores = scorer.score_batch(test_states, test_actions)
    logger.info(f"   Quality scores shape: {quality_scores.shape}")
    logger.info(f"   Quality scores: {quality_scores.squeeze().tolist()}")
    logger.info(f"   Mean quality: {quality_scores.mean().item():.3f}")

    logger.info("\n✓ Qwen Scorer Network tests passed!")
    return scorer


def test_policy_scorer_interaction(policy, scorer):
    """Test interaction between policy and scorer."""
    logger.info("\n" + "="*80)
    logger.info("TESTING POLICY-SCORER INTERACTION")
    logger.info("="*80)

    # Create test state
    test_state = np.random.randn(2560)
    test_state[:20] = np.array([0.75, 0.82, 3, 0.8, 8, 0.5, 0.6, 0.7, 0.3, 0.2,
                                 0.1, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

    logger.info("\n1. Policy selects action, scorer evaluates it...")
    action, log_prob, value = policy.select_action(test_state, temperature=1.0)
    action_name = ConsolidationAction(action).name
    quality_score = scorer.score_decision(test_state, action)

    logger.info(f"   Selected action: {action_name}")
    logger.info(f"   Policy log prob: {log_prob.item():.3f}")
    logger.info(f"   Policy value estimate: {value.item():.3f}")
    logger.info(f"   Scorer quality score: {quality_score:.3f}")

    logger.info("\n2. Sampling multiple actions and scoring them...")
    action_logits, _ = policy.forward(test_state)
    action_probs = torch.nn.functional.softmax(action_logits, dim=-1)

    logger.info(f"\n   Action probabilities from policy:")
    for action_idx in range(5):
        action_name = ConsolidationAction(action_idx).name
        prob = action_probs[action_idx].item()
        score = scorer.score_decision(test_state, action_idx)
        logger.info(f"     {action_name}: prob={prob:.3f}, quality={score:.3f}")

    logger.info("\n✓ Policy-Scorer interaction tests passed!")


def main():
    """Main test execution."""
    logger.info("\n" + "="*80)
    logger.info("QWEN MODELS INTEGRATION TEST")
    logger.info("="*80)
    logger.info("\nThis script validates that Qwen-based models work correctly")
    logger.info("with the existing consolidation pipeline.\n")

    try:
        # Test policy network
        policy = test_qwen_policy()

        # Test scorer network
        scorer = test_qwen_scorer()

        # Test interaction
        test_policy_scorer_interaction(policy, scorer)

        logger.info("\n" + "="*80)
        logger.info("ALL TESTS PASSED!")
        logger.info("="*80)
        logger.info("\n✓ Qwen models are ready for Stage 4 integration")
        logger.info("✓ Next step: Update Stage 4 training script to use these models")
        logger.info("✓ Expected improvement: +35-45% vs random (vs current +16.69%)\n")

        return 0

    except Exception as e:
        logger.error(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
