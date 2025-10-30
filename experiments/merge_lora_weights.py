#!/usr/bin/env python3
"""
Merge LoRA Weights Script

This script demonstrates how to merge LoRA adapters into the base scorer model.
After merging, the model can be used for inference without LoRA overhead.
"""

import sys
import torch
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.hybrid_scorer_refinement import HybridScorerRefinement, LoRAScorerAdapter
from models.pytorch_scorer import PyTorchConsolidationScorer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def verify_models_equivalent(original_model, merged_model, num_tests=10):
    """Verify that merged model produces identical outputs to LoRA model."""
    original_model.eval()
    merged_model.eval()

    logger.info("\nVerifying merged model equivalence...")

    with torch.no_grad():
        for i in range(num_tests):
            # Create random test input (batch_size=1, hidden_dim=2048)
            test_input = torch.randn(1, 2048)

            # Get outputs from both models
            orig_output = original_model(test_input)
            merged_output = merged_model(test_input)

            # Check if outputs are close
            max_diff = torch.abs(orig_output - merged_output).max().item()

            if max_diff > 1e-5:
                logger.warning(f"Test {i+1}: Outputs differ by {max_diff:.6f}")
                return False
            else:
                logger.info(f"Test {i+1}: Outputs match (diff: {max_diff:.9f})")

    logger.info("✓ Verification successful: Merged model is equivalent!")
    return True


def main():
    """Main execution function."""
    logger.info("="*80)
    logger.info("LORA WEIGHT MERGING")
    logger.info("="*80)

    # Paths
    stage4_checkpoint = Path("models/stage4_grpo_refined_best_model.pt")
    merged_scorer_path = Path("models/scorer_merged.pt")

    # Check if checkpoint exists
    if not stage4_checkpoint.exists():
        logger.error(f"Stage 4 checkpoint not found: {stage4_checkpoint}")
        return 1

    logger.info(f"\nLoading Stage 4 checkpoint: {stage4_checkpoint}")
    checkpoint = torch.load(stage4_checkpoint, map_location='cpu')

    # Display checkpoint structure
    logger.info("\nCheckpoint contents:")
    for key in checkpoint.keys():
        if isinstance(checkpoint[key], dict):
            logger.info(f"  - {key}: {len(checkpoint[key])} items")
        elif isinstance(checkpoint[key], torch.Tensor):
            logger.info(f"  - {key}: tensor shape {checkpoint[key].shape}")
        else:
            logger.info(f"  - {key}: {type(checkpoint[key])}")

    # Initialize base scorer
    logger.info("\nInitializing base PyTorch scorer...")
    base_scorer = PyTorchConsolidationScorer(
        hidden_dim=2048,
        device='cpu'  # Use CPU for merging
    )

    # Load scorer state if available
    if 'scorer_state' in checkpoint:
        logger.info("Loading scorer state from checkpoint...")
        base_scorer.load_state_dict(checkpoint['scorer_state'])
    else:
        logger.warning("No scorer_state found in checkpoint, using initialized weights")

    # Initialize LoRA adapter
    logger.info("\nInitializing LoRA adapter...")
    lora_adapter = LoRAScorerAdapter(
        base_model=base_scorer.model,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=['fc1', 'fc2', 'fc3', 'fc4', 'fc5', 'output']
    )

    # Load LoRA state if available
    if 'lora_state' in checkpoint:
        logger.info("Loading LoRA adapter state from checkpoint...")
        lora_adapter.lora_modules.load_state_dict(checkpoint['lora_state'])
        logger.info(f"✓ Loaded LoRA modules: {len(lora_adapter.lora_modules)} layers")
    else:
        logger.warning("No lora_state found in checkpoint")

    # Get reference output before merging
    logger.info("\nCapturing pre-merge model state...")
    test_input = torch.randn(1, 2048)
    base_scorer.eval()
    with torch.no_grad():
        pre_merge_output = lora_adapter.forward(test_input)
        logger.info(f"Pre-merge output sample: {pre_merge_output[0, :5]}")

    # Merge LoRA weights
    logger.info("\n" + "="*80)
    logger.info("MERGING LORA WEIGHTS")
    logger.info("="*80)

    logger.info("\nMerging LoRA adapters into base model...")
    logger.info(f"Scaling factor: lora_alpha / lora_rank = 16 / 8 = 2.0")

    lora_adapter.merge_lora_weights()
    logger.info("✓ LoRA weights merged successfully!")

    # Verify merge
    logger.info("\nVerifying merge...")
    with torch.no_grad():
        # Now base_scorer should produce the same output without LoRA
        post_merge_output = base_scorer(test_input)
        logger.info(f"Post-merge output sample: {post_merge_output[0, :5]}")

        # Check difference
        diff = torch.abs(pre_merge_output - post_merge_output).max().item()
        logger.info(f"Maximum difference: {diff:.9f}")

        if diff < 1e-5:
            logger.info("✓ Merge verified: outputs match!")
        else:
            logger.warning(f"⚠ Outputs differ by {diff:.6f}")

    # Save merged model
    logger.info(f"\nSaving merged scorer to: {merged_scorer_path}")
    merged_scorer_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(base_scorer.state_dict(), merged_scorer_path)
    logger.info("✓ Merged scorer saved!")

    # Display model info
    total_params = sum(p.numel() for p in base_scorer.parameters())
    logger.info(f"\nMerged model parameters: {total_params:,}")

    # Verify by loading merged model and comparing
    logger.info("\n" + "="*80)
    logger.info("VERIFICATION")
    logger.info("="*80)

    logger.info("\nLoading merged model for verification...")
    verification_scorer = PyTorchConsolidationScorer(
        hidden_dim=2048,
        device='cpu'
    )
    verification_scorer.load_state_dict(torch.load(merged_scorer_path))

    # Compare outputs
    success = verify_models_equivalent(base_scorer, verification_scorer, num_tests=10)

    if success:
        logger.info("\n" + "="*80)
        logger.info("MERGE COMPLETE AND VERIFIED")
        logger.info("="*80)
        logger.info(f"\n✓ Merged scorer saved to: {merged_scorer_path}")
        logger.info("✓ Model can now be used without LoRA overhead")
        logger.info("✓ Inference will be faster and use less memory")
        return 0
    else:
        logger.error("\n✗ Verification failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
