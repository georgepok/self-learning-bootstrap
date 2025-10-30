# LoRA Weight Merging in the Self-Learning Bootstrap System

## Overview

This document explains how LoRA (Low-Rank Adaptation) weights work in the self-learning bootstrap system and how to merge them into the base model.

## Important Clarification

**LoRA adapters are applied to the SCORER network, NOT the policy network.**

### System Architecture

```
Stage 4 Training Components:
┌─────────────────────────────────────────────────────────────┐
│                                                               │
│  ConsolidationPolicy (Policy Network)                        │
│  ├─ fc1, fc2, fc3: Standard linear layers                    │
│  └─ Output: 5 action logits                                  │
│                                                               │
│  ↓ (produces actions)                                        │
│                                                               │
│  HybridScorerRefinement                                       │
│  ├─ PyTorchConsolidationScorer (Base Scorer)                 │
│  │  ├─ fc1, fc2, fc3, fc4, fc5, output: Linear layers        │
│  │  └─ Trained with LoRA adapters (rank=8, alpha=16)         │
│  │                                                            │
│  └─ LoRAScorerAdapter                                         │
│     └─ Injects low-rank matrices into 6 scorer layers        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### What Gets Saved in Stage 4 Checkpoint

The `models/stage4_grpo_refined_best_model.pt` checkpoint contains:

```python
{
    'epoch': int,
    'model_state_dict': dict,      # Policy network weights only
    'optimizer_state_dict': dict,  # Optimizer state
    'val_llm_score': float,        # Validation score
    'config': dict                  # Training configuration
}
```

**The LoRA-refined scorer is NOT included in this checkpoint.**

## LoRA Weight Merging Process

### How LoRA Works

LoRA adds trainable low-rank matrices A and B to existing weight matrices W:

```
Forward pass during training:
  output = W @ input + (B @ A) @ input * scaling

Where:
  - W: Frozen base weights
  - A, B: Trainable LoRA matrices
  - scaling = lora_alpha / lora_rank = 16 / 8 = 2.0
```

### Merging LoRA into Base Weights

The merge operation permanently incorporates the LoRA deltas:

```python
# From src/models/hybrid_scorer_refinement.py:269-287

def merge_lora_weights(self):
    """Merge LoRA weights back into base model."""
    scaling = self.lora_alpha / self.lora_rank  # 16 / 8 = 2.0

    for sanitized_name, lora_module in self.lora_modules.items():
        # Get base model layer
        original_name = self.module_name_mapping[sanitized_name]
        base_module = dict(self.base_model.named_modules())[original_name]

        if isinstance(base_module, nn.Linear):
            # Extract LoRA matrices
            lora_A = lora_seq[1].weight  # [rank, in_features]
            lora_B = lora_seq[2].weight  # [out_features, rank]

            # Compute delta: ΔW = (B @ A) * scaling
            delta_W = (lora_B @ lora_A) * scaling

            # Merge: W' = W + ΔW
            base_module.weight.data += delta_W

            logger.info(f"Merged LoRA weights for {original_name}")
```

After merging:
- The base model contains the adapted weights
- LoRA modules can be discarded
- Inference is faster (no extra matrix multiplications)
- Model size is smaller (no separate LoRA parameters)

## Current Implementation Gap

### What Happens During Training

During Stage 4 training (`experiments/stage4_training_grpo_with_refinement.py`):

1. **Policy network** is trained with GRPO
2. **Scorer network** provides rewards with LoRA adapters active
3. At `refinement_interval` (every 2 epochs), scorer is refined using collected outcomes
4. Training continues with updated scorer
5. **Only the policy weights are saved** at the end

### What's Missing

The scorer with LoRA adapters is **not persisted** after training completes. This means:

- The refined scorer is lost when training ends
- Subsequent demonstrations use a fresh scorer (no LoRA)
- The LoRA refinement benefits are not carried forward

## How to Save and Merge the LoRA-Refined Scorer

### Option 1: Save Scorer Separately During Training

Modify `experiments/stage4_training_grpo_with_refinement.py` to save the scorer:

```python
# After line 667 in stage4_training_grpo_with_refinement.py
# Add scorer checkpoint saving:

torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'scorer_state_dict': scorer.base_scorer.state_dict(),  # Add this
    'lora_state_dict': scorer.lora_adapter.lora_modules.state_dict(),  # Add this
    'optimizer_state_dict': optimizer.state_dict(),
    'val_llm_score': best_val_score,
    'config': config
}, checkpoint_path)
```

### Option 2: Save Merged Scorer After Training

At the end of training, merge and save the scorer:

```python
# Add this before final logging in stage4_training_grpo_with_refinement.py

logger.info("\n" + "=" * 80)
logger.info("MERGING AND SAVING LORA-REFINED SCORER")
logger.info("=" * 80)

# Merge LoRA weights into scorer
scorer.lora_adapter.merge_lora_weights()
logger.info("✓ LoRA weights merged into scorer")

# Save merged scorer
merged_scorer_path = checkpoint_dir / "stage4_merged_scorer.pt"
torch.save(scorer.base_scorer.state_dict(), merged_scorer_path)
logger.info(f"✓ Merged scorer saved to: {merged_scorer_path}")
```

### Option 3: Post-Training Merge Script

Create a script to load, merge, and save if LoRA state was saved:

```python
# experiments/merge_lora_scorer.py

# Load checkpoint with LoRA state
checkpoint = torch.load('models/stage4_grpo_refined_best_model.pt')

# Initialize base scorer
base_scorer = PyTorchConsolidationScorer(input_dim=2059)
base_scorer.load_state_dict(checkpoint['scorer_state_dict'])

# Initialize LoRA adapter
lora_adapter = LoRAScorerAdapter(
    base_model=base_scorer.model,
    lora_rank=8,
    lora_alpha=16
)
lora_adapter.lora_modules.load_state_dict(checkpoint['lora_state_dict'])

# Merge LoRA weights
lora_adapter.merge_lora_weights()

# Save merged scorer
torch.save(base_scorer.state_dict(), 'models/scorer_merged.pt')
```

## Benefits of Merging

1. **Performance**: Removes LoRA overhead during inference
2. **Simplicity**: Single model file instead of base + adapters
3. **Deployment**: Easier to deploy without LoRA dependencies
4. **Memory**: Smaller model size (no duplicate parameters)

## Mathematical Verification

After merging, the model should produce identical outputs:

```python
# Before merge (with LoRA)
output_before = base_scorer(state) + lora_forward(state) * scaling

# After merge
output_after = merged_scorer(state)

# Should be equal within floating-point precision:
assert torch.allclose(output_before, output_after, atol=1e-5)
```

## Next Steps

To actually benefit from LoRA refinement:

1. **Modify Stage 4 training** to save scorer + LoRA state
2. **Add merge functionality** at end of training
3. **Update demonstration script** to load merged scorer
4. **Verify equivalence** between LoRA and merged versions

## Summary

- LoRA adapters are on the **scorer**, not the policy
- Current implementation **doesn't save** the refined scorer
- Merging formula: `W' = W + (B @ A) * (alpha/rank)`
- Benefits: Faster inference, smaller models, simpler deployment
- Required: Modify training to persist scorer state

## References

- `src/models/hybrid_scorer_refinement.py:269-287` - LoRA merge implementation
- `src/models/pytorch_scorer.py` - Base scorer definition
- `experiments/stage4_training_grpo_with_refinement.py:661-667` - Checkpoint saving

---

**Note**: This document clarifies that LoRA refinement in this system targets the scorer network used for reward computation during GRPO training, not the policy network itself.
