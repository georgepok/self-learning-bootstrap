# Qwen2.5 Integration Transition Plan
# Self-Learning Bootstrap System Architectural Redesign

**Document Version:** 1.0
**Created:** 2025-10-29
**Status:** Planning Phase

---

## Executive Summary

This document outlines the comprehensive plan to transition the Self-Learning Bootstrap System from custom MLP-based networks to LoRA-adapted Qwen2.5-3B-Instruct foundation models.

### Current Architecture

- **Policy Network**: Custom 3-layer MLP (~1.3M parameters)
- **Scorer Network**: Custom 5-layer MLP (~1.5M parameters) with LoRA adapters (not saved)
- **Qwen2.5 Role**: Only used for embedding extraction (2048-dim vectors)

### Target Architecture

- **Policy Network**: LoRA-adapted Qwen2.5-3B (~3B base + 2-4M LoRA parameters)
- **Scorer Network**: LoRA-adapted Qwen2.5-3B (~3B base + 2-4M LoRA parameters)
- **Full Model Utilization**: Leverage pre-trained semantic understanding, not just embeddings

### Expected Benefits

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| Quality Score | 0.6496 ± 0.089 | 0.75-0.80 | +15-23% |
| vs Random | +16.69% | +35-45% | 2x better |
| Parameters (trainable) | ~2.8M | ~4-8M LoRA | More efficient |
| Semantic Understanding | Limited | Strong | Pre-training transfer |

---

## 1. Current System Analysis

### 1.1 Current Policy Network Architecture

**File:** `src/consolidation_policy.py`

```python
class ConsolidationPolicy(nn.Module):
    """Current MLP-based policy."""

    Components:
    - State encoder: Linear(2560 → 512) + LayerNorm + GELU
    - Policy head: 3 hidden layers (512 → 512 → 512 → 5)
    - Value head: 3 hidden layers (512 → 512 → 512 → 1)

    Input: 2560 dimensions
    - Pattern embedding: 2048 dims (from Qwen)
    - Stability features: 512 dims

    Output:
    - Action logits: 5 actions
    - State value: scalar

    Parameters: ~1.3M
    Training: Full backpropagation
```

**Limitations:**
- No semantic understanding of patterns
- Trained from scratch (no transfer learning)
- Limited capacity for complex reasoning
- No natural language interpretation

### 1.2 Current Scorer Network Architecture

**File:** `src/models/pytorch_scorer.py`

```python
class PyTorchConsolidationScorer(nn.Module):
    """Current MLP-based scorer."""

    Components:
    - Action embedding: Embedding(5, 64)
    - Input encoder: Linear(2126 → 512) + LayerNorm + GELU
    - Scoring head: 3 hidden layers (512 → 512 → 128 → 1)

    Input: 2126 dimensions
    - State: 2059 dims (pattern 2048 + stability 11)
    - Action embedding: 64 dims
    - Metadata: 3 dims

    Output: Quality score [0, 1]

    Parameters: ~1.5M
    Training: LoRA refinement during Stage 4
    Issue: LoRA weights NOT saved after training
```

**Limitations:**
- LoRA adapters not persisted
- No semantic understanding of decisions
- Limited generalization across tasks
- Trained from limited synthetic data

### 1.3 Current Qwen2.5 Usage

**File:** `src/local_model_client.py`

```python
class LocalModelClient:
    """Qwen2.5-3B used ONLY for embeddings."""

    Model: Qwen/Qwen2.5-3B-Instruct
    Hidden size: 2048 dimensions
    Quantization: float16 (4-bit optional)
    Device: MPS (Apple Silicon)

    Used for:
    ✓ Extract 2048-dim embeddings from text
    ✓ Mean pooling of last hidden states

    NOT used for:
    ✗ Decision-making
    ✗ Scoring
    ✗ Reasoning
    ✗ Text generation
```

**Opportunity:**
Qwen2.5-3B contains extensive pre-trained knowledge about patterns, reasoning, and decision-making that we're currently NOT leveraging.

---

## 2. Proposed Architecture

### 2.1 QwenPolicyNetwork (Proposed)

**New File:** `src/models/qwen_policy.py`

```python
class QwenPolicyNetwork(nn.Module):
    """LoRA-adapted Qwen2.5 for policy decisions."""

    Base Model: Qwen/Qwen2.5-3B-Instruct
    - Pre-trained: 3B parameters (frozen)
    - Hidden size: 2048 dimensions
    - Layers: 28 transformer blocks

    LoRA Configuration:
    - Target modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    - Rank: 16 (policy needs more capacity)
    - Alpha: 32 (scaling = 2.0)
    - Dropout: 0.1
    - Trainable params: ~2-3M

    Input: Natural language description of state
    Example:
    '''
    Pattern Analysis:
    - Solution quality: 0.75
    - Stability score: 0.82
    - Revision count: 3
    - Validation tests: 8/10 passed
    - Learning type: concept_formation

    Decision: What consolidation action should be taken?
    Options: CONSOLIDATE_IMMEDIATE, TEST_MORE, GENERATE_VALIDATION,
             MARK_EPHEMERAL, DISCARD
    '''

    Output:
    - Action logits: 5 actions (from classification head)
    - State value: scalar (from value head)

    Architecture:
    1. Tokenize state description
    2. Pass through LoRA-adapted Qwen2.5
    3. Extract [CLS] or last token representation
    4. Project to action logits (Linear 2048 → 5)
    5. Project to value estimate (Linear 2048 → 1)
```

**Benefits:**
- Understands semantic meaning of patterns
- Leverages pre-trained reasoning capabilities
- Can generalize to new task types
- Efficient training (only ~2-3M params)

### 2.2 QwenScorerNetwork (Proposed)

**New File:** `src/models/qwen_scorer.py`

```python
class QwenScorerNetwork(nn.Module):
    """LoRA-adapted Qwen2.5 for quality scoring."""

    Base Model: Qwen/Qwen2.5-3B-Instruct
    - Pre-trained: 3B parameters (frozen)
    - Hidden size: 2048 dimensions

    LoRA Configuration:
    - Target modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    - Rank: 8 (scorer needs less capacity)
    - Alpha: 16 (scaling = 2.0)
    - Dropout: 0.1
    - Trainable params: ~1-2M

    Input: Natural language description of decision
    Example:
    '''
    Evaluate this consolidation decision:

    Pattern:
    - Solution: "def fibonacci(n): return n if n <= 1 else fib(n-1) + fib(n-2)"
    - Quality: 0.75
    - Stability: 0.82
    - Learning type: algorithmic_pattern

    Proposed Action: CONSOLIDATE_IMMEDIATE

    Reasoning: High quality and stability, ready for consolidation.

    Score this decision's quality [0-1]:
    '''

    Output: Quality score [0, 1] (from regression head)

    Architecture:
    1. Tokenize decision description
    2. Pass through LoRA-adapted Qwen2.5
    3. Extract [CLS] or mean pooled representation
    4. Project to quality score (Linear 2048 → 1 → Sigmoid)
```

**Benefits:**
- Understands context of decisions
- Can reason about consolidation quality
- Learns from empirical outcomes
- Independent from policy (prevents reward hacking)

### 2.3 State-to-Text Formatting

**New File:** `src/models/state_formatter.py`

```python
class StateFormatter:
    """Convert numerical state vectors to natural language."""

    @staticmethod
    def format_policy_state(state: np.ndarray) -> str:
        """Format state for policy network input."""

        # Extract components
        pattern_embedding = state[:2048]  # Qwen embedding
        stability_features = state[2048:2560]  # 512 stability metrics

        # Decode stability features (example)
        quality = stability_features[0]
        stability = stability_features[1]
        revision_count = int(stability_features[2])
        # ... extract all relevant features

        # Format as natural language
        text = f"""Pattern Analysis:
- Solution quality: {quality:.2f}
- Stability score: {stability:.2f}
- Revision count: {revision_count}
- Learning type: {learning_type}

What consolidation action should be taken?
Options: CONSOLIDATE_IMMEDIATE, TEST_MORE, GENERATE_VALIDATION,
         MARK_EPHEMERAL, DISCARD"""

        return text

    @staticmethod
    def format_scorer_state(state: np.ndarray, action: int) -> str:
        """Format decision for scorer network input."""

        # Extract components and action name
        action_name = ConsolidationAction(action).name

        # Format decision description
        text = f"""Evaluate this consolidation decision:

Pattern: [details]
Proposed Action: {action_name}
Reasoning: [extracted from state]

Score this decision's quality [0-1]:"""

        return text
```

---

## 3. Implementation Phases

### Phase 1: Foundation (Week 1)

**Objective:** Create core Qwen-based model classes

**Tasks:**
1. Implement `src/models/qwen_policy.py`
   - QwenPolicyNetwork class
   - LoRA adapter integration
   - Action and value heads
   - State-to-text conversion

2. Implement `src/models/qwen_scorer.py`
   - QwenScorerNetwork class
   - LoRA adapter integration
   - Quality scoring head
   - Decision-to-text conversion

3. Implement `src/models/state_formatter.py`
   - StateFormatter utility class
   - Policy state formatting
   - Scorer state formatting
   - Feature extraction helpers

4. Create unit tests
   - Test model initialization
   - Test LoRA injection
   - Test forward passes
   - Test text formatting

**Success Criteria:**
- ✓ All classes instantiate correctly
- ✓ LoRA adapters inject properly
- ✓ Forward passes produce correct output shapes
- ✓ Text formatting generates valid prompts
- ✓ Models load/save successfully

**Estimated Time:** 3-4 days

### Phase 2: Training Integration (Week 2)

**Objective:** Modify Stage 4 training for Qwen models

**Tasks:**
1. Update `experiments/stage4_training_grpo_with_refinement.py`
   - Replace ConsolidationPolicy with QwenPolicyNetwork
   - Replace PyTorchConsolidationScorer with QwenScorerNetwork
   - Update state preprocessing pipeline
   - Modify GRPO loop for text inputs
   - Add LoRA state saving/loading

2. Create standalone training script
   - `experiments/train_qwen_policy.py`
   - Simplified training loop for testing
   - Quick iteration on small datasets

3. Implement model offloading (if needed)
   - Load policy to MPS, run inference
   - Offload policy, load scorer to MPS
   - Optimize memory usage

4. Update checkpoint saving
   - Save policy LoRA weights
   - Save scorer LoRA weights separately
   - Save training metrics
   - Include merged weight option

**Success Criteria:**
- ✓ Training runs without OOM errors
- ✓ LoRA weights update during training
- ✓ Checkpoints save correctly
- ✓ Can resume training from checkpoint
- ✓ Memory usage < 32GB

**Estimated Time:** 4-5 days

### Phase 3: Evaluation (Week 3)

**Objective:** Compare Qwen models vs MLP baseline

**Tasks:**
1. Train Qwen models on same data
   - 840 training episodes
   - 180 validation episodes
   - Same hyperparameters as baseline

2. Run demonstrations
   - 100 test episodes
   - Compare quality scores
   - Analyze action distributions
   - Measure inference speed

3. Ablation studies
   - Qwen policy + MLP scorer
   - MLP policy + Qwen scorer
   - Both Qwen vs both MLP

4. Generate comparison report
   - Quality improvements
   - Training efficiency
   - Memory usage
   - Inference speed

**Success Criteria:**
- ✓ Quality score > 0.75 (vs 0.65 baseline)
- ✓ Improvement vs random > 35% (vs 16.69% baseline)
- ✓ Training converges in similar time
- ✓ Inference speed acceptable (< 2x slower)

**Estimated Time:** 5-6 days

### Phase 4: Optimization (Week 4)

**Objective:** Optimize performance and deployment

**Tasks:**
1. Hyperparameter tuning
   - LoRA rank (8, 16, 32)
   - LoRA alpha (16, 32, 64)
   - Learning rate sweep
   - Batch size optimization

2. Merge LoRA weights for deployment
   - Create `experiments/merge_qwen_lora.py`
   - Merge policy LoRA → base model
   - Merge scorer LoRA → base model
   - Verify equivalence

3. Quantization experiments
   - Test 4-bit quantization
   - Measure quality degradation
   - Optimize for M-series hardware

4. Create deployment guide
   - Document best configurations
   - Include merged model usage
   - Provide example scripts

**Success Criteria:**
- ✓ Optimal hyperparameters identified
- ✓ Merged models produce identical outputs
- ✓ Quantization maintains > 95% quality
- ✓ Documentation complete

**Estimated Time:** 5-6 days

---

## 4. Risk Assessment and Mitigation

### 4.1 Memory Constraints

**Risk:** Loading two 3B models simultaneously may exceed available memory.

**Mitigation Strategies:**
1. **Model Offloading:** Load policy, run inference, offload; then load scorer
2. **4-bit Quantization:** Reduce memory footprint from 6GB to 2GB per model
3. **Sequential Processing:** Process smaller batches
4. **Gradient Checkpointing:** Reduce activation memory during training

**Validation:** Test on 32GB M1 Max system before full training.

### 4.2 Training Speed

**Risk:** Qwen models may be significantly slower than MLP baseline.

**Expected Impact:**
- MLP forward pass: ~5ms
- Qwen forward pass: ~50-100ms (10-20x slower)
- Per epoch time: 10 minutes → 1-2 hours

**Mitigation Strategies:**
1. **Smaller batch sizes:** Reduce per-step overhead
2. **MPS optimization:** Ensure Metal acceleration works properly
3. **Early stopping:** Monitor validation metrics closely
4. **Parallel data loading:** Preprocess text formatting

**Validation:** Run pilot training on 100 episodes, measure time/epoch.

### 4.3 Text Formatting Quality

**Risk:** Poor state-to-text conversion may confuse model or lose information.

**Mitigation Strategies:**
1. **Iterative refinement:** Test multiple prompt formats
2. **Human evaluation:** Review samples for clarity
3. **Ablation study:** Test different formatting strategies
4. **Include numerical data:** Ensure critical features are represented

**Validation:** Compare different formatting approaches on validation set.

### 4.4 Overfitting to Synthetic Data

**Risk:** Models may overfit to synthetic episode patterns.

**Current Data:**
- 840 training episodes (synthetic)
- 180 validation episodes (synthetic)
- Limited diversity in learning types

**Mitigation Strategies:**
1. **Data augmentation:** Generate more diverse episodes
2. **Stronger regularization:** Increase LoRA dropout
3. **Early stopping:** Stop when validation plateaus
4. **Cross-domain testing:** Test on different task types

**Validation:** Monitor train/val gap during training.

### 4.5 Scorer Independence

**Risk:** Qwen scorer may learn to predict policy preferences (reward hacking).

**Mitigation Strategies:**
1. **Independence validation:** Measure correlation between policy and scorer outputs
2. **Separate LoRA weights:** Ensure no weight sharing
3. **Empirical outcome training:** Scorer learns from real results, not policy
4. **Regular monitoring:** Check correlation metrics during training

**Validation:** Compute policy-scorer correlation every refinement interval.

---

## 5. Resource Requirements

### 5.1 Hardware

**Minimum Requirements:**
- **RAM:** 32GB (for model offloading)
- **GPU:** Apple Silicon M1 Max or better (16GB+ unified memory)
- **Storage:** 20GB for models + checkpoints

**Recommended:**
- **RAM:** 64GB (for simultaneous model loading)
- **GPU:** M2 Ultra or M3 Max (32GB+ unified memory)
- **Storage:** 50GB for experiments

### 5.2 Software Dependencies

**New Packages:**
```bash
pip install transformers==4.38.0  # Hugging Face transformers
pip install peft==0.8.2           # LoRA adapters
pip install accelerate==0.27.0    # Model offloading
pip install bitsandbytes==0.42.0  # 4-bit quantization (optional)
```

**Updated Packages:**
```bash
pip install torch==2.2.0          # Latest PyTorch with MPS support
```

### 5.3 Time Estimates

| Phase | Duration | Parallel Work Possible? |
|-------|----------|------------------------|
| Phase 1: Foundation | 3-4 days | No (sequential) |
| Phase 2: Training Integration | 4-5 days | Partial (testing while coding) |
| Phase 3: Evaluation | 5-6 days | Yes (multiple experiments) |
| Phase 4: Optimization | 5-6 days | Yes (parallel hyperparameter tuning) |
| **Total** | **17-21 days** | |

**Critical Path:** Phase 1 → Phase 2 → Phase 3 → Phase 4

---

## 6. Testing and Validation Plan

### 6.1 Unit Tests

**File:** `tests/test_qwen_models.py`

```python
def test_qwen_policy_initialization():
    """Test QwenPolicyNetwork initialization."""
    model = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    assert model.base_model is not None
    assert len(model.lora_modules) > 0

def test_qwen_policy_forward():
    """Test forward pass."""
    model = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    state = np.random.randn(2560)
    action_logits, state_value = model(state)
    assert action_logits.shape == (5,)
    assert state_value.shape == (1,)

def test_state_formatting():
    """Test state-to-text conversion."""
    state = np.random.randn(2560)
    text = StateFormatter.format_policy_state(state)
    assert "Pattern Analysis:" in text
    assert "quality:" in text
```

### 6.2 Integration Tests

**File:** `tests/test_qwen_training.py`

```python
def test_training_loop():
    """Test one training epoch."""
    # Initialize models
    policy = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    scorer = QwenScorerNetwork(lora_rank=8, lora_alpha=16)

    # Load small dataset
    episodes = load_episodes("data/synthetic_patterns.json")[:10]

    # Run one epoch
    trainer.train_epoch(policy, scorer, episodes)

    # Check loss decreases
    assert final_loss < initial_loss

def test_checkpoint_saving():
    """Test checkpoint save/load."""
    policy = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)

    # Save checkpoint
    save_checkpoint(policy, "test_checkpoint.pt")

    # Load checkpoint
    loaded_policy = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    load_checkpoint(loaded_policy, "test_checkpoint.pt")

    # Verify weights match
    assert torch.allclose(
        policy.action_head.weight,
        loaded_policy.action_head.weight
    )
```

### 6.3 Performance Benchmarks

**File:** `tests/benchmark_qwen.py`

```python
def benchmark_inference_speed():
    """Measure inference latency."""
    model = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    state = np.random.randn(2560)

    # Warmup
    for _ in range(10):
        model(state)

    # Benchmark
    times = []
    for _ in range(100):
        start = time.time()
        model(state)
        times.append(time.time() - start)

    print(f"Mean inference time: {np.mean(times)*1000:.2f}ms")
    print(f"Std inference time: {np.std(times)*1000:.2f}ms")

def benchmark_memory_usage():
    """Measure peak memory consumption."""
    import tracemalloc

    tracemalloc.start()

    # Load models
    policy = QwenPolicyNetwork(lora_rank=16, lora_alpha=32)
    scorer = QwenScorerNetwork(lora_rank=8, lora_alpha=16)

    current, peak = tracemalloc.get_traced_memory()
    print(f"Peak memory: {peak / 1024**3:.2f} GB")

    tracemalloc.stop()
```

### 6.4 Validation Metrics

**Monitor During Training:**
- Policy loss (GRPO objective)
- Scorer loss (MSE on outcomes)
- Validation quality score
- Policy-scorer correlation
- Action distribution entropy
- KL divergence from initial policy

**Thresholds for Success:**
- Validation quality > 0.75
- Policy-scorer correlation < 0.3
- Action entropy > 1.0 (diversity)
- KL divergence < 0.5 (stability)

---

## 7. Rollback Strategy

### 7.1 Backward Compatibility

**Maintain Original Models:**
- Keep `src/consolidation_policy.py` (MLP policy)
- Keep `src/models/pytorch_scorer.py` (MLP scorer)
- Store checkpoints separately:
  - `models/stage4_mlp_baseline.pt`
  - `models/stage4_qwen_experimental.pt`

### 7.2 Rollback Triggers

**Trigger rollback if:**
1. Qwen models fail to converge after 2x expected epochs
2. Quality score < 0.60 (worse than MLP baseline 0.65)
3. Memory usage exceeds 64GB consistently
4. Training time > 5x slower than MLP
5. Critical bugs prevent proper evaluation

### 7.3 Rollback Process

1. **Stop current training**
2. **Archive experimental code:**
   ```bash
   git checkout -b qwen-experiment-archive
   git commit -am "Archive Qwen experiment"
   git checkout main
   ```
3. **Revert to MLP baseline:**
   ```bash
   git revert <qwen-commits>
   ```
4. **Document findings:**
   - What worked
   - What didn't work
   - Lessons learned
   - Recommended next steps

### 7.4 Hybrid Approach

If partial success:
- **Keep Qwen policy** if it outperforms MLP policy
- **Keep MLP scorer** if Qwen scorer underperforms
- **Mix and match** based on ablation results

---

## 8. Success Metrics

### 8.1 Primary Metrics

| Metric | Current (MLP) | Target (Qwen) | Threshold for Success |
|--------|---------------|---------------|----------------------|
| Mean Quality | 0.6496 | 0.75-0.80 | > 0.70 |
| vs Random | +16.69% | +35-45% | > +25% |
| vs Heuristic | +24.09% | +45-55% | > +35% |

### 8.2 Secondary Metrics

| Metric | Current (MLP) | Target (Qwen) | Acceptable Range |
|--------|---------------|---------------|------------------|
| Training Time | ~2 hours | ~4-8 hours | < 12 hours |
| Inference Speed | ~5ms | ~50-100ms | < 200ms |
| Memory Usage | ~4GB | ~12-16GB | < 32GB |
| Model Size | ~10MB | ~100-200MB | < 500MB |

### 8.3 Qualitative Assessment

**Evaluate:**
- Does policy make sensible decisions?
- Can it explain reasoning (via attention analysis)?
- Does it generalize to new task types?
- Is action distribution more nuanced?

---

## 9. Timeline

### Week 1: Foundation
- **Days 1-2:** Implement QwenPolicyNetwork + unit tests
- **Day 3:** Implement QwenScorerNetwork + unit tests
- **Day 4:** Implement StateFormatter + integration tests

### Week 2: Training Integration
- **Days 5-6:** Update Stage 4 training script
- **Day 7:** Test training loop on small dataset
- **Days 8-9:** Debug and optimize

### Week 3: Evaluation
- **Days 10-11:** Full training run
- **Days 12-13:** Run demonstrations and collect metrics
- **Days 14-15:** Ablation studies

### Week 4: Optimization
- **Days 16-17:** Hyperparameter tuning
- **Day 18:** LoRA weight merging
- **Days 19-20:** Quantization experiments
- **Day 21:** Final report and documentation

**Milestone Reviews:** End of each week

---

## 10. Next Immediate Steps

### Step 1: Install Dependencies (Today)

```bash
pip install transformers==4.38.0 peft==0.8.2 accelerate==0.27.0
```

### Step 2: Create QwenPolicyNetwork (Day 1)

**File:** `src/models/qwen_policy.py`

**Implementation order:**
1. Class structure and initialization
2. LoRA adapter injection
3. Forward pass with text input
4. Action and value heads
5. State-to-text conversion

### Step 3: Create QwenScorerNetwork (Day 2)

**File:** `src/models/qwen_scorer.py`

**Implementation order:**
1. Class structure and initialization
2. LoRA adapter injection
3. Forward pass with text input
4. Quality scoring head
5. Decision-to-text conversion

### Step 4: Unit Tests (Day 3)

**File:** `tests/test_qwen_models.py`

**Test coverage:**
- Model initialization
- LoRA injection
- Forward passes
- Text formatting
- Save/load checkpoints

---

## 11. Documentation Updates

### Files to Update

1. **README.md**
   - Add Qwen2.5 integration section
   - Update architecture diagram
   - Add new dependencies

2. **docs/ARCHITECTURE.md**
   - Document Qwen-based policy and scorer
   - Update system flow diagram
   - Add LoRA configuration details

3. **docs/TRAINING.md**
   - Update Stage 4 training instructions
   - Add Qwen-specific hyperparameters
   - Include memory optimization tips

4. **docs/LORA_WEIGHT_MERGING.md**
   - Add Qwen LoRA merging instructions
   - Update with new model paths
   - Add verification procedures

---

## 12. Communication Plan

### Stakeholder Updates

**Weekly Progress Reports:**
- Summary of completed tasks
- Metrics and performance data
- Challenges and solutions
- Next week's goals

**Milestone Demos:**
- End of Week 1: Show model initialization
- End of Week 2: Show training loop working
- End of Week 3: Show performance improvements
- End of Week 4: Final presentation

---

## 13. Conclusion

This transition plan provides a comprehensive roadmap for upgrading the Self-Learning Bootstrap System from custom MLP networks to LoRA-adapted Qwen2.5 foundation models.

**Key Benefits:**
- Leverage pre-trained semantic understanding
- Improve decision quality by 15-23%
- Enable better generalization across task types
- Maintain parameter efficiency through LoRA

**Key Risks:**
- Memory constraints (mitigated by offloading)
- Training speed (acceptable 2-4x slowdown)
- Text formatting quality (iterative refinement)

**Timeline:** 17-21 days (3-4 weeks)

**Go/No-Go Decision Point:** End of Week 2
- If training loop works and converges, proceed to Phase 3
- If critical issues arise, execute rollback strategy

---

**Approved by:** [Pending]
**Start Date:** [Pending]
**Expected Completion:** [Pending]

---

## Appendix A: File Structure

```
src/models/
├── qwen_policy.py              # NEW: LoRA-adapted Qwen policy
├── qwen_scorer.py              # NEW: LoRA-adapted Qwen scorer
├── state_formatter.py          # NEW: State-to-text utilities
├── lora_utils.py               # NEW: LoRA management utilities
├── consolidation_policy.py     # EXISTING: MLP baseline (keep)
├── pytorch_scorer.py           # EXISTING: MLP baseline (keep)
└── hybrid_scorer_refinement.py # EXISTING: Scorer refinement logic

experiments/
├── stage4_training_qwen.py     # NEW: Modified Stage 4 for Qwen
├── train_qwen_policy.py        # NEW: Standalone Qwen training
├── merge_qwen_lora.py          # NEW: Merge LoRA weights
├── benchmark_qwen.py           # NEW: Performance benchmarking
└── stage4_training_grpo_with_refinement.py  # EXISTING: MLP training

tests/
├── test_qwen_models.py         # NEW: Unit tests
└── test_qwen_training.py       # NEW: Integration tests

docs/
├── QWEN_TRANSITION_PLAN.md     # THIS DOCUMENT
├── QWEN_IMPLEMENTATION_GUIDE.md # NEW: Implementation details
└── LORA_WEIGHT_MERGING.md      # EXISTING: LoRA merge docs

models/
├── stage4_mlp_baseline.pt      # EXISTING: MLP checkpoint
├── stage4_qwen_policy_lora.pt  # NEW: Qwen policy LoRA
├── stage4_qwen_scorer_lora.pt  # NEW: Qwen scorer LoRA
└── stage4_qwen_merged.pt       # NEW: Merged deployment model
```

## Appendix B: References

- **LoRA Paper:** "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
- **GRPO Background:** Group Relative Policy Optimization techniques
- **Qwen2.5 Documentation:** https://github.com/QwenLM/Qwen2.5
- **PEFT Library:** https://github.com/huggingface/peft
- **Transformers Library:** https://github.com/huggingface/transformers

---

**END OF TRANSITION PLAN**
