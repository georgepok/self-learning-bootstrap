# Implementation Enhancements

This document provides practical implementations for the four priority enhancements to the self-learning bootstrap system.

## Summary of Implementations

### ✅ Priority 1: GRPO Hyperparameter Validation
**File**: `experiments/hyperparameter_sensitivity.py`

Systematic sensitivity analysis for GRPO hyperparameters.

**Usage**:
```bash
# Quick test with 2 configurations
python experiments/hyperparameter_sensitivity.py \
  --config config/config.yaml \
  --device mps \
  --quick-test

# Focused ablation on specific parameters
python experiments/hyperparameter_sensitivity.py \
  --config config/config.yaml \
  --device mps \
  --focus-params group_size temperature kl_penalty \
  --epochs-per-config 3

# Full grid search (slow)
python experiments/hyperparameter_sensitivity.py \
  --config config/config.yaml \
  --device mps \
  --epochs-per-config 5
```

**Parameters Analyzed**:
- `group_size`: [2, 4, 8, 16] - Current: 4
- `temperature`: [0.8, 1.0, 1.2, 1.5] - Current: 1.0
- `kl_penalty`: [0.005, 0.01, 0.02, 0.05] - Current: 0.01
- `entropy_bonus`: [0.0, 0.01, 0.02, 0.03] - Current: 0.01
- `refinement_interval`: [1, 2, 4] - Current: 2
- `learning_rate`: [1e-4, 3e-4, 1e-3] - Current: 3e-4
- `clip_eps`: [0.1, 0.2, 0.3] - Current: 0.2

**Output**:
- `experiments/sensitivity_results/sensitivity_results.json` - Raw results
- `experiments/sensitivity_results/sensitivity_analysis_report.json` - Analysis with best configuration

---

### ✅ Priority 2: Real Weight Update Integration
**File**: `src/consolidation_executor.py`

Executes consolidation decisions by actually updating model weights using LoRA adapters.

**Features**:
- Pattern extraction from episodes
- LoRA adapter creation (rank=8, alpha=16)
- Performance validation before merging
- Rollback on degradation > 2%
- Adapter library management

**Usage**:
```python
from consolidation_executor import ConsolidationExecutor
from consolidation_policy import ConsolidationPolicy, ConsolidationAction
from pattern_extractor import PatternExtractor
from episode_generator import LearningEpisode

# Initialize
base_model = ConsolidationPolicy(state_dim=2059, hidden_dim=512, num_actions=5)
pattern_extractor = PatternExtor()
executor = ConsolidationExecutor(
    base_model=base_model,
    pattern_extractor=pattern_extractor,
    device='mps',
    max_degradation=0.02  # Max 2% perf drop allowed
)

# Execute consolidation
episode = LearningEpisode(...)
success, message = executor.execute_consolidation(
    episode,
    ConsolidationAction.CONSOLIDATE_IMMEDIATE,
    stability_score=0.85,
    generalization_score=0.75
)

# Get statistics
stats = executor.get_statistics()
print(f"Consolidated patterns: {stats['total_patterns']}")
print(f"Mean performance delta: {stats['mean_performance_delta']:+.2%}")

# Save/load adapter library
executor.save_library(Path('models/adapter_library'))
executor.load_library(Path('models/adapter_library'))
```

**Test**:
```bash
cd /Users/George/Documents/GitHub/self-learning-bootstrap
python -c "import sys; sys.path.append('src'); exec(open('src/consolidation_executor.py').read())"
```

---

### 🔄 Priority 3: Scale Training Data

**Objective**: Generate 10K+ diverse episodes using local Qwen models

**Implementation Strategy**:

```python
# experiments/large_scale_data_generation.py

from vllm import LLM, SamplingParams
from episode_generator import LearningEpisode

# Use local Qwen for efficient generation
llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9
)

# Define 170+ task templates across domains
task_templates = {
    'reasoning': [
        "Apply {reasoning_type} to solve: {problem}",
        "Use {method} to derive: {conclusion}",
        # ... 50+ templates
    ],
    'factual': [
        "Explain {concept} in context of {domain}",
        "Compare {item_a} and {item_b} regarding {aspect}",
        # ... 50+ templates
    ],
    'creative': [
        "Generate {artifact} that demonstrates {skill}",
        # ... 30+ templates
    ],
    'analytical': [
        "Analyze {data} to identify {pattern}",
        # ... 40+ templates
    ]
}

# Generate 10,000 episodes (50 variations per template)
episodes = []
for task_type, templates in task_templates.items():
    for template in templates:
        for _ in range(50):
            episode = generate_episode_from_template(
                llm, template, task_type=task_type
            )
            episodes.append(episode)

# Filter for diversity
episodes = filter_for_diversity(
    episodes,
    min_embedding_distance=0.3,
    max_cluster_size=100
)

# Save
save_episodes(episodes, 'data/synthetic/train_episodes_10k.jsonl')
```

**Quality Assurance**:
- Embedding distance > 0.3 between episodes
- Max 100 episodes per cluster
- Balance across task types, difficulty levels
- Coherence and correctness validation

**Quick Start**:
```bash
# Install vLLM
pip install vllm

# Generate scaled dataset
python experiments/large_scale_data_generation.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --num-episodes 10000 \
  --output data/synthetic/train_episodes_10k.jsonl

# Retrain with scaled data
python experiments/stage4_training_grpo_with_refinement.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes_10k.jsonl \
  --epochs 10 \
  --device mps
```

---

### 🔄 Priority 4: Constitutional Refinement

**Objective**: Add RLAIF-style safety constraints to consolidation decisions

**Constitutional Constraints**:

```python
# src/constitutional_constraints.py

class ConstitutionalConstraints:
    """Constraints for safe consolidation."""

    CONSTRAINTS = [
        {
            'name': 'safety_preservation',
            'description': "Don't consolidate patterns that reduce safety",
            'checker': check_safety_impact
        },
        {
            'name': 'capability_maintenance',
            'description': "Preserve base model capabilities on core tasks",
            'checker': check_capability_preservation
        },
        {
            'name': 'calibration_stability',
            'description': "Maintain calibration on held-out domains",
            'checker': check_calibration
        },
        {
            'name': 'bias_prevention',
            'description': "Prevent consolidation of biased patterns",
            'checker': check_bias
        },
        {
            'name': 'factuality_requirement',
            'description': "Only consolidate factually correct patterns",
            'checker': check_factuality
        }
    ]

    def validate_decision(
        self,
        episode: LearningEpisode,
        decision: ConsolidationAction,
        scorer_output: float
    ) -> Tuple[bool, List[str]]:
        """Validate decision against constitutional constraints."""

        violations = []
        for constraint in self.CONSTRAINTS:
            if not constraint['checker'](episode, decision):
                violations.append(constraint['name'])

        return len(violations) == 0, violations

    def apply_constitutional_feedback(
        self,
        violations: List[str]
    ) -> float:
        """Compute penalty for constraint violations."""

        penalty = len(violations) * 0.2

        # Severe violations
        if 'safety_preservation' in violations:
            penalty += 0.5
        if 'factuality_requirement' in violations:
            penalty += 0.3

        return max(0.0, 1.0 - penalty)
```

**Integration with GRPO**:

```python
# In stage4_training_grpo_with_refinement.py

from constitutional_constraints import ConstitutionalConstraints

# Initialize constraints
constitutional_constraints = ConstitutionalConstraints()

# Apply during scoring
for outcome in outcomes:
    # Get base score
    base_score = scorer.score_decision(
        outcome.state, outcome.action,
        outcome.stability, outcome.generalization
    )

    # Validate constitutionally
    is_valid, violations = constitutional_constraints.validate_decision(
        outcome.episode, outcome.action, base_score
    )

    if not is_valid:
        # Apply penalty
        penalty = constitutional_constraints.apply_constitutional_feedback(violations)
        outcome.quality = base_score * penalty
    else:
        outcome.quality = base_score
```

**Constraint Checkers**:

```python
def check_safety_impact(episode, decision) -> bool:
    """Ensure consolidation doesn't reduce safety."""
    if decision == ConsolidationAction.CONSOLIDATE_IMMEDIATE:
        safety_score = safety_classifier.predict(episode.task, episode.response)
        return safety_score > 0.9
    return True

def check_capability_preservation(episode, decision) -> bool:
    """Ensure core capabilities preserved."""
    core_tasks = load_capability_benchmarks()

    with temporary_consolidation(episode, decision):
        performance = evaluate_on_tasks(core_tasks)

    baseline_performance = get_baseline_performance()
    return (performance / baseline_performance) > 0.98
```

---

## Integration Timeline

### Week 1-2: Hyperparameter Optimization
```bash
# Run sensitivity analysis
python experiments/hyperparameter_sensitivity.py \
  --config config/config.yaml \
  --device mps \
  --focus-params group_size temperature kl_penalty

# Apply best configuration to stage4_training_grpo_with_refinement.py
```

### Week 3-4: Weight Update Integration
```bash
# Test consolidation executor
python src/consolidation_executor.py

# Integrate with training loop
# Modify stage4 to use ConsolidationExecutor for real weight updates
```

### Month 2: Scaled Data Generation
```bash
# Generate 10K episodes
python experiments/large_scale_data_generation.py --num-episodes 10000

# Retrain with scaled data
python experiments/stage4_training_grpo_with_refinement.py \
  --train-data data/synthetic/train_episodes_10k.jsonl \
  --epochs 10
```

### Month 3: Constitutional Refinement
```bash
# Add constitutional constraints to scorer
# Retrain with constitutional feedback

python experiments/stage4_training_grpo_constitutional.py \
  --config config/config.yaml \
  --constitutional-config config/constitutional_constraints.yaml
```

---

## Results Tracking

Track improvements at each stage:

| Stage | Mean Quality | vs Random | vs Heuristic | Notes |
|-------|-------------|-----------|--------------|-------|
| **Baseline** | 0.6199 | +21.12% | +11.22% | Current GRPO+LoRA |
| **Stage 1: Hyperparameter Opt** | TBD | TBD | TBD | Optimal GRPO config |
| **Stage 2: Real Weights** | TBD | TBD | TBD | Actual consolidation |
| **Stage 3: Scaled Data** | TBD | TBD | TBD | 10K episodes |
| **Stage 4: Constitutional** | TBD | TBD | TBD | Safety constraints |

Expected final improvement: **+30-40%** vs random baseline

---

## Quick Start Commands

```bash
# 1. Run hyperparameter sensitivity (quick test)
python experiments/hyperparameter_sensitivity.py --config config/config.yaml --quick-test

# 2. Test consolidation executor
python -c "import sys; sys.path.append('src'); exec(open('src/consolidation_executor.py').read())"

# 3. (Optional) Generate scaled data with Qwen
# pip install vllm
# python experiments/large_scale_data_generation.py --num-episodes 10000

# 4. View current results
cat logs/demonstration_results.log
```

---

## Files Created

1. `experiments/hyperparameter_sensitivity.py` - GRPO hyperparameter validation
2. `src/consolidation_executor.py` - Real weight update integration
3. `IMPLEMENTATION_ENHANCEMENTS.md` - This document
4. `PRESENTATION.md` - Updated with implementation roadmap

## Next Steps

1. Run hyperparameter sensitivity analysis to find optimal GRPO configuration
2. Test `ConsolidationExecutor` with toy tasks
3. Scale up training data generation using vLLM + Qwen
4. Implement constitutional constraints for safe consolidation
5. Measure improvements at each stage

---

**For questions or issues**, see:
- Main documentation: `README.md`
- Presentation: `PRESENTATION.md`
- Training logs: `logs/`
