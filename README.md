# Self-Learning Bootstrap System

## Overview

Implementation of an autonomous meta-learning system that trains language models to recognize and direct their own learning processes. The model develops intrinsic awareness of when it's learning and autonomously decides what patterns to consolidate.

## Architecture

### Training Stages

1. **Stage 1: Learning Detection** (Current)
   - Train model to recognize when learning has occurred
   - Binary classification: "learning happened" vs "no learning"
   - Dataset: Synthetic learning episodes with before/after states

2. **Stage 2: Pattern Identification** (Planned)
   - Extract what was learned from episodes
   - Semi-supervised pattern extraction

3. **Stage 3: Stability Assessment** (Planned)
   - Predict pattern durability and generalization
   - Self-supervised stability testing

4. **Stage 4: Consolidation Decisions** (Planned)
   - RL-based policy for when to consolidate to weights
   - GRPO optimization over meta-learning decisions

5. **Stage 5: Autonomous Exploration** (Planned)
   - Generate self-directed learning curriculum
   - Exploration efficiency optimization

## Project Structure

```
self-learning-bootstrap/
├── src/
│   ├── lm_studio_client.py      # LM Studio API integration
│   ├── episode_generator.py     # Synthetic episode creation
│   ├── learning_detector.py     # Stage 1: Learning detection
│   ├── pattern_extractor.py     # Stage 2: Pattern extraction
│   ├── stability_assessor.py    # Stage 3: Stability assessment
│   ├── consolidation_policy.py  # Stage 4: GRPO-based policy
│   └── utils.py                 # Shared utilities
├── data/
│   ├── synthetic/               # Generated training data
│   └── episodes/                # Recorded learning episodes
├── experiments/
│   ├── stage1_training.py       # Stage 1 training script
│   └── evaluation.py            # Evaluation utilities
├── config/
│   └── config.yaml              # System configuration
├── logs/                        # Training logs
├── models/                      # Saved model states
└── README.md

```

## Setup

### Prerequisites

- Python 3.10+
- LM Studio running locally with Qwen3-4B model loaded
- Sufficient disk space for synthetic data generation

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Edit `config/config.yaml` to set:
- LM Studio server URL and port
- Model name and parameters
- Training hyperparameters
- Data generation settings

## Usage

### Generate Synthetic Training Data

```bash
python experiments/generate_episodes.py --num-episodes 1000 --output data/synthetic/
```

### Train Stage 1: Learning Detection

```bash
python experiments/stage1_training.py --config config/config.yaml
```

### Evaluate Model

```bash
python experiments/evaluation.py --model models/stage1_best.pt --test-data data/synthetic/test/
```

## Key Concepts

### Learning Episode Structure

A learning episode contains:
- **Context Before**: Initial model state/context
- **Context After**: State after learning event
- **Task Before**: Performance on task pre-learning
- **Task After**: Performance on task post-learning
- **Label**: Whether learning occurred (binary)
- **Pattern**: What was learned (for Stage 2+)

### Synthetic Episode Generation

Episodes are created by:
1. Starting with base model context
2. Injecting new rules/patterns/capabilities
3. Recording task performance before/during/after
4. Annotating learning type and stability
5. Creating positive/negative examples

### Training Approach

- **Stage 1**: Supervised binary classification
- **Stage 2**: Semi-supervised pattern extraction
- **Stage 3**: Self-supervised stability prediction
- **Stage 4**: GRPO-based reinforcement learning
- **Stage 5**: Curriculum RL for exploration

## Integration with Existing Work

This project builds on:
- **GRPO Implementation**: Stage 4 uses GRPO for meta-learning policy optimization
- **MLX Training**: Techniques from MLX-based training applied to meta-learning
- **MCP Servers**: Potential integration for distributed meta-learning

## Current Status

- [x] Project structure created
- [x] LM Studio client implementation
- [x] Episode generator (Stage 1 focus)
- [ ] Learning detector training loop
- [ ] Evaluation framework
- [ ] Stage 2-5 implementation

## Future Directions

1. **Recursive Bootstrap**: Use trained model to generate better training data
2. **Multi-Agent Learning**: Each agent develops specialized meta-learning
3. **Distributed Consolidation**: Shared weight updates across agent swarm
4. **Constitutional Integration**: Learn ethical patterns autonomously

## References

- Original GRPO work: `/Users/George/Documents/GitHub/MLXTraining`
- MCP servers: `/Users/George/Documents/GitHub/adaptive-memory-mcp`
- Related research: Prompt evolution and meta-learning projects

---

**Status**: Active Development - Stage 1 Implementation
**Model**: Qwen3-4B via LM Studio
**Framework**: PyTorch + LM Studio API
