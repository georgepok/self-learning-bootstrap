#!/bin/bash
# Sequential Training Pipeline
# Trains Stages 2, 3, and 4 in sequence

set -e  # Exit on error

echo "=========================================="
echo "Sequential Training Pipeline"
echo "=========================================="
echo ""

# Activate virtual environment
source venv/bin/activate

# Stage 2: Pattern Extraction
echo "=========================================="
echo "Stage 2: Pattern Extraction"
echo "=========================================="
python experiments/stage2_training.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 10 \
  --batch-size 16 \
  --device mps \
  2>&1 | tee logs/stage2_training_full.log

echo ""
echo "✓ Stage 2 Complete!"
echo ""

# Stage 3: Stability Assessment
echo "=========================================="
echo "Stage 3: Stability Assessment"
echo "=========================================="
python experiments/stage3_training.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 10 \
  --batch-size 16 \
  --device mps \
  2>&1 | tee logs/stage3_training.log

echo ""
echo "✓ Stage 3 Complete!"
echo ""

# Stage 4: Consolidation Policy (GRPO)
echo "=========================================="
echo "Stage 4: Consolidation Policy (GRPO)"
echo "=========================================="
python experiments/stage4_training.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 10 \
  --batch-size 16 \
  --device mps \
  2>&1 | tee logs/stage4_training.log

echo ""
echo "✓ Stage 4 Complete!"
echo ""

echo "=========================================="
echo "All Training Complete!"
echo "=========================================="
echo ""
echo "Checkpoints saved:"
echo "  - models/stage2_best_model.pt"
echo "  - models/stage3_best_model.pt"
echo "  - models/stage4_best_model.pt"
echo ""
echo "Next: Run full pipeline demo with all trained models"
echo "  python experiments/full_pipeline_demo.py"
