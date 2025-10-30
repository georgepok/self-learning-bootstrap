#!/bin/bash
# Quick Start Script for MLX Stage 4 Training
# Run this on a machine with 64GB+ unified memory

set -e  # Exit on error

echo "=========================================="
echo "MLX Stage 4 Training - Quick Start"
echo "=========================================="
echo ""

# Check if we're on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "❌ Error: MLX training requires macOS with Apple Silicon"
    exit 1
fi

# Check memory
TOTAL_MEM=$(sysctl hw.memsize | awk '{print $2/1024/1024/1024}')
echo "System Memory: ${TOTAL_MEM}GB"
if (( $(echo "$TOTAL_MEM < 64" | bc -l) )); then
    echo "⚠️  Warning: System has less than 64GB memory. Training may fail or be very slow."
    echo "   Recommended: 64GB minimum, 128GB preferred"
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check for virtual environment
if [ ! -d "venv" ]; then
    echo "❌ Error: Virtual environment not found"
    echo "Please run: python3.12 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check Python version
PYTHON_VERSION=$(python --version | cut -d' ' -f2)
echo "Python version: $PYTHON_VERSION"

# Check dependencies
echo "Checking dependencies..."
python -c "import mlx; import mlx_lm; import torch; import transformers" 2>/dev/null || {
    echo "❌ Error: Missing dependencies"
    echo "Please run: pip install -r requirements.txt"
    exit 1
}

# Check data files
echo "Checking data files..."
if [ ! -f "data/synthetic/train_episodes.jsonl" ]; then
    echo "❌ Error: Training data not found: data/synthetic/train_episodes.jsonl"
    exit 1
fi
if [ ! -f "data/synthetic/val_episodes.jsonl" ]; then
    echo "❌ Error: Validation data not found: data/synthetic/val_episodes.jsonl"
    exit 1
fi

TRAIN_EPISODES=$(wc -l < data/synthetic/train_episodes.jsonl)
VAL_EPISODES=$(wc -l < data/synthetic/val_episodes.jsonl)
echo "Training episodes: $TRAIN_EPISODES"
echo "Validation episodes: $VAL_EPISODES"

# Create logs directory
mkdir -p logs

# Generate timestamp for log file
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOGFILE="logs/stage4_mlx_training_${TIMESTAMP}.log"

echo ""
echo "=========================================="
echo "Starting Training"
echo "=========================================="
echo "Epochs: 5"
echo "Batch size: 4"
echo "Learning rate: 1e-4"
echo "Samples per state: 4"
echo "Log file: $LOGFILE"
echo ""
echo "⏱️  Estimated time: ~28 hours for 5 epochs"
echo "📊 Monitor: tail -f $LOGFILE"
echo ""
echo "Press Ctrl+C in the next 5 seconds to cancel..."
sleep 5

# Run training
python experiments/stage4_training_mlx.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 5 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --samples-per-state 4 \
  --save-dir models \
  --log-interval 1 \
  2>&1 | tee "$LOGFILE"

echo ""
echo "=========================================="
echo "Training Complete!"
echo "=========================================="
echo "Log file: $LOGFILE"
echo "Model checkpoint: models/stage4_mlx_policy_best.safetensors"
echo ""
