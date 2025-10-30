# Quick Start Guide

## Prerequisites

1. **LM Studio Running**: Ensure LM Studio is running with Qwen3-4B model loaded
   - Open LM Studio
   - Load the Qwen3-4B model
   - Start the local server (default: localhost:1234)

2. **Python Environment**: Python 3.10 or higher

## Installation

```bash
cd /Users/George/Documents/GitHub/self-learning-bootstrap

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step-by-Step Workflow

### Step 1: Test LM Studio Connection

```bash
python src/lm_studio_client.py
```

Expected output:
```
Successfully connected to LM Studio at http://localhost:1234
Response: 4
Tokens used: ...
```

### Step 2: Generate Training Data

Generate 1000 synthetic learning episodes:

```bash
python experiments/generate_episodes.py \
    --num-episodes 1000 \
    --output data/synthetic/episodes.jsonl
```

This creates:
- `data/synthetic/train_episodes.jsonl` (700 episodes)
- `data/synthetic/val_episodes.jsonl` (150 episodes)  
- `data/synthetic/test_episodes.jsonl` (150 episodes)

Expected output:
```
Episode Statistics
==================================================
Total episodes: 1000
Positive examples: 800 (80.0%)
Negative examples: 200
...
```

### Step 3: Train Stage 1 Learning Detector

Train the model to detect learning:

```bash
python experiments/stage1_training.py \
    --config config/config.yaml \
    --train-data data/synthetic/train_episodes.jsonl \
    --val-data data/synthetic/val_episodes.jsonl
```

Training will show progress:
```
==================================================
STAGE 1: LEARNING DETECTION TRAINING
==================================================
Epoch 1/10
  Loss: 0.4521
  Accuracy: 0.8234
  ...
```

Models are saved to `models/`:
- `best_model.pt` - Best validation F1 score
- `final_model.pt` - Final epoch checkpoint

### Step 4: Verify Results

Check the logs directory:
```bash
ls -lh logs/
```

You should see:
- `training.log` - Full training log
- `metrics.jsonl` - Per-epoch metrics
- Experiment subdirectories with configs and checkpoints

## Understanding the Output

### Episode Types

- **rule_injection**: Explicit rule added to context
- **pattern_learning**: Learn from examples
- **capability_gain**: New skill acquired
- **correction**: Error correction applied
- **negative**: No learning occurred (control)

### Training Metrics

- **Accuracy**: % of correct learning/no-learning predictions
- **Precision**: Of predicted learning, % actually learned
- **Recall**: Of actual learning, % detected
- **F1 Score**: Harmonic mean of precision and recall

### Expected Performance

After 10 epochs on 1000 episodes:
- **Accuracy**: ~85-90%
- **F1 Score**: ~0.80-0.85

## Troubleshooting

### "Cannot connect to LM Studio"
- Ensure LM Studio is running
- Check the model is loaded
- Verify server is on localhost:1234
- Try restarting LM Studio

### "Training data not found"
- Run `generate_episodes.py` first
- Check file paths in config.yaml
- Verify data directory exists

### "Out of memory"
- Reduce `batch_size` in config.yaml
- Use fewer episodes for initial testing
- Check device setting (use "cpu" if needed)

### "Slow training"
- First few batches are slow (embedding generation)
- Consider reducing episodes for testing
- This is expected - production would cache embeddings

## Next Steps

After successful Stage 1 training:

1. **Evaluate on test set**: Create evaluation script
2. **Implement Stage 2**: Pattern extraction
3. **Self-generated data**: Use trained model to create new episodes
4. **Recursive bootstrap**: Improve training data quality

## Configuration Options

Edit `config/config.yaml` to customize:

### LM Studio Settings
```yaml
lm_studio:
  host: "localhost"
  port: 1234
  model_name: "qwen3-4b"
```

### Training Parameters
```yaml
stage1:
  batch_size: 16          # Reduce if OOM
  learning_rate: 2e-5     # Lower for stability
  num_epochs: 10          # More for better convergence
```

### Data Generation
```yaml
data_generation:
  num_episodes: 1000      # Start smaller for testing
  episode_types: [...]    # Which types to generate
```

## Monitoring Training

### Real-time Logs
```bash
tail -f logs/training.log
```

### TensorBoard (if configured)
```bash
tensorboard --logdir logs/tensorboard
```

## Tips for Success

1. **Start small**: Test with 100 episodes first
2. **Verify connection**: Always test LM Studio first
3. **Monitor metrics**: Watch F1 score, not just accuracy
4. **Save checkpoints**: Training can be interrupted
5. **Review episodes**: Check `data/synthetic/` manually

## Example Session

```bash
# Activate environment
source venv/bin/activate

# Test connection
python src/lm_studio_client.py

# Generate small dataset for testing
python experiments/generate_episodes.py --num-episodes 100

# Train for 5 epochs (quick test)
# Edit config.yaml: num_epochs: 5
python experiments/stage1_training.py

# Check results
cat logs/training.log | grep "F1:"
```

## Common Workflows

### Quick Test Run
```bash
python experiments/generate_episodes.py --num-episodes 50
python experiments/stage1_training.py
```

### Full Training Run  
```bash
python experiments/generate_episodes.py --num-episodes 2000
python experiments/stage1_training.py --experiment-name full_run_v1
```

### Resume Training
```bash
python experiments/stage1_training.py \
    --resume models/interrupted_model.pt \
    --experiment-name resumed_run
```

## Architecture Overview

```
Input Episode → LM Studio → Embeddings → Learning Detector → Prediction
    ↓                           ↓              ↓                ↓
[Context Before/After]    [1024-dim]    [Classification]  [Learning: Yes/No]
                                          [Strength: 0-1]
```

## Support

For issues or questions:
1. Check logs in `logs/training.log`
2. Review episode statistics
3. Verify LM Studio is responsive
4. Check device compatibility (MPS for Apple Silicon)

---

**Status**: Ready for Stage 1 training
**Next**: Run `python experiments/generate_episodes.py`
