"""
Stage 1 Training: Learning Detection

Train a model to detect when learning has occurred in an episode.
This is the first stage of bootstrapping autonomous learning capabilities.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import argparse
import logging
import time
from datetime import datetime

import torch

from episode_generator import EpisodeGenerator, LearningEpisode
from lm_studio_client import LMStudioClient, create_client_from_config
from local_model_client import LocalModelClient, create_local_client_from_config
from learning_detector import LearningDetector, LearningDetectorTrainer, LearningEpisodeDataset
from utils import (
    load_config,
    set_seed,
    setup_logging,
    get_device,
    print_episode_statistics,
    print_model_summary,
    create_experiment_dir
)

logger = logging.getLogger(__name__)


def load_episodes_from_file(file_path: Path) -> list:
    """Load episodes from file."""
    logger.info(f"Loading episodes from {file_path}")
    episodes = EpisodeGenerator.load_episodes(file_path)
    logger.info(f"  Loaded {len(episodes)} episodes")
    return episodes


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 learning detector")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--train-data",
        type=str,
        default="data/synthetic/train_episodes.jsonl",
        help="Path to training episodes"
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default="data/synthetic/val_episodes.jsonl",
        help="Path to validation episodes"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Name for this experiment"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    logger.info("="*70)
    logger.info("STAGE 1: LEARNING DETECTION TRAINING")
    logger.info("="*70)
    
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(str(config_path))
    
    # Setup logging
    setup_logging(config)
    
    # Create experiment directory
    exp_name = args.experiment_name or f"stage1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = create_experiment_dir(config, exp_name)
    logger.info(f"Experiment directory: {exp_dir}")
    
    # Set seed
    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")
    
    # Get device
    device = get_device(config)
    logger.info(f"Using device: {device}")
    
    # Initialize local model client
    logger.info("\nInitializing local model client...")
    try:
        lm_client = create_local_client_from_config(config)
        embedding_dim = lm_client.get_hidden_size()
        logger.info(f"✓ Successfully loaded local model (embedding dim: {embedding_dim})")
    except Exception as e:
        logger.error(f"✗ Failed to load local model: {e}")
        logger.error("Trying fallback to LM Studio...")
        try:
            lm_client = create_client_from_config(config)
            embedding_dim = 1024  # Default for LM Studio
            logger.info("✓ Successfully connected to LM Studio (fallback)")
        except Exception as e2:
            logger.error(f"✗ Failed to connect to LM Studio: {e2}")
            return
    
    # Load training data
    logger.info("\nLoading training data...")
    train_path = Path(__file__).parent.parent / args.train_data
    val_path = Path(__file__).parent.parent / args.val_data
    
    if not train_path.exists():
        logger.error(f"Training data not found: {train_path}")
        logger.error("Run generate_episodes.py first to create training data")
        return
    
    if not val_path.exists():
        logger.error(f"Validation data not found: {val_path}")
        logger.error("Run generate_episodes.py first to create training data")
        return
    
    train_episodes = load_episodes_from_file(train_path)
    val_episodes = load_episodes_from_file(val_path)
    
    logger.info("\nTraining set statistics:")
    print_episode_statistics(train_episodes)
    
    logger.info("\nValidation set statistics:")
    print_episode_statistics(val_episodes)
    
    # Create datasets
    train_dataset = LearningEpisodeDataset(train_episodes)
    val_dataset = LearningEpisodeDataset(val_episodes)
    
    # Initialize model
    logger.info("\nInitializing learning detector model...")
    model = LearningDetector(
        input_dim=embedding_dim,  # Match embedding size from model
        hidden_dim=256,
        num_layers=2,
        dropout=0.1
    )
    
    print_model_summary(model)
    
    # Initialize trainer
    logger.info("Initializing trainer...")
    trainer = LearningDetectorTrainer(
        model=model,
        lm_client=lm_client,
        config=config,
        device=device
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    logger.info("\n" + "="*70)
    logger.info("STARTING TRAINING")
    logger.info("="*70 + "\n")
    
    start_time = time.time()
    
    try:
        trainer.train(train_dataset, val_dataset)
        
        training_time = time.time() - start_time
        logger.info(f"\n✓ Training completed in {training_time/60:.1f} minutes")
        
        # Save final checkpoint
        trainer.save_checkpoint("final_model.pt")
        logger.info(f"✓ Final model saved")
        
        # Print best metrics
        if trainer.val_history:
            best_epoch = max(
                range(len(trainer.val_history)),
                key=lambda i: trainer.val_history[i]["f1"]
            )
            best_metrics = trainer.val_history[best_epoch]
            
            logger.info("\n" + "="*70)
            logger.info("BEST VALIDATION METRICS")
            logger.info("="*70)
            logger.info(f"Epoch: {best_epoch + 1}")
            logger.info(f"Accuracy: {best_metrics['accuracy']:.4f}")
            logger.info(f"Precision: {best_metrics['precision']:.4f}")
            logger.info(f"Recall: {best_metrics['recall']:.4f}")
            logger.info(f"F1 Score: {best_metrics['f1']:.4f}")
            logger.info("="*70)
        
    except KeyboardInterrupt:
        logger.info("\n\nTraining interrupted by user")
        trainer.save_checkpoint("interrupted_model.pt")
        logger.info("✓ Checkpoint saved")
    except Exception as e:
        logger.error(f"\n\nTraining failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
