"""
Generate synthetic learning episodes for training.

Creates a dataset of learning episodes with balanced positive/negative examples
across different domains, types, and difficulty levels.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import argparse
import logging
from episode_generator import EpisodeGenerator
from utils import load_config, set_seed, print_episode_statistics

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic learning episodes")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Number of episodes to generate (overrides config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic/episodes.jsonl",
        help="Output file path"
    )
    parser.add_argument(
        "--balance-types",
        action="store_true",
        default=True,
        help="Balance episode types in dataset"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="jsonl",
        choices=["jsonl", "json"],
        help="Output format"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(str(config_path))
    
    # Set seed for reproducibility
    seed = config.get("experiment", {}).get("seed", 42)
    set_seed(seed)
    logger.info(f"Set random seed to {seed}")
    
    # Determine number of episodes
    num_episodes = args.num_episodes
    if num_episodes is None:
        num_episodes = config.get("data_generation", {}).get("num_episodes", 1000)
    
    logger.info(f"Generating {num_episodes} episodes...")
    
    # Initialize generator
    generator = EpisodeGenerator(config)
    
    # Generate episodes
    episodes = generator.generate_batch(
        num_episodes=num_episodes,
        balance_types=args.balance_types
    )
    
    # Print statistics
    print_episode_statistics(episodes)
    
    # Save episodes
    output_path = Path(__file__).parent.parent / args.output
    generator.save_episodes(
        episodes,
        output_path,
        format=args.format
    )
    
    logger.info(f"✓ Successfully generated and saved {len(episodes)} episodes")
    logger.info(f"  Output: {output_path}")
    
    # Generate splits for train/val/test
    from utils import split_dataset
    
    stage1_config = config.get("stage1", {})
    train_ratio = stage1_config.get("train_ratio", 0.7)
    val_ratio = stage1_config.get("val_ratio", 0.15)
    test_ratio = stage1_config.get("test_ratio", 0.15)
    
    train_episodes, val_episodes, test_episodes = split_dataset(
        episodes,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed
    )
    
    # Save splits
    output_dir = output_path.parent
    generator.save_episodes(train_episodes, output_dir / "train_episodes.jsonl", format="jsonl")
    generator.save_episodes(val_episodes, output_dir / "val_episodes.jsonl", format="jsonl")
    generator.save_episodes(test_episodes, output_dir / "test_episodes.jsonl", format="jsonl")
    
    logger.info(f"\n✓ Dataset splits created:")
    logger.info(f"  Train: {len(train_episodes)} episodes")
    logger.info(f"  Val: {len(val_episodes)} episodes")
    logger.info(f"  Test: {len(test_episodes)} episodes")


if __name__ == "__main__":
    main()
