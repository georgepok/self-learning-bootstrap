"""
Utility functions for self-learning bootstrap system.
"""

import yaml
import logging
import random
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Any
import json


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def setup_logging(config: Dict) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured logger
    """
    log_config = config.get("logging", {})
    log_level = log_config.get("log_level", "INFO")
    log_dir = Path(log_config.get("log_dir", "logs"))
    
    # Create log directory
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / "training.log"),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def get_device(config: Dict) -> str:
    """
    Get appropriate device for training.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Device string
    """
    device_config = config.get("experiment", {}).get("device", "cpu")
    
    if device_config == "cuda" and torch.cuda.is_available():
        return "cuda"
    elif device_config == "mps" and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def split_dataset(
    data: List,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> tuple:
    """
    Split dataset into train/val/test sets.
    
    Args:
        data: List of data items
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        seed: Random seed
        
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # Shuffle data
    random.seed(seed)
    data = data.copy()
    random.shuffle(data)
    
    # Calculate split points
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    return train_data, val_data, test_data


def save_metrics(
    metrics: Dict,
    output_path: Path,
    epoch: int = None
):
    """
    Save training metrics to file.
    
    Args:
        metrics: Dictionary of metrics
        output_path: Path to save file
        epoch: Optional epoch number
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if epoch is not None:
        metrics["epoch"] = epoch
    
    # Append to jsonlines file
    with open(output_path, 'a') as f:
        json.dump(metrics, f)
        f.write('\n')


def print_model_summary(model: torch.nn.Module):
    """
    Print model architecture summary.
    
    Args:
        model: PyTorch model
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n" + "="*50)
    print("Model Summary")
    print("="*50)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("="*50 + "\n")


def create_experiment_dir(config: Dict, experiment_name: str = None) -> Path:
    """
    Create directory for experiment outputs.
    
    Args:
        config: Configuration dictionary
        experiment_name: Optional experiment name
        
    Returns:
        Path to experiment directory
    """
    from datetime import datetime
    
    if experiment_name is None:
        experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    exp_dir = Path(config.get("logging", {}).get("log_dir", "logs")) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(exp_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)
    
    return exp_dir


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def compute_episode_statistics(episodes: List) -> Dict:
    """
    Compute statistics about episodes.
    
    Args:
        episodes: List of LearningEpisode objects
        
    Returns:
        Dictionary of statistics
    """
    from collections import Counter
    
    total = len(episodes)
    
    # Count by type
    type_counts = Counter(ep.episode_type for ep in episodes)
    domain_counts = Counter(ep.domain for ep in episodes)
    difficulty_counts = Counter(ep.difficulty for ep in episodes)
    
    # Learning statistics
    num_positive = sum(1 for ep in episodes if ep.learning_occurred)
    num_negative = total - num_positive
    
    positive_episodes = [ep for ep in episodes if ep.learning_occurred]
    if positive_episodes:
        avg_strength = np.mean([ep.learning_strength for ep in positive_episodes])
        avg_performance_gain = np.mean([
            ep.performance_after - ep.performance_before 
            for ep in positive_episodes
        ])
    else:
        avg_strength = 0.0
        avg_performance_gain = 0.0
    
    return {
        "total_episodes": total,
        "positive_episodes": num_positive,
        "negative_episodes": num_negative,
        "positive_ratio": num_positive / total if total > 0 else 0,
        "episode_types": dict(type_counts),
        "domains": dict(domain_counts),
        "difficulties": dict(difficulty_counts),
        "avg_learning_strength": avg_strength,
        "avg_performance_gain": avg_performance_gain
    }


def print_episode_statistics(episodes: List):
    """
    Print episode statistics in formatted way.
    
    Args:
        episodes: List of LearningEpisode objects
    """
    stats = compute_episode_statistics(episodes)
    
    print("\n" + "="*50)
    print("Episode Statistics")
    print("="*50)
    print(f"Total episodes: {stats['total_episodes']}")
    print(f"Positive examples: {stats['positive_episodes']} ({stats['positive_ratio']:.1%})")
    print(f"Negative examples: {stats['negative_episodes']}")
    print(f"\nAverage learning strength: {stats['avg_learning_strength']:.3f}")
    print(f"Average performance gain: {stats['avg_performance_gain']:.3f}")
    
    print(f"\nEpisode types:")
    for ep_type, count in stats['episode_types'].items():
        print(f"  {ep_type}: {count}")
    
    print(f"\nDomains:")
    for domain, count in stats['domains'].items():
        print(f"  {domain}: {count}")
    
    print(f"\nDifficulties:")
    for difficulty, count in stats['difficulties'].items():
        print(f"  {difficulty}: {count}")
    
    print("="*50 + "\n")


class MetricsTracker:
    """Track and log training metrics."""
    
    def __init__(self, log_dir: Path):
        """
        Initialize metrics tracker.
        
        Args:
            log_dir: Directory to save metrics
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.best_metrics = {}
    
    def log(self, metrics: Dict, step: int = None, epoch: int = None):
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics
            step: Training step
            epoch: Training epoch
        """
        log_data = metrics.copy()
        if step is not None:
            log_data["step"] = step
        if epoch is not None:
            log_data["epoch"] = epoch
        
        with open(self.metrics_file, 'a') as f:
            json.dump(log_data, f)
            f.write('\n')
    
    def update_best(self, metric_name: str, value: float, is_higher_better: bool = True):
        """
        Update best metric value.
        
        Args:
            metric_name: Name of metric
            value: Current value
            is_higher_better: Whether higher is better
            
        Returns:
            True if this is a new best value
        """
        if metric_name not in self.best_metrics:
            self.best_metrics[metric_name] = value
            return True
        
        if is_higher_better:
            is_best = value > self.best_metrics[metric_name]
        else:
            is_best = value < self.best_metrics[metric_name]
        
        if is_best:
            self.best_metrics[metric_name] = value
        
        return is_best
    
    def get_best(self, metric_name: str) -> float:
        """Get best value for metric."""
        return self.best_metrics.get(metric_name, None)


if __name__ == "__main__":
    # Test utilities
    config = load_config("../config/config.yaml")
    print(f"Loaded config with {len(config)} sections")
    
    device = get_device(config)
    print(f"Using device: {device}")
    
    # Test split
    data = list(range(100))
    train, val, test = split_dataset(data, seed=42)
    print(f"\nDataset split: train={len(train)}, val={len(val)}, test={len(test)}")
