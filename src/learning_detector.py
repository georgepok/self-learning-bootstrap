"""
Learning Detector - Stage 1 Implementation

Trains a classifier to detect when learning has occurred in an episode.
Uses the LM Studio model as a feature extractor and trains a detection head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import logging
from typing import List, Dict, Tuple
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np

from episode_generator import LearningEpisode
from lm_studio_client import LMStudioClient
from local_model_client import LocalModelClient

logger = logging.getLogger(__name__)


class LearningEpisodeDataset(Dataset):
    """Dataset for learning detection training."""
    
    def __init__(self, episodes: List[LearningEpisode]):
        """
        Initialize dataset.
        
        Args:
            episodes: List of LearningEpisode objects
        """
        self.episodes = episodes
    
    def __len__(self) -> int:
        return len(self.episodes)
    
    def __getitem__(self, idx: int) -> Dict:
        episode = self.episodes[idx]
        
        return {
            "episode_id": episode.episode_id,
            "context_before": episode.context_before,
            "context_after": episode.context_after,
            "task": episode.task,
            "performance_before": episode.performance_before,
            "performance_after": episode.performance_after,
            "learning_occurred": 1.0 if episode.learning_occurred else 0.0,
            "learning_strength": episode.learning_strength,
            "episode_type": episode.episode_type,
            "domain": episode.domain
        }


class LearningDetector(nn.Module):
    """
    Learning Detection Model.

    Takes episode representations and predicts whether learning occurred.
    """

    def __init__(
        self,
        input_dim: int = 2048,  # Embedding size from LM (updated for Qwen2.5)
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        """
        Initialize learning detector.
        
        Args:
            input_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            dropout: Dropout rate
        """
        super().__init__()
        
        # Feature processor
        layers = []
        current_dim = input_dim * 3  # Concat before, after, delta embeddings
        
        for i in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        
        self.feature_processor = nn.Sequential(*layers)
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim, 1)
        
        # Additional heads for auxiliary tasks
        self.strength_predictor = nn.Linear(hidden_dim, 1)  # Predict learning strength
    
    def forward(
        self,
        before_embedding: torch.Tensor,
        after_embedding: torch.Tensor,
        task_embedding: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            before_embedding: Context before embedding [batch, dim]
            after_embedding: Context after embedding [batch, dim]
            task_embedding: Task embedding [batch, dim]
            
        Returns:
            Dict with predictions
        """
        # Compute delta embedding
        delta_embedding = after_embedding - before_embedding
        
        # Concatenate all features
        combined = torch.cat([
            before_embedding,
            after_embedding,
            delta_embedding
        ], dim=-1)
        
        # Process features
        features = self.feature_processor(combined)
        
        # Predictions
        learning_logits = self.classifier(features)
        learning_prob = torch.sigmoid(learning_logits)
        
        strength_pred = torch.sigmoid(self.strength_predictor(features))
        
        return {
            "learning_logits": learning_logits,
            "learning_prob": learning_prob,
            "strength_pred": strength_pred,
            "features": features
        }


class LearningDetectorTrainer:
    """Trainer for learning detection model."""
    
    def __init__(
        self,
        model: LearningDetector,
        lm_client: LMStudioClient,
        config: Dict,
        device: str = "cpu"
    ):
        """
        Initialize trainer.
        
        Args:
            model: LearningDetector model
            lm_client: LM Studio client for embeddings
            config: Training configuration
            device: Device to train on
        """
        self.model = model.to(device)
        self.lm_client = lm_client
        self.config = config
        self.device = device
        
        stage1_config = config.get("stage1", {})
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=stage1_config.get("learning_rate", 2e-5)
        )
        
        self.num_epochs = stage1_config.get("num_epochs", 10)
        self.batch_size = stage1_config.get("batch_size", 16)
        
        # Loss weights
        self.classification_weight = 1.0
        self.strength_weight = 0.5
        
        # Metrics tracking
        self.train_history = []
        self.val_history = []
    
    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for text from local model.

        Extracts real semantic embeddings from the model's hidden states.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        # Check if using LocalModelClient (has get_embedding method)
        if hasattr(self.lm_client, 'get_embedding'):
            # Use real embeddings from local model
            embedding = self.lm_client.get_embedding(text, pooling="mean")
        else:
            # Fallback to old LMStudioClient approach (hash-based)
            from lm_studio_client import CompletionRequest

            prompt = f"Summarize this in one conceptual vector: {text}"
            request = CompletionRequest(prompt=prompt, temperature=0.1, max_tokens=50)
            response = self.lm_client.complete(request)

            # Convert response to pseudo-embedding (hash-based for consistency)
            text_hash = hash(response.text) % 1000000
            np.random.seed(text_hash)
            embedding = np.random.randn(1024).astype(np.float32)

        return embedding
    
    def prepare_batch_embeddings(
        self,
        batch: Dict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get embeddings for a batch of episodes.
        
        Args:
            batch: Batch dict from dataloader
            
        Returns:
            Tuple of (before_embeds, after_embeds, task_embeds)
        """
        batch_size = len(batch["context_before"])
        
        before_embeds = []
        after_embeds = []
        task_embeds = []
        
        for i in range(batch_size):
            # Get embeddings
            before_embed = self.get_text_embedding(batch["context_before"][i])
            after_embed = self.get_text_embedding(batch["context_after"][i])
            task_embed = self.get_text_embedding(batch["task"][i])
            
            before_embeds.append(before_embed)
            after_embeds.append(after_embed)
            task_embeds.append(task_embed)
        
        # Convert to tensors
        before_embeds = torch.from_numpy(np.stack(before_embeds)).to(self.device)
        after_embeds = torch.from_numpy(np.stack(after_embeds)).to(self.device)
        task_embeds = torch.from_numpy(np.stack(task_embeds)).to(self.device)
        
        return before_embeds, after_embeds, task_embeds
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dict with training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_classification_loss = 0.0
        total_strength_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Get embeddings (this is expensive - cache in real implementation)
            before_embeds, after_embeds, task_embeds = self.prepare_batch_embeddings(batch)

            # Get labels
            labels = torch.tensor(batch["learning_occurred"], dtype=torch.float32).to(self.device).unsqueeze(1)
            strengths = torch.tensor(batch["learning_strength"], dtype=torch.float32).to(self.device).unsqueeze(1)
            
            # Forward pass
            outputs = self.model(before_embeds, after_embeds, task_embeds)
            
            # Classification loss
            classification_loss = F.binary_cross_entropy_with_logits(
                outputs["learning_logits"],
                labels
            )
            
            # Strength prediction loss (only for positive examples)
            positive_mask = labels > 0.5
            if positive_mask.sum() > 0:
                strength_loss = F.mse_loss(
                    outputs["strength_pred"][positive_mask],
                    strengths[positive_mask]
                )
            else:
                strength_loss = torch.tensor(0.0, dtype=torch.float32).to(self.device)
            
            # Combined loss
            loss = (
                self.classification_weight * classification_loss +
                self.strength_weight * strength_loss
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            total_classification_loss += classification_loss.item()
            total_strength_loss += strength_loss.item()
            
            predictions = (outputs["learning_prob"] > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{correct/total:.4f}"
            })
        
        return {
            "loss": total_loss / len(train_loader),
            "classification_loss": total_classification_loss / len(train_loader),
            "strength_loss": total_strength_loss / len(train_loader),
            "accuracy": correct / total
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader
    ) -> Dict:
        """
        Evaluate on validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dict with evaluation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_predictions = []
        all_labels = []
        
        for batch in tqdm(val_loader, desc="Evaluating"):
            # Get embeddings
            before_embeds, after_embeds, task_embeds = self.prepare_batch_embeddings(batch)

            # Get labels
            labels = torch.tensor(batch["learning_occurred"], dtype=torch.float32).to(self.device).unsqueeze(1)
            strengths = torch.tensor(batch["learning_strength"], dtype=torch.float32).to(self.device).unsqueeze(1)
            
            # Forward pass
            outputs = self.model(before_embeds, after_embeds, task_embeds)
            
            # Loss
            classification_loss = F.binary_cross_entropy_with_logits(
                outputs["learning_logits"],
                labels
            )
            
            positive_mask = labels > 0.5
            if positive_mask.sum() > 0:
                strength_loss = F.mse_loss(
                    outputs["strength_pred"][positive_mask],
                    strengths[positive_mask]
                )
            else:
                strength_loss = torch.tensor(0.0, dtype=torch.float32)

            loss = (
                self.classification_weight * classification_loss +
                self.strength_weight * strength_loss
            )
            
            total_loss += loss.item()
            
            # Predictions
            predictions = (outputs["learning_prob"] > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            all_predictions.extend(predictions.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
        
        # Compute additional metrics
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        tp = ((all_predictions == 1) & (all_labels == 1)).sum()
        fp = ((all_predictions == 1) & (all_labels == 0)).sum()
        tn = ((all_predictions == 0) & (all_labels == 0)).sum()
        fn = ((all_predictions == 0) & (all_labels == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "loss": total_loss / len(val_loader),
            "accuracy": correct / total,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": {
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn)
            }
        }
    
    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset
    ):
        """
        Full training loop.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        best_val_f1 = 0.0
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            logger.info(f"{'='*50}")
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            self.train_history.append(train_metrics)
            
            logger.info(f"Training metrics:")
            logger.info(f"  Loss: {train_metrics['loss']:.4f}")
            logger.info(f"  Accuracy: {train_metrics['accuracy']:.4f}")
            
            # Evaluate
            val_metrics = self.evaluate(val_loader)
            self.val_history.append(val_metrics)
            
            logger.info(f"Validation metrics:")
            logger.info(f"  Loss: {val_metrics['loss']:.4f}")
            logger.info(f"  Accuracy: {val_metrics['accuracy']:.4f}")
            logger.info(f"  Precision: {val_metrics['precision']:.4f}")
            logger.info(f"  Recall: {val_metrics['recall']:.4f}")
            logger.info(f"  F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                self.save_checkpoint("best_model.pt")
                logger.info(f"  ✓ New best model saved (F1: {best_val_f1:.4f})")

            # Generate intermediate visualization after each epoch
            if len(self.train_history) > 1:  # Only if we have at least 2 epochs
                try:
                    from visualization import plot_training_curves
                    log_dir = Path(self.config.get("logging", {}).get("log_dir", "logs"))
                    plots_dir = log_dir / "plots"
                    plots_dir.mkdir(parents=True, exist_ok=True)
                    plot_training_curves(self.train_history, self.val_history, plots_dir / f"training_epoch_{epoch+1}.png")
                    logger.info(f"  ✓ Progress plot saved: training_epoch_{epoch+1}.png")
                except Exception as e:
                    logger.debug(f"Could not save intermediate plot: {e}")

        logger.info(f"\nTraining complete! Best F1: {best_val_f1:.4f}")

        # Generate visualizations
        try:
            from visualization import plot_training_curves, plot_final_summary, save_metrics_summary
            from enhanced_visualization import (
                plot_comprehensive_training_analysis,
                plot_loss_landscape,
                save_detailed_metrics_json
            )
            log_dir = Path(self.config.get("logging", {}).get("log_dir", "logs"))
            plots_dir = log_dir / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)

            logger.info("\nGenerating training visualizations...")
            plot_training_curves(self.train_history, self.val_history, plots_dir / "training_curves.png")
            plot_final_summary(self.train_history, self.val_history, plots_dir / "summary.png")
            save_metrics_summary(self.train_history, self.val_history, plots_dir / "summary.txt")

            logger.info("Generating enhanced visualizations...")
            plot_comprehensive_training_analysis(self.train_history, self.val_history, plots_dir)
            plot_loss_landscape(self.train_history, self.val_history, plots_dir)
            save_detailed_metrics_json(self.train_history, self.val_history, plots_dir / "detailed_metrics.json")
        except Exception as e:
            logger.warning(f"Failed to generate visualizations: {e}")
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        save_dir = Path(self.config.get("logging", {}).get("save_model_dir", "models"))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_history": self.train_history,
            "val_history": self.val_history,
            "config": self.config
        }
        
        torch.save(checkpoint, save_dir / filename)
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        load_path = Path(self.config.get("logging", {}).get("save_model_dir", "models")) / filename
        checkpoint = torch.load(load_path)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.train_history = checkpoint["train_history"]
        self.val_history = checkpoint["val_history"]


if __name__ == "__main__":
    # Test the detector
    logging.basicConfig(level=logging.INFO)
    
    print("Learning Detector module loaded successfully")
    print("Use stage1_training.py to run full training")
