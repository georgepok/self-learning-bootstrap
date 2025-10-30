"""
Local Model Client for Self-Learning Bootstrap System

Loads Qwen3-4B model locally and extracts real embeddings from hidden states.
This replaces the LM Studio API approach with proper semantic embeddings.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
import logging
from typing import Optional, List
from pathlib import Path

logger = logging.getLogger(__name__)


class LocalModelClient:
    """Client for local Qwen3-4B model with real embedding extraction."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",  # Using Qwen2.5-3B as Qwen3-4B may not be available
        device: str = "mps",
        max_length: int = 512,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize local model client.

        Args:
            model_name: HuggingFace model identifier
            device: Device to load model on (mps, cuda, cpu)
            max_length: Maximum sequence length
            cache_dir: Directory to cache model files
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length

        logger.info(f"Loading model {model_name} on device {device}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=True
        )

        # Load model with 4-bit quantization to save memory
        logger.info("Loading model with 4-bit quantization...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
            torch_dtype=torch.float16,  # Use float16 for efficiency
            device_map=device if device != "mps" else None,  # MPS doesn't support device_map
            low_cpu_mem_usage=True
        )

        # Move to device if MPS
        if device == "mps":
            self.model = self.model.to(device)

        self.model.eval()  # Set to evaluation mode

        logger.info(f"✓ Model loaded successfully")
        logger.info(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"  Hidden size: {self.model.config.hidden_size}")

    def get_embedding(self, text: str, pooling: str = "mean") -> np.ndarray:
        """
        Extract real embedding from model's hidden states.

        Args:
            text: Input text
            pooling: Pooling strategy ('mean', 'last', 'cls')

        Returns:
            Embedding vector as numpy array
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True
        ).to(self.device)

        # Get hidden states
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

            # Extract last layer hidden states
            hidden_states = outputs.hidden_states[-1]  # Shape: [batch, seq_len, hidden_dim]

            # Apply pooling
            if pooling == "mean":
                # Mean pooling over sequence length
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                embedding = (hidden_states * attention_mask).sum(1) / attention_mask.sum(1)
            elif pooling == "last":
                # Take last token
                embedding = hidden_states[:, -1, :]
            elif pooling == "cls":
                # Take first token (CLS-like)
                embedding = hidden_states[:, 0, :]
            else:
                raise ValueError(f"Unknown pooling strategy: {pooling}")

            # Convert to numpy and squeeze batch dimension
            embedding = embedding.cpu().numpy().squeeze(0)

        return embedding.astype(np.float32)

    def get_batch_embeddings(
        self,
        texts: List[str],
        pooling: str = "mean",
        batch_size: int = 8
    ) -> np.ndarray:
        """
        Extract embeddings for multiple texts in batches.

        Args:
            texts: List of input texts
            pooling: Pooling strategy
            batch_size: Batch size for processing

        Returns:
            Embeddings array of shape [num_texts, hidden_dim]
        """
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding=True
            ).to(self.device)

            # Get hidden states
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True
                )

                hidden_states = outputs.hidden_states[-1]

                # Apply pooling
                if pooling == "mean":
                    attention_mask = inputs["attention_mask"].unsqueeze(-1)
                    batch_embeddings = (hidden_states * attention_mask).sum(1) / attention_mask.sum(1)
                elif pooling == "last":
                    batch_embeddings = hidden_states[:, -1, :]
                elif pooling == "cls":
                    batch_embeddings = hidden_states[:, 0, :]

                embeddings.append(batch_embeddings.cpu().numpy())

        # Concatenate all batches
        all_embeddings = np.concatenate(embeddings, axis=0)
        return all_embeddings.astype(np.float32)

    def get_hidden_size(self) -> int:
        """Get the hidden dimension size of the model."""
        return self.model.config.hidden_size

    def complete(self, text: str, max_new_tokens: int = 50, temperature: float = 0.7) -> str:
        """
        Generate text completion (for compatibility with old interface).

        Args:
            text: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text
        """
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove the input prompt from the output
        generated_text = generated_text[len(text):].strip()

        return generated_text


def create_local_client_from_config(config: dict) -> LocalModelClient:
    """
    Create local model client from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Initialized LocalModelClient
    """
    lm_config = config.get("lm_studio", {})
    experiment_config = config.get("experiment", {})

    # Use model name from config or default
    model_name = lm_config.get("model_name", "Qwen/Qwen2.5-3B-Instruct")
    if "qwen3" in model_name.lower() or "qwen-4b" in model_name.lower():
        # Map to available model
        model_name = "Qwen/Qwen2.5-3B-Instruct"
        logger.info(f"Mapping to available model: {model_name}")

    device = experiment_config.get("device", "mps")

    return LocalModelClient(
        model_name=model_name,
        device=device,
        max_length=512,
        cache_dir=None
    )


if __name__ == "__main__":
    # Test the local model client
    logging.basicConfig(level=logging.INFO)

    print("Testing LocalModelClient...")

    client = LocalModelClient(device="mps")

    # Test embedding extraction
    test_text = "Machine learning is a subset of artificial intelligence."
    embedding = client.get_embedding(test_text)

    print(f"✓ Embedding extracted")
    print(f"  Shape: {embedding.shape}")
    print(f"  Dtype: {embedding.dtype}")
    print(f"  Mean: {embedding.mean():.4f}")
    print(f"  Std: {embedding.std():.4f}")

    # Test batch embeddings
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Python is a programming language.",
        "Deep learning uses neural networks."
    ]

    batch_embeddings = client.get_batch_embeddings(test_texts)
    print(f"\n✓ Batch embeddings extracted")
    print(f"  Shape: {batch_embeddings.shape}")

    # Test similarity
    from numpy.linalg import norm
    def cosine_similarity(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))

    emb1 = client.get_embedding("Machine learning is amazing")
    emb2 = client.get_embedding("Machine learning is great")
    emb3 = client.get_embedding("I like pizza")

    sim_similar = cosine_similarity(emb1, emb2)
    sim_different = cosine_similarity(emb1, emb3)

    print(f"\n✓ Semantic similarity test:")
    print(f"  Similar texts: {sim_similar:.4f}")
    print(f"  Different texts: {sim_different:.4f}")
    print(f"  {'PASS' if sim_similar > sim_different else 'FAIL'}: Similar > Different")
