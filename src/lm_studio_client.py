"""
LM Studio API Client for Self-Learning Bootstrap System

Provides interface to interact with Qwen3-4B model running in LM Studio.
Handles completion requests, conversation management, and error handling.
"""

import requests
import json
import time
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class CompletionRequest:
    """Structure for completion requests to LM Studio."""
    prompt: str
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    stop: Optional[List[str]] = None
    stream: bool = False


@dataclass
class CompletionResponse:
    """Structure for completion responses from LM Studio."""
    text: str
    tokens_used: int
    finish_reason: str
    raw_response: Dict


class LMStudioClient:
    """Client for interacting with LM Studio API."""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 1234,
        model_name: str = "qwen3-4b",
        timeout: int = 60,
        max_retries: int = 3
    ):
        """
        Initialize LM Studio client.
        
        Args:
            host: LM Studio server host
            port: LM Studio server port
            model_name: Name of loaded model
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
        """
        self.base_url = f"http://{host}:{port}"
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Test connection
        self._verify_connection()
        
    def _verify_connection(self):
        """Verify LM Studio is running and accessible."""
        try:
            response = requests.get(
                f"{self.base_url}/v1/models",
                timeout=5
            )
            response.raise_for_status()
            logger.info(f"Successfully connected to LM Studio at {self.base_url}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to connect to LM Studio: {e}")
            raise ConnectionError(
                f"Cannot connect to LM Studio at {self.base_url}. "
                "Make sure LM Studio is running with a model loaded."
            )
    
    def complete(
        self,
        request: Union[CompletionRequest, str],
        retry_count: int = 0
    ) -> CompletionResponse:
        """
        Request completion from LM Studio.
        
        Args:
            request: CompletionRequest object or prompt string
            retry_count: Current retry attempt number
            
        Returns:
            CompletionResponse with generated text
        """
        # Convert string to CompletionRequest if needed
        if isinstance(request, str):
            request = CompletionRequest(prompt=request)
        
        payload = {
            "model": self.model_name,
            "prompt": request.prompt,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "repeat_penalty": request.repeat_penalty,
            "stream": request.stream
        }
        
        if request.stop:
            payload["stop"] = request.stop
        
        try:
            response = requests.post(
                f"{self.base_url}/v1/completions",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            
            # Parse response
            completion_text = data["choices"][0]["text"]
            tokens_used = data.get("usage", {}).get("total_tokens", 0)
            finish_reason = data["choices"][0].get("finish_reason", "unknown")
            
            return CompletionResponse(
                text=completion_text,
                tokens_used=tokens_used,
                finish_reason=finish_reason,
                raw_response=data
            )
            
        except requests.exceptions.RequestException as e:
            if retry_count < self.max_retries:
                logger.warning(
                    f"Request failed (attempt {retry_count + 1}/{self.max_retries}): {e}"
                )
                time.sleep(2 ** retry_count)  # Exponential backoff
                return self.complete(request, retry_count + 1)
            else:
                logger.error(f"Request failed after {self.max_retries} retries: {e}")
                raise
    
    def chat_complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> CompletionResponse:
        """
        Request chat completion from LM Studio.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            CompletionResponse with generated text
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            
            completion_text = data["choices"][0]["message"]["content"]
            tokens_used = data.get("usage", {}).get("total_tokens", 0)
            finish_reason = data["choices"][0].get("finish_reason", "unknown")
            
            return CompletionResponse(
                text=completion_text,
                tokens_used=tokens_used,
                finish_reason=finish_reason,
                raw_response=data
            )
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Chat completion failed: {e}")
            raise
    
    def test_learning_episode(
        self,
        context_before: str,
        context_after: str,
        task: str,
        expected_improvement: bool
    ) -> Dict:
        """
        Test a learning episode by comparing performance before/after.
        
        Args:
            context_before: Initial context
            context_after: Context after learning
            task: Task to evaluate
            expected_improvement: Whether learning should have occurred
            
        Returns:
            Dict with performance metrics and learning detection
        """
        # Test before learning
        prompt_before = f"{context_before}\n\nTask: {task}\n\nAnswer:"
        response_before = self.complete(prompt_before)
        
        # Test after learning
        prompt_after = f"{context_after}\n\nTask: {task}\n\nAnswer:"
        response_after = self.complete(prompt_after)
        
        return {
            "response_before": response_before.text,
            "response_after": response_after.text,
            "expected_improvement": expected_improvement,
            "context_before": context_before,
            "context_after": context_after,
            "task": task
        }
    
    def batch_complete(
        self,
        prompts: List[str],
        batch_size: int = 4,
        **kwargs
    ) -> List[CompletionResponse]:
        """
        Process multiple prompts in batches.
        
        Args:
            prompts: List of prompt strings
            batch_size: Number of prompts to process at once
            **kwargs: Additional arguments for completion
            
        Returns:
            List of CompletionResponse objects
        """
        responses = []
        
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(prompts)-1)//batch_size + 1}")
            
            for prompt in batch:
                request = CompletionRequest(prompt=prompt, **kwargs)
                response = self.complete(request)
                responses.append(response)
        
        return responses


def create_client_from_config(config: Dict) -> LMStudioClient:
    """
    Create LM Studio client from configuration dict.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized LMStudioClient
    """
    lm_config = config.get("lm_studio", {})
    
    return LMStudioClient(
        host=lm_config.get("host", "localhost"),
        port=lm_config.get("port", 1234),
        model_name=lm_config.get("model_name", "qwen3-4b"),
        timeout=lm_config.get("timeout", 60),
        max_retries=lm_config.get("max_retries", 3)
    )


if __name__ == "__main__":
    # Test the client
    logging.basicConfig(level=logging.INFO)
    
    try:
        client = LMStudioClient()
        
        # Simple test
        response = client.complete("What is 2 + 2?")
        print(f"Response: {response.text}")
        print(f"Tokens used: {response.tokens_used}")
        
        # Chat test
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain what machine learning is in one sentence."}
        ]
        chat_response = client.chat_complete(messages)
        print(f"\nChat response: {chat_response.text}")
        
    except Exception as e:
        print(f"Error: {e}")
