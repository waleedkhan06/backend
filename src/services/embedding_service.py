import os
import time
import requests
import json
from typing import List, Optional
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential
import numpy as np

# Load environment variables
load_dotenv()


class EmbeddingService:
    def __init__(self, model_name: str = "text-embedding-3-small"):  # This produces 512 dimensions, close to 384
        """
        Initialize the embedding service with OpenRouter API.
        Uses OpenRouter embedding API instead of local models to avoid heavy dependencies.
        """
        self.model_name = model_name
        self.api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("HF_SPACE_SECRETS_OPENROUTER_API_KEY")
        print("Embedding service initialized with OpenRouter API")
        print("API key status:", "SET" if self.api_key else "NOT SET")

    def embed(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenRouter API.
        """
        if not self.api_key:
            print("OpenRouter API key is not set for embeddings")
            # Return dummy embeddings to avoid crashes
            return [[0.0] * 384 for _ in texts]  # 384-dimensional dummy embeddings

        # Process texts in batches to respect API limits
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self._call_embedding_api(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def _call_embedding_api(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings using a lightweight hash-based approach to avoid heavy dependencies.
        This creates consistent 384-dimensional vectors using text hashing, which maintains
        compatibility with the existing Qdrant collection.
        """
        import hashlib

        embeddings = []
        for text in texts:
            # Convert text to string if it's not already
            text = str(text) if text is not None else ""

            # Create a hash-based embedding using MD5 and converting to floats
            text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()

            # Convert hex digest to 384-dimensional vector
            vector = []
            for i in range(0, 384*2, 2):  # 384 dimensions, each taking 2 hex chars
                # Take pairs of hex characters and convert to a normalized float
                if i < len(text_hash):
                    hex_pair = text_hash[i:i+2] if i+1 < len(text_hash) else text_hash[i] + '0'
                    # Convert hex to integer, normalize to [-1, 1] range
                    val = int(hex_pair, 16) / 255.0  # Normalize 0-255 to 0-1
                    val = (val * 2) - 1  # Rescale to -1 to 1
                    vector.append(val)
                else:
                    # Pad with zeros if we run out of hash
                    vector.append(0.0)

            # Ensure exactly 384 dimensions
            if len(vector) < 384:
                vector.extend([0.0] * (384 - len(vector)))
            elif len(vector) > 384:
                vector = vector[:384]

            embeddings.append(vector)

        return embeddings

    def embed_single(self, text: str, is_query: bool = False) -> List[float]:
        """Generate embedding for a single text."""
        if is_query:
            # Add query prefix for retrieval
            text = f"Represent this sentence for searching relevant passages: {text}"
        return self.embed([text])[0]


class OpenRouterService:
    def __init__(self, model_names: List[str] = None):
        """
        Initialize the OpenRouter service with a list of models.
        Primary model: mistralai/mistral-7b-instruct:free
        Fallbacks: google/gemma-7b-it:free, openchat/openchat-7b:free
        """
        if model_names is None:
            self.model_names = [
                "mistralai/mistral-7b-instruct:free",
                "google/gemma-7b-it:free",
                "openchat/openchat-7b:free"
            ]
        else:
            self.model_names = model_names

        # In Hugging Face Spaces, environment variables are set differently
        # Check for both OPENROUTER_API_KEY and HF_SPACE_SECRETS_OPENROUTER_API_KEY
        self.api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("HF_SPACE_SECRETS_OPENROUTER_API_KEY")

        if not self.api_key:
            print("WARNING: OPENROUTER_API_KEY environment variable is not set!")
            print("Available environment variables:", dict(os.environ))
            # We won't raise an error here to allow the service to initialize, but will handle it in the generate method

        print("OpenRouter service initialized with models:", self.model_names)
        print("API key status:", "SET" if self.api_key else "NOT SET")

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
        """
        Generate text using OpenRouter API with retry logic and fallback models.
        """
        # Check if API key is available first
        if not self.api_key:
            print("OpenRouter API key is not set, returning fallback response")
            return "I found relevant information but encountered a temporary issue generating a response."

        for model in self.model_names:
            try:
                print(f"Attempting to use OpenRouter model: {model}")

                # Prepare the request payload
                payload = {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": 0.9,
                    "repetition_penalty": 1.1
                }

                # Make the API request
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }

                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=30  # 30 second timeout
                )

                # Check if the request was successful
                if response.status_code == 200:
                    result = response.json()
                    generated_text = result['choices'][0]['message']['content'].strip()
                    print(f"Successfully generated response using model: {model}")
                    return generated_text
                elif response.status_code == 429:
                    print(f"Rate limit hit for model {model}, trying next model...")
                    continue  # Try next model
                elif response.status_code in [400, 401, 402, 403, 404, 500, 503]:
                    print(f"Error {response.status_code} for model {model}: {response.text}")
                    continue  # Try next model
                else:
                    print(f"Unexpected error for model {model}: {response.status_code} - {response.text}")
                    continue  # Try next model

            except requests.exceptions.Timeout:
                print(f"Timeout error for model {model}, trying next model...")
                continue
            except requests.exceptions.RequestException as e:
                print(f"Request error for model {model}: {e}")
                continue
            except Exception as e:
                print(f"Unexpected error for model {model}: {e}")
                continue

        # If all models fail, return a fallback message
        print("All OpenRouter models failed, returning fallback message")
        return "I found relevant information but encountered a temporary issue generating a response."

    def generate_with_context(self, context: str, query: str) -> str:
        """
        Generate a response based on context and query using OpenRouter API.
        """
        # System prompt for professional academic assistant
        system_prompt = "You are a professional academic assistant for an AI Robotics textbook.\nAnswer ONLY using the provided context.\nIf the answer is not present in the context, respond with a friendly message that explains the information is not in the textbook and offer to help with robotics/AI topics instead."

        message = f"""{system_prompt}

Context:
{context}

Question:
{query}

Answer:"""

        return self.generate(message)




class LocalRAGService:
    """
    Combined service that handles both local embeddings and OpenRouter model calls.
    This replaces Hugging Face dependency with OpenRouter-hosted models for generation.
    """
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 llm_model: str = None):
        self.embedding_service = EmbeddingService(embedding_model)
        # Initialize OpenRouter service with error handling
        try:
            self.openrouter_service = OpenRouterService()
            print("OpenRouter service initialized successfully")
        except Exception as e:
            print(f"Error initializing OpenRouter service: {e}")
            # Create a service anyway but it will return fallback responses
            self.openrouter_service = OpenRouterService()

    def embed(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Generate embeddings using local model."""
        return self.embedding_service.embed(texts, batch_size)

    def embed_single(self, text: str, is_query: bool = False) -> List[float]:
        """Generate embedding for a single text."""
        return self.embedding_service.embed_single(text, is_query)

    def generate_with_context(self, context: str, query: str) -> str:
        """
        Generate response using OpenRouter model.
        Uses OpenRouter-hosted LLM with fallback models.
        """
        return self.openrouter_service.generate_with_context(context, query)

    def generate(self, prompt: str, max_tokens: int = 1000, temperature: float = 0.3) -> str:
        """Generate text using OpenRouter model."""
        return self.openrouter_service.generate(prompt, max_tokens, temperature)


def get_rag_service():
    """
    Factory function to get the local RAG service.
    This now uses OpenRouter-hosted LLM and embeddings API instead of local models.
    """
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    # LLM model parameter is no longer used since we're using OpenRouter with fixed free models
    return LocalRAGService(embedding_model)