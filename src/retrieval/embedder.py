"""
Embedding utility for SemRAG retrieval.
Wraps Google GenAI text-embedding-004 model.
"""

import logging
from typing import List, Union, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Import Langfuse for observability
try:
    from src.utils.langfuse_client import get_langfuse_client
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False


class Embedder:
    """Embedding wrapper for Google GenAI."""
    
    def __init__(self, genai_client, model: str = "models/text-embedding-004", trace_langfuse: bool = True):
        """Initialize embedder.
        
        Args:
            genai_client: Google GenAI client instance
            model: Embedding model name
            trace_langfuse: Whether to trace embedding calls to Langfuse
        """
        self.genai_client = genai_client
        self.model = model
        self.trace_langfuse = trace_langfuse and LANGFUSE_AVAILABLE
        self.langfuse_client = None
        
        if self.trace_langfuse:
            try:
                self.langfuse_client = get_langfuse_client()
            except Exception as e:
                logger.warning(f"Failed to get Langfuse client: {e}")
                self.trace_langfuse = False
        
    def __call__(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """Generate embeddings for text(s).
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Single embedding vector or list of embedding vectors
        """
        is_single = isinstance(text, str)
        texts = [text] if is_single else text
        
        try:
            response = self.genai_client.models.embed_content(
                model=self.model,
                contents=texts,
            )
            
            if hasattr(response, 'embeddings'):
                embeddings = [emb.values for emb in response.embeddings]
            else:
                embeddings = [response.embedding]
            
            # Log to Langfuse
            if self.trace_langfuse and self.langfuse_client:
                try:
                    # Estimate tokens: ~0.33 tokens per character
                    token_count = sum(len(t) // 3 for t in texts)
                    logger.debug(f"Logging to Langfuse: {token_count} tokens, {len(embeddings)} embeddings")
                    self.langfuse_client.trace_embedding_call(
                        operation="text-embedding",
                        model=self.model,
                        token_count=token_count,
                        num_embeddings=len(embeddings),
                        metadata={"texts_count": len(texts)}
                    )
                except Exception as e:
                    logger.debug(f"Failed to log embedding to Langfuse: {e}")
            
            return embeddings[0] if is_single else embeddings
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            # Return zero vector(s) as fallback
            dim = 768  # text-embedding-004 dimension
            return [0.0] * dim if is_single else [[0.0] * dim] * len(texts)
    
    def get_embeddings_batch(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """Generate embeddings for texts in batches.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts per batch
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        total_tokens = 0
        total_embeddings = 0
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = self.genai_client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
                
                if hasattr(response, 'embeddings'):
                    batch_embeddings = [emb.values for emb in response.embeddings]
                else:
                    batch_embeddings = [response.embedding]
                
                all_embeddings.extend(batch_embeddings)
                total_embeddings += len(batch_embeddings)
                total_tokens += sum(len(t) // 3 for t in batch)
                
            except Exception as e:
                logger.error(f"Batch embedding failed for batch {i//batch_size}: {e}")
                # Add zero vectors for failed batch
                dim = 768
                all_embeddings.extend([[0.0] * dim] * len(batch))
                total_embeddings += len(batch)
        
        # Log total batch embedding to Langfuse
        if self.trace_langfuse and self.langfuse_client:
            try:
                self.langfuse_client.trace_embedding_call(
                    operation="text-embedding-batch",
                    model=self.model,
                    token_count=total_tokens,
                    num_embeddings=total_embeddings,
                    metadata={"batch_size": batch_size, "total_texts": len(texts)}
                )
            except Exception as e:
                logger.debug(f"Failed to log batch embedding to Langfuse: {e}")
        
        return all_embeddings
