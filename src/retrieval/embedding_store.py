"""
EmbeddingStore - Read-only unified embedding storage for SemRAG.

Loads precomputed embeddings from disk and provides deterministic,
read-only access. No recomputation or persistence.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Literal, Optional
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingStore:
    """Unified read-only access to precomputed embeddings.
    
    Loads embeddings only once from disk:
    - chunk_embeddings.pkl
    - entity_embeddings.pkl
    - community_embeddings.pkl
    
    Provides deterministic, read-only access via get() and has().
    Does NOT recompute, persist, or modify embeddings.
    """
    
    def __init__(self, embedding_dir: Path):
        """Initialize embedding store by loading all embeddings from disk.
        
        Args:
            embedding_dir: Path to directory containing embedding files
                Expected to contain:
                - chunk_embeddings.pkl
                - entity_embeddings.pkl
                - community_embeddings.pkl
        """
        self.embedding_dir = Path(embedding_dir)
        
        # Initialize storage dictionaries
        self._chunk_embeddings: Dict[str, np.ndarray] = {}
        self._entity_embeddings: Dict[str, np.ndarray] = {}
        self._community_embeddings: Dict[str, np.ndarray] = {}
        
        # Load all embeddings
        self._load_embeddings()
        
        logger.info(
            f"EmbeddingStore initialized from {self.embedding_dir}: "
            f"{len(self._chunk_embeddings)} chunks, "
            f"{len(self._entity_embeddings)} entities, "
            f"{len(self._community_embeddings)} communities"
        )
    
    def _load_embeddings(self) -> None:
        """Load all embeddings from disk.
        
        Handles nested structures in entity embeddings file.
        
        Raises:
            FileNotFoundError: If expected embedding files are missing
            ValueError: If embedding loading fails
        """
        chunk_file = self.embedding_dir / "chunk_embeddings.pkl"
        entity_file = self.embedding_dir / "entity_embeddings.pkl"
        community_file = self.embedding_dir / "community_embeddings.pkl"
        
        # Load chunk embeddings
        if chunk_file.exists():
            try:
                with open(chunk_file, "rb") as f:
                    chunk_data = pickle.load(f)
                self._chunk_embeddings = {
                    self._normalize_chunk_id(k): np.array(v, dtype=np.float32)
                    for k, v in chunk_data.items()
                }
                logger.info(f"Loaded {len(self._chunk_embeddings)} chunk embeddings")
            except Exception as e:
                logger.error(f"Failed to load chunk embeddings: {e}")
                raise ValueError(f"Cannot load chunk embeddings from {chunk_file}: {e}")
        else:
            logger.warning(f"Chunk embeddings not found at {chunk_file}")
        
        # Load entity embeddings - handle nested structure
        if entity_file.exists():
            try:
                with open(entity_file, "rb") as f:
                    entity_data = pickle.load(f)
                
                # Handle nested structure: data may have "chunks" and "entities" keys
                # Extract actual entity embeddings
                self._entity_embeddings = {}
                
                for key, value in entity_data.items():
                    # Skip the metadata keys
                    if key in ("chunks", "entities"):
                        # If these are dicts containing embeddings, process them
                        if isinstance(value, dict):
                            if key == "chunks":
                                # chunks dict under "chunks" key: extract embeddings
                                for chunk_key, chunk_val in value.items():
                                    if isinstance(chunk_val, (list, tuple, np.ndarray)):
                                        self._chunk_embeddings[self._normalize_chunk_id(chunk_key)] = np.array(
                                            chunk_val, dtype=np.float32
                                        )
                            elif key == "entities":
                                # entities dict: recurse into it
                                for entity_key, entity_val in value.items():
                                    if isinstance(entity_val, (list, tuple, np.ndarray)):
                                        self._entity_embeddings[entity_key] = np.array(
                                            entity_val, dtype=np.float32
                                        )
                    # Direct embeddings (entity names as keys)
                    elif isinstance(value, (list, tuple, np.ndarray)):
                        self._entity_embeddings[key] = np.array(value, dtype=np.float32)
                
                logger.info(f"Loaded {len(self._entity_embeddings)} entity embeddings")
            except Exception as e:
                logger.error(f"Failed to load entity embeddings: {e}")
                raise ValueError(f"Cannot load entity embeddings from {entity_file}: {e}")
        else:
            logger.warning(f"Entity embeddings not found at {entity_file}")
        
        # Load community embeddings
        if community_file.exists():
            try:
                with open(community_file, "rb") as f:
                    community_data = pickle.load(f)
                self._community_embeddings = {
                    k: np.array(v, dtype=np.float32)
                    for k, v in community_data.items()
                }
                logger.info(f"Loaded {len(self._community_embeddings)} community embeddings")
            except Exception as e:
                logger.error(f"Failed to load community embeddings: {e}")
                raise ValueError(f"Cannot load community embeddings from {community_file}: {e}")
        else:
            logger.warning(f"Community embeddings not found at {community_file}")
    
    @staticmethod
    def _normalize_chunk_id(chunk_id: str) -> str:
        """Normalize chunk ID to standard format."""
        if str(chunk_id).startswith("chunk_chunk_"):
            return str(chunk_id).replace("chunk_chunk_", "chunk_")
        if not str(chunk_id).startswith("chunk_"):
            return f"chunk_{chunk_id}"
        return str(chunk_id)
    
    def get(
        self,
        kind: Literal["chunk", "entity", "community"],
        key: str
    ) -> Optional[np.ndarray]:
        """Get an embedding by kind and key.
        
        Args:
            kind: Type of embedding ("chunk", "entity", or "community")
            key: Key for the embedding
                - For chunks: chunk ID (e.g., "chunk_0001")
                - For entities: entity node name
                - For communities: community ID (int or str)
        
        Returns:
            Embedding as np.ndarray, or None if not found
        """
        if kind == "chunk":
            normalized_key = self._normalize_chunk_id(key)
            return self._chunk_embeddings.get(normalized_key)
        elif kind == "entity":
            return self._entity_embeddings.get(key)
        elif kind == "community":
            return self._community_embeddings.get(key)
        else:
            raise ValueError(f"Invalid embedding kind: {kind}. Use 'chunk', 'entity', or 'community'")
    
    def has(
        self,
        kind: Literal["chunk", "entity", "community"],
        key: str
    ) -> bool:
        """Check if an embedding exists.
        
        Args:
            kind: Type of embedding ("chunk", "entity", or "community")
            key: Key for the embedding
        
        Returns:
            True if embedding exists, False otherwise
        """
        return self.get(kind, key) is not None
    
    def get_all(
        self,
        kind: Literal["chunk", "entity", "community"]
    ) -> Dict[str, np.ndarray]:
        """Get all embeddings of a given kind.
        
        Args:
            kind: Type of embedding
        
        Returns:
            Dictionary mapping keys to embeddings
        """
        if kind == "chunk":
            return dict(self._chunk_embeddings)
        elif kind == "entity":
            return dict(self._entity_embeddings)
        elif kind == "community":
            return dict(self._community_embeddings)
        else:
            raise ValueError(f"Invalid embedding kind: {kind}")
    
    def count(self, kind: Literal["chunk", "entity", "community"]) -> int:
        """Count embeddings of a given kind.
        
        Args:
            kind: Type of embedding
        
        Returns:
            Number of embeddings
        """
        if kind == "chunk":
            return len(self._chunk_embeddings)
        elif kind == "entity":
            return len(self._entity_embeddings)
        elif kind == "community":
            return len(self._community_embeddings)
        else:
            raise ValueError(f"Invalid embedding kind: {kind}")
