"""
Global search retriever using community summaries.
Part of SemRAG hybrid retrieval system.

Uses precomputed embeddings from EmbeddingStore.
No cache management, computation, or persistence during retrieval.
"""

import numpy as np
from typing import Dict, Any, Tuple, List
import logging
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class GlobalSearch:
    """Global search retriever using community summaries.
    
    Retrieves relevant community summaries using:
    1. Community embedding similarity to query
    2. Semantic relevance ranking
    
    All embeddings must be precomputed and loaded via EmbeddingStore.
    This class is read-only during retrieval.
    """
    
    def __init__(
        self,
        embedding_store,
        embedding_function,
        top_k_communities: int = 5,
    ):
        """Initialize global search.
        
        Args:
            embedding_store: EmbeddingStore instance for read-only embedding access
            embedding_function: Function to compute query embeddings (NOT for caching)
            top_k_communities: Number of communities to retrieve
        """
        self.embedding_store = embedding_store
        self.embedding_function = embedding_function
        self.top_k_communities = top_k_communities
        
        # Validate that community embeddings are available
        if self.embedding_store.count("community") == 0:
            logger.warning("No community embeddings available in EmbeddingStore")
    
    def rank_communities(
        self, 
        query: str, 
        community_summaries: Dict[int, str]
    ) -> List[Tuple[int, float]]:
        """Rank communities by relevance to query.
        
        Args:
            query: User query
            community_summaries: Dictionary mapping community_id to summary text
            
        Returns:
            List of (community_id, score) tuples sorted by score descending
        """
        query_embedding = np.array(
            self.embedding_function(query),
            dtype=np.float32
        ).reshape(1, -1)
        
        community_scores = []
        
        for comm_id in community_summaries.keys():
            # Get community embedding from store
            comm_embedding = self.embedding_store.get("community", comm_id)
            
            if comm_embedding is None:
                logger.warning(f"Community embedding not found in store: {comm_id}")
                continue
            
            try:
                # Compute cosine similarity
                emb_array = np.array(comm_embedding, dtype=np.float32).reshape(1, -1)
                similarity = cosine_similarity(query_embedding, emb_array)[0][0]
                community_scores.append((comm_id, float(similarity)))
            except Exception as e:
                logger.warning(f"Error computing similarity for community {comm_id}: {e}")
                continue
        
        # Sort by score descending
        community_scores.sort(key=lambda x: x[1], reverse=True)
        
        return community_scores
    
    def search(
        self, 
        query: str, 
        community_summaries: Dict[int, str]
    ) -> Dict[str, Any]:
        """Perform global search to retrieve relevant community summaries.
        
        Args:
            query: User query
            community_summaries: Dictionary mapping community_id to summary text
            
        Returns:
            Dictionary with keys:
            - community_summaries: List of top-k community summary texts
            - community_ids: List of top-k community IDs
            - num_communities: Total number of communities available
            - community_scores: List of (community_id, score) tuples for top-k
        """
        logger.info(f"Performing global search for query: {query}")
        
        # Rank communities by relevance
        ranked_communities = self.rank_communities(query, community_summaries)
        
        if not ranked_communities:
            logger.warning("No communities were ranked")
        
        # Get top-k community IDs
        top_community_ids = [
            comm_id for comm_id, score in ranked_communities[:self.top_k_communities]
        ]
        
        # Retrieve community summary texts
        retrieved_summaries = [
            community_summaries[comm_id] 
            for comm_id in top_community_ids 
            if comm_id in community_summaries
        ]
        
        return {
            "community_summaries": retrieved_summaries,
            "community_ids": top_community_ids,
            "num_communities": len(community_summaries),
            "community_scores": ranked_communities[:self.top_k_communities]
        }
