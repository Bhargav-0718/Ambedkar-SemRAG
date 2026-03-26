"""
Local search retriever using entities + semantic similarity.
Clean, deterministic, SemRAG-safe implementation.

Uses precomputed embeddings from EmbeddingStore.
No cache management, computation, or persistence during retrieval.
"""

import numpy as np
import logging
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def normalize_chunk_id(chunk_id: str) -> str:
    """Ensure chunk IDs are consistently formatted."""
    if str(chunk_id).startswith("chunk_chunk_"):
        return str(chunk_id).replace("chunk_chunk_", "chunk_")
    if not str(chunk_id).startswith("chunk_"):
        return f"chunk_{chunk_id}"
    return str(chunk_id)


class LocalSearch:
    """Entity-aware local retriever for SemRAG.
    
    Retrieves relevant chunks using:
    1. Entity search (semantic similarity + frequency boost)
    2. Entity → chunk graph expansion
    3. Chunk ranking (semantic similarity + graph weight)
    
    All embeddings must be precomputed and loaded via EmbeddingStore.
    This class is read-only during retrieval.
    """

    def __init__(
        self,
        graph,
        embedding_store,
        embedding_function,
        top_k_entities: int = 10,
        top_k_chunks: int = 15,
        similarity_weight: float = 0.7,
        graph_weight: float = 0.3,
    ):
        """Initialize LocalSearch.
        
        Args:
            graph: NetworkX knowledge graph
            embedding_store: EmbeddingStore instance for read-only embedding access
            embedding_function: Function to compute query embeddings (NOT for caching)
            top_k_entities: Top entities to find for query
            top_k_chunks: Top chunks to retrieve
            similarity_weight: Weight for semantic similarity (vs graph weight)
            graph_weight: Weight for graph-based relevance
        """
        self.graph = graph
        self.embedding_store = embedding_store
        self.embedding_function = embedding_function

        self.top_k_entities = top_k_entities
        self.top_k_chunks = top_k_chunks
        self.similarity_weight = similarity_weight
        self.graph_weight = graph_weight
        
        # Validate that embeddings are available
        if self.embedding_store.count("entity") == 0:
            raise ValueError("No entity embeddings available in EmbeddingStore")
        if self.embedding_store.count("chunk") == 0:
            raise ValueError("No chunk embeddings available in EmbeddingStore")

    # ------------------------------------------------------------------
    # ENTITY SEARCH
    # ------------------------------------------------------------------

    def find_relevant_entities(self, query: str) -> List[Tuple[str, float]]:
        """Find top-k entities relevant to query.
        
        Args:
            query: User query
        
        Returns:
            List of (entity_node, relevance_score) tuples, sorted by score
        """
        query_emb = np.array(self.embedding_function(query), dtype=np.float32).reshape(1, -1)
        scores = []

        # Iterate over all entity embeddings from store
        entity_embeddings = self.embedding_store.get_all("entity")
        
        for entity_node, entity_emb in entity_embeddings.items():
            try:
                # Compute semantic similarity
                emb_array = np.array(entity_emb, dtype=np.float32).reshape(1, -1)
                sim = cosine_similarity(query_emb, emb_array)[0][0]

                # Boost by frequency in graph
                freq = self.graph.nodes[entity_node].get("frequency", 1)
                boosted = sim * (1.0 + np.log1p(freq) * 0.1)

                scores.append((entity_node, float(boosted)))
            except Exception as e:
                logger.warning(f"Error computing similarity for entity {entity_node}: {e}")
                continue

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:self.top_k_entities]

    # ------------------------------------------------------------------
    # ENTITY → CHUNK EXPANSION
    # ------------------------------------------------------------------

    def get_candidate_chunks(
        self,
        entities: List[Tuple[str, float]]
    ) -> Dict[str, float]:
        """
        Returns chunk_id -> accumulated entity relevance score
        """
        chunk_scores: Dict[str, float] = {}

        for entity_node, entity_score in entities:
            for neighbor in self.graph.neighbors(entity_node):
                if str(neighbor).startswith("chunk_"):
                    cid = normalize_chunk_id(neighbor)
                    chunk_scores[cid] = chunk_scores.get(cid, 0.0) + entity_score

        return chunk_scores

    # ------------------------------------------------------------------
    # CHUNK RANKING
    # ------------------------------------------------------------------

    def rank_chunks(
        self,
        query: str,
        candidate_chunks: Dict[str, float]
    ) -> List[Tuple[str, float]]:
        """Rank chunks by combined semantic + graph relevance.
        
        Formula:
            final_score = similarity_weight * semantic_sim + graph_weight * normalized_graph_score
        
        Args:
            query: User query
            candidate_chunks: Dict mapping chunk_id to accumulated entity scores
        
        Returns:
            List of (chunk_id, score) tuples, sorted by score descending
        """
        query_emb = np.array(self.embedding_function(query), dtype=np.float32).reshape(1, -1)
        results = []

        for cid, graph_score in candidate_chunks.items():
            # Get chunk embedding from store
            chunk_emb = self.embedding_store.get("chunk", cid)
            
            if chunk_emb is None:
                logger.warning(f"Chunk embedding not found in store: {cid}")
                continue
            
            try:
                # Compute semantic similarity
                emb_array = np.array(chunk_emb, dtype=np.float32).reshape(1, -1)
                sim = cosine_similarity(query_emb, emb_array)[0][0]

                # Combine scores
                final_score = (
                    self.similarity_weight * sim
                    + self.graph_weight * min(graph_score, 1.0)
                )

                results.append((cid, float(final_score)))
            except Exception as e:
                logger.warning(f"Error ranking chunk {cid}: {e}")
                continue

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    # ------------------------------------------------------------------
    # MAIN SEARCH
    # ------------------------------------------------------------------

    def search(self, query: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Perform local search for query.
        
        Process:
        1. Find top-k relevant entities via semantic similarity
        2. Expand to candidate chunks via graph edges
        3. Rank chunks by combined semantic + graph relevance
        4. Return top-k chunks with metadata
        
        Args:
            query: User query
            chunks: List of chunk dictionaries with 'chunk_id' and 'text' fields
        
        Returns:
            Dictionary with keys:
            - chunks: List of top-k chunk texts
            - chunk_ids: List of top-k chunk IDs
            - entities: List of (entity, score) tuples
            - num_candidates: Total candidate chunks found
        """
        logger.info(f"LocalSearch query: {query}")

        # Find relevant entities
        entities = self.find_relevant_entities(query)
        if not entities:
            logger.warning("No relevant entities found")
        
        # Expand to candidate chunks via graph
        candidate_chunks = self.get_candidate_chunks(entities)
        if not candidate_chunks:
            logger.warning(f"No candidate chunks found for {len(entities)} entities")
        
        # Rank chunks
        ranked_chunks = self.rank_chunks(query, candidate_chunks)
        top_chunks = ranked_chunks[:self.top_k_chunks]

        # Build chunk text map
        chunk_map = {
            normalize_chunk_id(c["chunk_id"]): c["text"]
            for c in chunks
        }

        return {
            "chunks": [chunk_map[cid] for cid, _ in top_chunks if cid in chunk_map],
            "chunk_ids": [cid for cid, _ in top_chunks],
            "entities": entities,
            "num_candidates": len(candidate_chunks),
        }
