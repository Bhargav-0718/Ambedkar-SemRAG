"""
Retrieval Module (Step 8).
Implements local + global SemRAG retrieval.
"""

import logging
import pickle
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    LOCAL_RETRIEVAL_TOP_K,
    GLOBAL_RETRIEVAL_TOP_K,
    DATA_DIR,
)

logger = logging.getLogger(__name__)


class SemRAGRetriever:
    """
    SemRAG retrieval system.
    
    Two-stage retrieval:
    1. Local: Semantic search over chunks (precision)
    2. Global: Community-based retrieval (ideological grounding)
    
    Results are merged, deduplicated, and ranked.
    """
    
    def __init__(self, index_dir: Path):
        """
        Initialize retriever.
        
        Args:
            index_dir: Directory containing indexes
        """
        self.index_dir = index_dir
        
        if GENAI_AVAILABLE:
            self.genai_client = genai.Client(api_key=GOOGLE_API_KEY)
        else:
            raise RuntimeError("google-genai required for retrieval")
        
        # Load indexes
        self.local_index = self.load_local_index()
        self.global_index = self.load_global_index()
        
        logger.info("SemRAG retriever initialized")
    
    def load_local_index(self) -> Dict[str, Any]:
        """Load local index from disk."""
        local_path = self.index_dir / "local_index.pkl"
        
        if not local_path.exists():
            raise FileNotFoundError(f"Local index not found: {local_path}")
        
        with open(local_path, "rb") as f:
            index = pickle.load(f)
        
        logger.info(f"Loaded local index: {len(index['chunk_ids'])} chunks")
        return index
    
    def load_global_index(self) -> Dict[str, Any]:
        """Load global index from disk."""
        global_path = self.index_dir / "global_index.json"
        
        if not global_path.exists():
            raise FileNotFoundError(f"Global index not found: {global_path}")
        
        with open(global_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        
        logger.info(f"Loaded global index: {len(index['communities'])} communities")
        return index
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for query.
        
        Args:
            query: User query
        
        Returns:
            Query embedding
        """
        # Use correct google.genai API
        result = self.genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
        )
        
        return np.array(result.embedding.values)
    
    def local_retrieval(
        self,
        query: str,
        top_k: int = LOCAL_RETRIEVAL_TOP_K
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Local semantic search over chunks.
        
        Args:
            query: User query
            top_k: Number of results
        
        Returns:
            List of (chunk_id, score, chunk_data) tuples
        """
        logger.debug(f"Local retrieval for: {query}")
        
        # Embed query
        query_embedding = self.embed_query(query)
        
        # Compute similarities
        chunk_embeddings = self.local_index["embeddings"]
        similarities = np.dot(chunk_embeddings, query_embedding) / (
            np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk_id = self.local_index["chunk_ids"][idx]
            score = float(similarities[idx])
            chunk_data = self.local_index["chunks"][chunk_id]
            annotation = self.local_index["annotations"].get(chunk_id, {})
            
            results.append((chunk_id, score, {
                "chunk": chunk_data,
                "annotation": annotation,
                "retrieval_type": "local"
            }))
        
        logger.debug(f"  Retrieved {len(results)} chunks (local)")
        return results
    
    def global_retrieval(
        self,
        query: str,
        top_k: int = GLOBAL_RETRIEVAL_TOP_K
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Global community-based retrieval.
        
        Args:
            query: User query
            top_k: Number of communities
        
        Returns:
            List of (chunk_id, score, chunk_data) tuples from top communities
        """
        logger.debug(f"Global retrieval for: {query}")
        
        # Embed query
        query_embedding = self.embed_query(query)
        
        # Embed community summaries
        communities = self.global_index["communities"]
        summaries = [c["summary"] for c in communities]
        
        # Use correct google.genai API
        resp = self.genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=summaries,
        )
        if hasattr(resp, 'embeddings'):
            summary_embeddings = np.array([np.array(emb.values) for emb in resp.embeddings])
        else:
            summary_embeddings = np.array([np.array(resp.embedding.values)])
        
        # Compute similarities
        similarities = np.dot(summary_embeddings, query_embedding) / (
            np.linalg.norm(summary_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k communities
        top_community_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Extract chunks from top communities
        results = []
        for comm_idx in top_community_indices:
            community = communities[comm_idx]
            community_score = float(similarities[comm_idx])
            
            # Get all chunks from this community
            for chunk_id in community["chunk_ids"]:
                if chunk_id in self.local_index["chunks"]:
                    chunk_data = self.local_index["chunks"][chunk_id]
                    annotation = self.local_index["annotations"].get(chunk_id, {})
                    
                    results.append((chunk_id, community_score, {
                        "chunk": chunk_data,
                        "annotation": annotation,
                        "retrieval_type": "global",
                        "community_id": community["community_id"]
                    }))
        
        logger.debug(f"  Retrieved {len(results)} chunks from {len(top_community_indices)} communities (global)")
        return results
    
    def merge_and_rank(
        self,
        local_results: List[Tuple[str, float, Dict[str, Any]]],
        global_results: List[Tuple[str, float, Dict[str, Any]]],
        final_top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Merge local and global results, deduplicate, and rank.
        
        Args:
            local_results: Results from local retrieval
            global_results: Results from global retrieval
            final_top_k: Final number of results
        
        Returns:
            Ranked list of chunk dictionaries
        """
        # Combine results
        all_results = {}
        
        # Add local results
        for chunk_id, score, data in local_results:
            if chunk_id not in all_results:
                all_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "local_score": score,
                    "global_score": 0.0,
                    "chunk": data["chunk"],
                    "annotation": data["annotation"],
                    "sources": ["local"]
                }
            else:
                all_results[chunk_id]["local_score"] = score
                all_results[chunk_id]["sources"].append("local")
        
        # Add global results
        for chunk_id, score, data in global_results:
            if chunk_id not in all_results:
                all_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "local_score": 0.0,
                    "global_score": score,
                    "chunk": data["chunk"],
                    "annotation": data["annotation"],
                    "sources": ["global"],
                    "community_id": data.get("community_id")
                }
            else:
                all_results[chunk_id]["global_score"] = score
                all_results[chunk_id]["sources"].append("global")
                all_results[chunk_id]["community_id"] = data.get("community_id")
        
        # Compute combined score (weighted average)
        for chunk_id, data in all_results.items():
            # Prioritize chunks from both retrieval methods
            if len(data["sources"]) > 1:
                combined_score = 0.6 * data["local_score"] + 0.4 * data["global_score"] + 0.2  # Boost
            else:
                combined_score = 0.6 * data["local_score"] + 0.4 * data["global_score"]
            
            data["combined_score"] = combined_score
        
        # Sort by combined score
        ranked_results = sorted(
            all_results.values(),
            key=lambda x: x["combined_score"],
            reverse=True
        )[:final_top_k]
        
        logger.info(f"Retrieved {len(ranked_results)} chunks (merged from local+global)")
        return ranked_results
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_global: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Main retrieval method.
        
        Args:
            query: User query
            top_k: Number of final results
            use_global: Whether to use global retrieval
        
        Returns:
            Ranked list of retrieved chunks
        """
        logger.info(f"Retrieving for query: {query}")
        
        # Local retrieval
        local_results = self.local_retrieval(query, top_k=LOCAL_RETRIEVAL_TOP_K)
        
        if use_global:
            # Global retrieval
            global_results = self.global_retrieval(query, top_k=GLOBAL_RETRIEVAL_TOP_K)
            
            # Merge and rank
            final_results = self.merge_and_rank(local_results, global_results, final_top_k=top_k)
        else:
            # Use only local results
            final_results = [
                {
                    "chunk_id": chunk_id,
                    "local_score": score,
                    "global_score": 0.0,
                    "combined_score": score,
                    "chunk": data["chunk"],
                    "annotation": data["annotation"],
                    "sources": ["local"]
                }
                for chunk_id, score, data in local_results[:top_k]
            ]
        
        return final_results


def create_retriever(index_dir: Path = None) -> SemRAGRetriever:
    """
    Create and return a SemRAG retriever.
    
    Args:
        index_dir: Directory containing indexes (default: data/indexes)
    
    Returns:
        Initialized retriever
    """
    if index_dir is None:
        index_dir = DATA_DIR / "indexes"
    
    return SemRAGRetriever(index_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    index_dir = DATA_DIR / "indexes"
    
    if (index_dir / "local_index.pkl").exists():
        retriever = create_retriever(index_dir)
        
        # Test query
        test_query = "What are the key governance reforms discussed?"
        results = retriever.retrieve(test_query, top_k=5)
        
        print(f"\nRetrieved {len(results)} chunks for: {test_query}")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['chunk_id']} (score: {result['combined_score']:.3f})")
            print(f"   Sources: {result['sources']}")
            print(f"   Text: {result['chunk']['text'][:200]}...")
    else:
        print(f"Indexes not found in {index_dir}")
        print("  Run semrag_index.py first")
