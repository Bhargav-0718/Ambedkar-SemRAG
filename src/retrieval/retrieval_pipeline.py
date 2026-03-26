"""
SemRAG Retrieval Pipeline - Step 7

Implements hybrid retrieval combining:
- Local Search: Entity-based chunk retrieval
- Global Search: Community summary retrieval  
- Hybrid Ranking: Weighted combination

Based on the SemRAG paper architecture.
"""

import logging
import sys
import json
import pickle
from pathlib import Path
from typing import Dict, Any, List, Optional
import networkx as nx

# Add src directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (
    CHUNKS_FILE,
    ENTITIES_DIR,
    GRAPH_FILE,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    ensure_directories,
)

from src.retrieval.embedder import Embedder
from src.retrieval.embedding_store import EmbeddingStore
from src.retrieval.local_search import LocalSearch
from src.retrieval.global_search import GlobalSearch
from src.retrieval.ranker import Ranker
from src.retrieval.retrieval_metrics import RetrievalEvaluator

# Import Langfuse for observability (stub unless you add a private observability layer)
try:
    from src.utils.langfuse_client import LangfuseClient
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,  # Changed to INFO to see entity embedding details
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

if not LANGFUSE_AVAILABLE:
    logger.warning("LangfuseClient not available")

# Suppress httpx logging
logging.getLogger('httpx').setLevel(logging.WARNING)

# Try to import Google GenAI
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    logger.error("google-genai not available. Install with: pip install google-genai")
    GENAI_AVAILABLE = False
    sys.exit(1)


class SemRAGRetriever:
    """Complete SemRAG retrieval system."""
    
    def __init__(
        self,
        graph_path: Path,
        chunks_path: Path,
        summaries_path: Path,
        embedder: Embedder,
        embedding_dir: Path,
        top_k_entities: int = 10,
        top_k_chunks: int = 5,
        top_k_communities: int = 3,
        local_weight: float = 0.6,
        global_weight: float = 0.4,
    ):
        """Initialize SemRAG retriever.
        
        Args:
            graph_path: Path to knowledge graph pickle
            chunks_path: Path to chunks JSON
            summaries_path: Path to community summaries JSON
            embedder: Embedding function wrapper
            embedding_dir: Directory containing precomputed embeddings
            top_k_entities: Top entities for local search
            top_k_chunks: Top chunks to retrieve
            top_k_communities: Top communities for global search
            local_weight: Weight for local search results
            global_weight: Weight for global search results
        """
        self.embedder = embedder
        
        # Load graph
        logger.info(f"Loading graph from {graph_path}")
        with open(graph_path, 'rb') as f:
            graph_data = pickle.load(f)
        
        # Convert from node_link_data format if needed
        graph_obj = graph_data.get('graph', graph_data)
        if isinstance(graph_obj, dict):
            # Convert from node_link_data format back to NetworkX graph
            self.graph = nx.node_link_graph(graph_obj)
        else:
            # Already a graph object
            self.graph = graph_obj
        
        # Load chunks
        logger.info(f"Loading chunks from {chunks_path}")
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        # Handle both list and dict formats
        if isinstance(chunks_data, list):
            self.chunks = chunks_data
        else:
            # If it's a dict with 'chunks' key
            self.chunks = chunks_data.get('chunks', list(chunks_data.values()))
        
        # Load community summaries
        logger.info(f"Loading community summaries from {summaries_path}")
        with open(summaries_path, 'r', encoding='utf-8') as f:
            summaries_data = json.load(f)
        self.community_summaries = summaries_data.get('summaries', {})
        # Convert string keys to integers
        self.community_summaries = {int(k): v for k, v in self.community_summaries.items()}
        
        # Initialize embedding store and auto-generate if needed
        logger.info(f"Loading embeddings from {embedding_dir}")
        self.embedding_store = EmbeddingStore(embedding_dir)
        
        # Check if embeddings need to be generated
        needs_chunk_embeddings = self.embedding_store.count("chunk") == 0
        needs_entity_embeddings = self.embedding_store.count("entity") == 0
        needs_community_embeddings = self.embedding_store.count("community") == 0
        
        if needs_chunk_embeddings or needs_entity_embeddings or needs_community_embeddings:
            logger.warning("Missing embeddings detected. Generating...")
            self._generate_missing_embeddings(
                embedding_dir,
                needs_chunk_embeddings,
                needs_entity_embeddings,
                needs_community_embeddings
            )
            # Reload embedding store after generation
            logger.info("Reloading embedding store with generated embeddings...")
            self.embedding_store = EmbeddingStore(embedding_dir)
        
        # Initialize search components
        logger.info("Initializing search components...")
        
        self.local_search = LocalSearch(
            graph=self.graph,
            embedding_store=self.embedding_store,
            embedding_function=self.embedder,
            top_k_entities=top_k_entities,
            top_k_chunks=top_k_chunks
        )
        
        self.global_search = GlobalSearch(
            embedding_store=self.embedding_store,
            embedding_function=self.embedder,
            top_k_communities=top_k_communities
        )
        
        self.ranker = Ranker(
            embedding_function=self.embedder,
            local_weight=local_weight,
            global_weight=global_weight,
            top_k=top_k_chunks
        )
        
        # Initialize evaluator with embedding function for semantic similarity
        self.evaluator = RetrievalEvaluator(
            relevance_threshold=0.5,
            high_confidence_threshold=0.7,
            medium_confidence_threshold=0.5,
            embedding_function=self.embedder
        )
        
        # Initialize Langfuse for observability
        self.langfuse_client = None
        if LANGFUSE_AVAILABLE:
            try:
                self.langfuse_client = LangfuseClient()
                if self.langfuse_client.enabled:
                    logger.info("Langfuse observability enabled")
                else:
                    logger.debug("Langfuse stub active (tracing disabled)")
            except Exception as e:
                logger.error(f"Failed to initialize Langfuse: {e}")
        else:
            logger.warning("Langfuse not available")
    
    def _generate_missing_embeddings(
        self,
        embedding_dir: Path,
        needs_chunks: bool,
        needs_entities: bool,
        needs_communities: bool
    ) -> None:
        """Generate missing embeddings and save to disk.
        
        Args:
            embedding_dir: Directory to save embeddings
            needs_chunks: Whether to generate chunk embeddings
            needs_entities: Whether to generate entity embeddings
            needs_communities: Whether to generate community embeddings
        """
        from tqdm import tqdm
        
        # 1. Generate chunk embeddings
        if needs_chunks:
            logger.info("\n[1/3] Generating chunk embeddings...")
            chunk_embeddings = {}
            batch_size = 50
            
            for i in tqdm(range(0, len(self.chunks), batch_size), desc="Chunks"):
                batch = self.chunks[i:i+batch_size]
                batch_texts = [c['text'] for c in batch]
                batch_ids = [c['chunk_id'] for c in batch]
                
                try:
                    embeddings = self.embedder.get_embeddings_batch(batch_texts, batch_size=batch_size)
                    for chunk_id, embedding in zip(batch_ids, embeddings):
                        chunk_embeddings[chunk_id] = embedding
                except Exception as e:
                    logger.error(f"Failed to embed chunk batch: {e}")
                    continue
            
            # Save chunk embeddings
            output_file = embedding_dir / "chunk_embeddings.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(chunk_embeddings, f)
            logger.info(f"  ✓ Saved {len(chunk_embeddings)} chunk embeddings")
        
        # 2. Generate entity embeddings
        if needs_entities:
            logger.info("\n[2/3] Generating entity embeddings...")
            entity_embeddings = {}
            
            # Get entity nodes from graph
            entity_nodes = [n for n, d in self.graph.nodes(data=True) if d.get('node_type') == 'entity']
            batch_size = 50
            
            for i in tqdm(range(0, len(entity_nodes), batch_size), desc="Entities"):
                batch_nodes = entity_nodes[i:i+batch_size]
                batch_texts = []
                
                for node in batch_nodes:
                    node_data = self.graph.nodes[node]
                    name = node_data.get('entity_name', node_data.get('name', node))
                    desc = node_data.get('description', '')
                    text = f"{name}: {desc}" if desc else name
                    batch_texts.append(text)
                
                try:
                    embeddings = self.embedder.get_embeddings_batch(batch_texts, batch_size=batch_size)
                    for node, embedding in zip(batch_nodes, embeddings):
                        entity_embeddings[node] = embedding
                except Exception as e:
                    logger.error(f"Failed to embed entity batch: {e}")
                    continue
            
            # Save entity embeddings
            output_file = embedding_dir / "entity_embeddings.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(entity_embeddings, f)
            logger.info(f"  ✓ Saved {len(entity_embeddings)} entity embeddings")
        
        # 3. Generate community embeddings
        if needs_communities:
            logger.info("\n[3/3] Generating community embeddings...")
            community_embeddings = {}
            
            community_texts = []
            community_ids = []
            
            for comm_id, summary_data in self.community_summaries.items():
                # summary_data could be a string or a dict with 'summary' key
                if isinstance(summary_data, str):
                    summary_text = summary_data
                else:
                    summary_text = summary_data.get('summary', '')
                
                if summary_text:
                    community_ids.append(int(comm_id))
                    community_texts.append(summary_text)
            
            if community_texts:
                try:
                    embeddings = self.embedder.get_embeddings_batch(community_texts, batch_size=50)
                    for comm_id, embedding in zip(community_ids, embeddings):
                        community_embeddings[comm_id] = embedding
                except Exception as e:
                    logger.error(f"Failed to embed communities: {e}")
            
            # Save community embeddings
            output_file = embedding_dir / "community_embeddings.pkl"
            with open(output_file, 'wb') as f:
                pickle.dump(community_embeddings, f)
            logger.info(f"  ✓ Saved {len(community_embeddings)} community embeddings")
    
    def evaluate_results(
        self,
        query: str,
        results: Dict[str, Any],
        mode: str = "hybrid"
    ) -> Dict[str, Any]:
        """Evaluate retrieval results with metrics.
        
        Args:
            query: User query
            results: Results from retrieve()
            mode: Retrieval mode used
            
        Returns:
            Evaluation metrics including confidence scores and confusion matrix
        """
        evaluation = {}
        
        # Evaluate chunks if available
        if mode in ["local", "hybrid"]:
            chunk_scores = []
            if mode == "local" and "chunk_ids" in results:
                # For local search, use entity scores as chunk confidence proxy
                # Entity scores represent semantic similarity + frequency boost
                entity_scores = results.get("entity_scores", [])
                if entity_scores:
                    # Average entity relevance scores as chunk confidence
                    # (chunks are relevant if they mention relevant entities)
                    avg_entity_score = sum(score for _, score in entity_scores) / len(entity_scores)
                    for cid in results.get("chunk_ids", []):
                        chunk_scores.append((cid, avg_entity_score))
                else:
                    # Fallback if no entity scores
                    for cid in results.get("chunk_ids", []):
                        chunk_scores.append((cid, 0.5))
            elif mode == "hybrid" and "chunk_scores" in results:
                # For hybrid, use actual re-ranked scores
                for i, cid in enumerate(results.get("chunk_ids", [])):
                    score = results.get("chunk_scores", [])[i] if i < len(results.get("chunk_scores", [])) else 0.5
                    chunk_scores.append((cid, score))
            
            evaluation["chunk_evaluation"] = self.evaluator.evaluate_chunks(
                retrieved_chunks=results.get("chunks", results.get("local_chunks", [])),
                chunk_scores=chunk_scores,
                top_k=5
            )
        else:
            evaluation["chunk_evaluation"] = {}
        
        # Evaluate communities if available
        if mode in ["global", "hybrid"]:
            community_scores = results.get("community_scores", [])
            evaluation["community_evaluation"] = self.evaluator.evaluate_communities(
                community_scores=community_scores,
                top_k=3
            )
        else:
            evaluation["community_evaluation"] = {}
        
        # Prepare retrieved texts for semantic similarity evaluation
        retrieved_texts = {
            "chunks": results.get("chunks", results.get("local_chunks", [])),
            "summaries": results.get("summaries", results.get("global_summaries", []))
        }
        
        # Create confusion matrix with semantic similarity
        local_scores = [score for _, score in results.get("entity_scores", [])]
        global_scores = [score for _, score in results.get("community_scores", [])]
        
        evaluation["confusion_matrix"] = self.evaluator.create_confusion_matrix(
            local_scores=local_scores or [0.5],
            global_scores=global_scores or [0.5],
            entity_count=len(results.get("entities", [])),
            query=query,
            retrieved_texts=retrieved_texts
        )
        
        evaluation["query"] = query
        evaluation["mode"] = mode
        
        return evaluation
    
    def retrieve(self, query: str, mode: str = "hybrid") -> Dict[str, Any]:
        """Retrieve relevant context for a query.
        
        Args:
            query: User query
            mode: Retrieval mode - "local", "global", or "hybrid"
            
        Returns:
            Dictionary with retrieved context
        """
        logger.info(f"Retrieving for query: {query} (mode: {mode})")
        
        try:
            if mode == "local":
                results = self.local_search.search(query, self.chunks)
            
            elif mode == "global":
                results = self.global_search.search(query, self.community_summaries)
            
            elif mode == "hybrid":
                # Perform both searches
                local_results = self.local_search.search(query, self.chunks)
                global_results = self.global_search.search(query, self.community_summaries)
                
                # Combine with ranker
                results = self.ranker.hybrid_search(
                    query=query,
                    local_results=local_results,
                    global_results=global_results,
                    rerank=True
                )
            else:
                raise ValueError(f"Invalid mode: {mode}. Use 'local', 'global', or 'hybrid'")
            
            return results
        
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            raise
    
    def get_context_string(self, results: Dict[str, Any], mode: str = "hybrid") -> str:
        """Format retrieval results as context string for LLM.
        
        Args:
            results: Results from retrieve()
            mode: Retrieval mode used
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        if mode == "hybrid" or mode == "local":
            chunks = results.get("local_chunks", results.get("chunks", []))
            if chunks:
                context_parts.append("=== Relevant Chunks ===")
                for i, chunk in enumerate(chunks, 1):
                    context_parts.append(f"\n[Chunk {i}]\n{chunk}")
        
        if mode == "hybrid" or mode == "global":
            summaries = results.get("global_summaries", results.get("community_summaries", []))
            if summaries:
                context_parts.append("\n=== Community Summaries ===")
                for i, summary in enumerate(summaries, 1):
                    context_parts.append(f"\n[Community {i}]\n{summary}")
        
        if mode == "hybrid" or mode == "local":
            entities = results.get("entities", [])
            if entities:
                # entities are tuples of (entity_name, score)
                entity_names = [e[0] if isinstance(e, tuple) else e for e in entities[:5]]
                context_parts.append(f"\n=== Key Entities ===\n{', '.join(entity_names)}")
        
        return "\n".join(context_parts)


def test_retrieval_system():
    """Test the retrieval system with sample queries."""
    graph_path = GRAPH_FILE
    embedding_dir = ENTITIES_DIR
    
    summaries_path = embedding_dir / "graph_summaries.json"
    
    # Check if graph exists
    if not graph_path.exists():
        logger.error(f"Graph not found at {graph_path}")
        logger.error("Run graph_building_pipeline.py first!")
        return
    
    # Initialize GenAI client
    if not GOOGLE_API_KEY:
        logger.error("GOOGLE_API_KEY not set in environment")
        return
    
    genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    embedder = Embedder(genai_client, model=EMBEDDING_MODEL)
    
    # Initialize retriever
    logger.info(f"\n{'='*60}")
    logger.info(f"Testing SemRAG Retrieval")
    logger.info(f"{'='*60}\n")
    
    retriever = SemRAGRetriever(
        graph_path=graph_path,
        chunks_path=CHUNKS_FILE,
        summaries_path=summaries_path,
        embedder=embedder,
        embedding_dir=embedding_dir,
        top_k_entities=10,
        top_k_chunks=5,
        top_k_communities=3,
        local_weight=0.6,
        global_weight=0.4
    )
    
    # Test queries
    test_queries = [
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}\n")
        
        # Test hybrid search
        results = retriever.retrieve(query, mode="hybrid")
        
        # Format context
        context = retriever.get_context_string(results, mode="hybrid")
        
        print("Retrieved Context:")
        print(context[:1000] + "..." if len(context) > 1000 else context)
        print(f"\nMetadata:")
        print(f"  - Local chunks: {len(results.get('local_chunks', []))}")
        print(f"  - Global summaries: {len(results.get('global_summaries', []))}")
        print(f"  - Key entities: {len(results.get('entities', []))}")
    
    # Interactive custom queries
    print(f"\n{'='*60}")
    print("Custom Query Mode")
    print(f"{'='*60}")
    print("\nSelect search mode:")
    print("1. Local Search (entity-based chunk retrieval)")
    print("2. Global Search (community summary retrieval)")
    print("3. Hybrid Search (combines local + global)")
    
    mode_choice = input("\nEnter choice (1/2/3, default=3): ").strip() or "3"
    
    mode_map = {"1": "local", "2": "global", "3": "hybrid"}
    current_mode = mode_map.get(mode_choice, "hybrid")
    
    print(f"\n✓ Using {current_mode.upper()} search mode")
    print("Enter your queries (type 'exit' to quit)\n")
    
    while True:
        query = input(f"\n[{current_mode.upper()}] Your query: ").strip()
        
        if query.lower() in ['exit', 'quit', 'q']:
            print("Exiting...")
            break
        
        if not query:
            print("Please enter a query.")
            continue
        
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"Mode: {current_mode.upper()}")
        print(f"{'='*60}\n")
        
        # Retrieve with current mode
        results = retriever.retrieve(query, mode=current_mode)
        
        # Format context (full version without truncation)
        context = retriever.get_context_string(results, mode=current_mode)
        
        print("Retrieved Context:")
        print(context)  # Show full context without truncation
        print(f"\nMetadata:")
        print(f"  - Local chunks: {len(results.get('local_chunks', results.get('chunks', [])))}")
        print(f"  - Global summaries: {len(results.get('global_summaries', results.get('community_summaries', [])))}")
        print(f"  - Key entities: {len(results.get('entities', []))}")
        print(f"  - Candidate chunks: {results.get('num_candidates', 0)}")


def main():
    """Main execution."""
    ensure_directories()
    
    print("\nSemRAG Retrieval System")
    print("=" * 60)
    
    test_retrieval_system()


if __name__ == "__main__":
    main()
