"""
Simple API to run SemRAG retrieval for evaluation.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKS_FILE, EMBEDDING_MODEL, GOOGLE_API_KEY, GRAPH_FILE, ENTITIES_DIR
from src.retrieval.embedder import Embedder
from src.retrieval.retrieval_pipeline import SemRAGRetriever

try:
    from google import genai
except ImportError:
    raise SystemExit("google-genai is required")

# Paths
EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "datasets" / "retrieval_questions.json"
RESULTS_DIR = EVAL_DIR / "results"
SUMMARIES_FILE = ENTITIES_DIR / "graph_summaries.json"


def get_retrieval_for_question(retriever: SemRAGRetriever, query: str) -> List[str]:
    """
    API function to get retrieved chunk IDs for a query.
    
    Args:
        retriever: Initialized SemRAGRetriever
        query: Query string
        
    Returns:
        List of chunk IDs
    """
    try:
        retrieval_result = retriever.retrieve(query, mode="local")
        chunk_ids = retrieval_result.get("chunk_ids", [])
        return chunk_ids
    except Exception as e:
        print(f"[X] Retrieval failed for '{query}': {e}")
        return []


def initialize_retriever(embedder: Embedder) -> SemRAGRetriever:
    """
    Initialize SemRAG retriever with embeddings.
    
    Args:
        embedder: Embedder instance
        
    Returns:
        SemRAGRetriever instance
    """
    retriever = SemRAGRetriever(
        graph_path=GRAPH_FILE,
        chunks_path=CHUNKS_FILE,
        summaries_path=SUMMARIES_FILE,
        embedder=embedder,
        embedding_dir=ENTITIES_DIR,
        top_k_chunks=5
    )
    
    return retriever


def run_retrieval_on_questions():
    """Run SemRAG retrieval on all questions and save results."""
    
    print("[*] Loading questions...")
    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    print(f"[OK] Loaded {len(questions)} questions")
    
    print("\n[*] Initializing SemRAG retriever...")
    client = genai.Client(api_key=GOOGLE_API_KEY)
    embedder = Embedder(genai_client=client, model=EMBEDDING_MODEL, trace_langfuse=False)
    
    retriever = initialize_retriever(embedder)
    
    print("[OK] Retriever initialized\n")
    
    # Run retrieval for each question
    results = []
    
    print("[*] Running retrieval on all questions...")
    for question in tqdm(questions, desc="Retrieving"):
        q_id = question['question_id']
        query = question['question']
        
        try:
            # Use API function
            chunk_ids = get_retrieval_for_question(retriever, query)
            
            results.append({
                "question_id": q_id,
                "question": query,
                "retrieved_chunk_ids": chunk_ids,
                "timestamp": datetime.now().isoformat(),
                "mode": "local",
                "num_chunks": len(chunk_ids)
            })
            
        except Exception as e:
            print(f"\n[X] Failed for {q_id}: {e}")
            results.append({
                "question_id": q_id,
                "question": query,
                "retrieved_chunk_ids": [],
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
    
    # Save results
    output_file = RESULTS_DIR / "semrag_retrieval_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n[OK] Saved retrieval results to: {output_file}")
    
    # Print summary
    success_count = sum(1 for r in results if r.get("retrieved_chunk_ids"))
    print(f"\n[Summary]")
    print(f"  Total questions: {len(questions)}")
    print(f"  Successful retrievals: {success_count}")
    print(f"  Failed: {len(questions) - success_count}")


if __name__ == '__main__':
    run_retrieval_on_questions()
