"""
Main Pipeline Orchestrator.
Runs end-to-end SemRAG pipeline: PDF → Filtering → Chunking → Validation → Indexing.
"""

import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

# Add workspace root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Pipeline modules
from src.chunking.pdf_extractor import run_pdf_extraction
from src.chunking.page_filter import run_page_filtering
from src.chunking.sentence_splitter import run_sentence_splitting
from src.chunking.semantic_chunker import run_semantic_chunking
from src.annotation.chunk_validator import run_validation
from src.retrieval.retrieval_pipeline import SemRAGRetriever
from src.retrieval.embedder import Embedder

# Configuration and observability
from src.config import (
    INPUT_PDF,
    EXTRACTED_PAGES,
    FILTERED_PAGES,
    SENTENCES_FILE,
    CHUNKS_FILE,
    PROMPTS_DIR,
    DATA_DIR,
    LOGS_DIR,
    ENTITIES_DIR,
    GRAPH_FILE,
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    ensure_directories,
    validate_config,
)
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "pipeline.log")
    ]
)
logger = logging.getLogger(__name__)

# Try to import Google GenAI for embeddings
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    logger.warning("google-genai not available")


class PipelineOrchestrator:
    """
    Orchestrates the complete SemRAG pipeline (without annotation).
    
    Steps:
    1. PDF Extraction - Extract raw pages from input PDF
    2. Page Filtering - Remove non-substantive pages
    3. Sentence Splitting - Split pages into sentences
    4. Semantic Chunking - Create semantic chunks
    5. Validation - CRITICAL validation for zero data loss
    6. SemRAG Indexing - Build local + global retrieval indexes
    """
    
    def __init__(self):
        """Initialize orchestrator."""
        self.start_time = datetime.now()
        self.stats = {}
    
    def print_header(self, step: str) -> None:
        """Print step header."""
        logger.info("=" * 80)
        logger.info(f"STEP: {step}")
        logger.info("=" * 80)
    
    def step_1_pdf_extraction(self) -> None:
        """Step 1: Extract pages from PDF."""
        self.print_header("1. PDF EXTRACTION")
        
        # Checkpoint: skip if output exists (file or directory)
        if EXTRACTED_PAGES.exists():
            logger.info(f"[SKIPPED] Output already exists: {EXTRACTED_PAGES}")
            self.stats["pdf_extraction"] = {"cached": True, "message": "Reusing existing output"}
            return
        
        try:
            stats = run_pdf_extraction(INPUT_PDF, EXTRACTED_PAGES)
            self.stats["pdf_extraction"] = stats
            logger.info(f"PDF extraction complete: {stats}")
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}")
            raise
    
    def step_2_page_filtering(self) -> None:
        """Step 2: Filter out non-substantive pages."""
        self.print_header("2. PAGE FILTERING (Heuristic + LLM)")
        
        # Checkpoint: skip if output exists
        if FILTERED_PAGES.exists():
            logger.info(f"[SKIPPED] Output already exists: {FILTERED_PAGES}")
            self.stats["page_filtering"] = {"cached": True, "message": "Reusing existing output"}
            return
        
        try:
            prompt_path = PROMPTS_DIR / "page_classifier.txt"
            stats = run_page_filtering(EXTRACTED_PAGES, FILTERED_PAGES, prompt_path)
            self.stats["page_filtering"] = stats
            logger.info(f"Page filtering complete: {stats}")
        except Exception as e:
            logger.error(f"Page filtering failed: {e}")
            raise
    
    def step_3_sentence_splitting(self) -> None:
        """Step 3: Split pages into sentences."""
        self.print_header("3. SENTENCE SPLITTING")
        
        # Checkpoint: skip if output exists
        if SENTENCES_FILE.exists():
            logger.info(f"[SKIPPED] Output already exists: {SENTENCES_FILE}")
            self.stats["sentence_splitting"] = {"cached": True, "message": "Reusing existing output"}
            return
        
        try:
            stats = run_sentence_splitting(FILTERED_PAGES, SENTENCES_FILE)
            self.stats["sentence_splitting"] = stats
            logger.info(f"Sentence splitting complete: {stats}")
        except Exception as e:
            logger.error(f"Sentence splitting failed: {e}")
            raise
    
    def step_4_semantic_chunking(self) -> None:
        """Step 4: Create semantic chunks with buffer sentences."""
        self.print_header("4. SEMANTIC CHUNKING (Embedding-based with 1 buffer)")
        
        # Checkpoint: skip if output exists
        if CHUNKS_FILE.exists():
            logger.info(f"[SKIPPED] Output already exists: {CHUNKS_FILE}")
            self.stats["semantic_chunking"] = {"cached": True, "message": "Reusing existing output"}
            return
        
        try:
            stats = run_semantic_chunking(SENTENCES_FILE, CHUNKS_FILE)
            self.stats["semantic_chunking"] = stats
            logger.info(f"Semantic chunking complete: {stats}")
        except Exception as e:
            logger.error(f"Semantic chunking failed: {e}")
            raise
    
    def step_5_validation(self) -> None:
        """Step 5: CRITICAL - Validate zero data loss."""
        self.print_header("5. EXHAUSTIVE VALIDATION (CRITICAL)")
        
        try:
            results = run_validation(SENTENCES_FILE, CHUNKS_FILE, strict=True)
            self.stats["validation"] = results
            
            if not results["passed"]:
                logger.error("VALIDATION FAILED - Pipeline cannot continue")
                raise RuntimeError("Validation failed - data loss detected")
            
            logger.info("VALIDATION PASSED - Zero data loss guaranteed")
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            raise
    
    def step_6_semrag_indexing(self) -> None:
        """Step 6: Initialize retrieval pipeline (embeddings & indexes)."""
        self.print_header("6. RETRIEVAL PIPELINE INITIALIZATION")
        
        # Checkpoint: skip if graph precomputed embeddings exist
        chunk_embeddings_path = ENTITIES_DIR / "chunk_embeddings.pkl"
        entity_embeddings_path = ENTITIES_DIR / "entity_embeddings.pkl"
        community_embeddings_path = ENTITIES_DIR / "community_embeddings.pkl"
        
        if (chunk_embeddings_path.exists() and entity_embeddings_path.exists() and 
            community_embeddings_path.exists()):
            logger.info(f"[SKIPPED] Embeddings already precomputed in {ENTITIES_DIR}")
            self.stats["retrieval_init"] = {"cached": True, "message": "Reusing existing embeddings"}
            return
        
        try:
            if not GENAI_AVAILABLE:
                raise RuntimeError("google-genai required. Install with: pip install google-genai")
            
            # Initialize GenAI client and embedder
            genai_client = genai.Client(api_key=GOOGLE_API_KEY)
            embedder = Embedder(genai_client, model=EMBEDDING_MODEL)
            
            # Initialize retriever - this precomputes all embeddings
            logger.info("Initializing SemRAG retriever and precomputing embeddings...")
            retriever = SemRAGRetriever(
                graph_path=GRAPH_FILE,
                chunks_path=CHUNKS_FILE,
                summaries_path=ENTITIES_DIR / "graph_summaries.json",
                embedder=embedder,
                local_cache_path=ENTITIES_DIR / "local_search_cache.pkl",
                global_cache_path=ENTITIES_DIR / "global_search_cache.pkl",
                top_k_entities=10,
                top_k_chunks=20,
                top_k_communities=3,
                local_weight=0.6,
                global_weight=0.4
            )
            
            self.stats["retrieval_init"] = {
                "status": "success",
                "message": "Retrieval pipeline initialized and embeddings precomputed",
                "chunks_indexed": len(retriever.chunks),
                "graph_nodes": retriever.graph.number_of_nodes(),
                "communities": len(retriever.community_summaries)
            }
            logger.info(f"Retrieval initialization complete: {self.stats['retrieval_init']}")
        except Exception as e:
            logger.error(f"Retrieval initialization failed: {e}")
            raise
    
    def generate_reconciliation_report(self) -> Dict[str, Any]:
        """Generate comprehensive reconciliation report."""
        self.print_header("RECONCILIATION REPORT")
        
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        # Extract key metrics
        pdf_stats = self.stats.get("pdf_extraction", {})
        filter_stats = self.stats.get("page_filtering", {})
        sentence_stats = self.stats.get("sentence_splitting", {})
        chunk_stats = self.stats.get("semantic_chunking", {})
        validation_stats = self.stats.get("validation", {})
        retrieval_init_stats = self.stats.get("retrieval_init", {})
        
        report = {
            "pipeline_run": {
                "start_time": self.start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_seconds": round(duration, 2)
            },
            "data_flow": {
                "total_pages_extracted": pdf_stats.get("total_pages", 0),
                "pages_filtered_out": (
                    filter_stats.get("heuristic_filtered", 0) + 
                    filter_stats.get("llm_filtered", 0)
                ),
                "substantive_pages": filter_stats.get("substantive_pages", 0),
                "total_sentences": sentence_stats.get("total_sentences", 0),
                "total_chunks": chunk_stats.get("total_chunks", 0)
            },
            "validation": {
                "passed": validation_stats.get("passed", False),
                "total_sentences_validated": validation_stats.get("stats", {}).get("total_sentences", 0),
                "total_primary_assignments": validation_stats.get("stats", {}).get("total_primary_assignments", 0),
                "total_buffer_assignments": validation_stats.get("stats", {}).get("total_buffer_assignments", 0),
                "coverage_percentage": 100.0 if validation_stats.get("passed") else 0.0
            },
            "page_filtering_breakdown": filter_stats.get("filter_reasons", {}),
            "chunking_metrics": {
                "avg_sentences_per_chunk": chunk_stats.get("avg_sentences_per_chunk", 0),
                "min_chunk_size": chunk_stats.get("min_chunk_size", 0),
                "max_chunk_size": chunk_stats.get("max_chunk_size", 0)
            },
            "retrieval_initialization": {
                "chunks_indexed": retrieval_init_stats.get("chunks_indexed", 0),
                "graph_nodes": retrieval_init_stats.get("graph_nodes", 0),
                "communities": retrieval_init_stats.get("communities", 0),
                "status": retrieval_init_stats.get("status", "pending")
            },
            "cost_analysis": {
                "total_cost_usd": 0.0,
                "total_tokens": 0,
            },
        }
        
        # Log report
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE RECONCILIATION REPORT")
        logger.info("=" * 80)
        logger.info(f"\nExecution Time: {duration:.2f} seconds")
        logger.info(f"\nData Flow:")
        logger.info(f"  Total Pages: {report['data_flow']['total_pages_extracted']}")
        logger.info(f"  Filtered Out: {report['data_flow']['pages_filtered_out']}")
        logger.info(f"  Substantive: {report['data_flow']['substantive_pages']}")
        logger.info(f"  Sentences: {report['data_flow']['total_sentences']}")
        logger.info(f"  Chunks: {report['data_flow']['total_chunks']}")
        logger.info(f"\nValidation:")
        logger.info(f"  Status: {'PASSED' if report['validation']['passed'] else 'FAILED'}")
        logger.info(f"  Coverage: {report['validation']['coverage_percentage']:.1f}%")
        logger.info(f"\nCost Analysis:")
        logger.info(f"  Total Cost: ${report['cost_analysis']['total_cost_usd']:.6f}")
        logger.info(f"  Total Tokens: {report['cost_analysis']['total_tokens']}")
        logger.info("\n" + "=" * 80)
        
        # Save report to file
        report_path = DATA_DIR / "reconciliation_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Reconciliation report saved to {report_path}")
        
        return report
    
    def run_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete pipeline.
        
        Returns:
            Reconciliation report
        """
        logger.info("\n" + "=" * 80)
        logger.info("STARTING PRODUCTION SEMRAG PIPELINE")
        logger.info("=" * 80 + "\n")
        
        try:
            # Initialize
            logger.info("Initializing...")
            ensure_directories()
            validate_config()
            
            # Run pipeline steps
            self.step_1_pdf_extraction()
            self.step_2_page_filtering()
            self.step_3_sentence_splitting()
            self.step_4_semantic_chunking()
            self.step_5_validation()  # CRITICAL - fails hard
            self.step_6_semrag_indexing()
            
            # Generate report
            report = self.generate_reconciliation_report()
            
            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETE - System ready for Q&A")
            logger.info("=" * 80 + "\n")
            
            return report
        
        except Exception as e:
            logger.error(f"\n{'=' * 80}")
            logger.error(f"PIPELINE FAILED: {e}")
            logger.error(f"{'=' * 80}\n")
            raise


def interactive_qa_mode():
    """
    Interactive Q&A mode using the built indexes.
    """
    logger.info("\n" + "=" * 80)
    logger.info("INTERACTIVE Q&A MODE")
    logger.info("=" * 80)
    logger.info("Type your questions. Type 'quit' or 'exit' to stop.\n")
    
    try:
        index_dir = DATA_DIR / "indexes"
        retriever = create_retriever(index_dir)
        generator = create_answer_generator()
        
        while True:
            question = input("\nQuestion: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            
            if not question:
                continue
            
            # Retrieve and generate
            logger.info(f"Processing: {question}")
            retrieved = retriever.retrieve(question, top_k=7)
            answer = generator.generate_answer(question, retrieved, include_citations=False)
            
            print(f"\n{'='*80}")
            print(f"ANSWER:")
            print(f"{'='*80}")
            print(answer['answer'])
            print(f"\n{'='*80}")
            print(f"[Used {answer['num_context_chunks']} chunks | Cost: ${answer['cost_usd']} | Model: {answer['model']}]")
            print(f"{'='*80}\n")
        
        logger.info("Exiting Q&A mode")
    
    except FileNotFoundError as e:
        logger.error(f"Indexes not found: {e}")
        logger.error("Please run the pipeline first to build indexes")
    except Exception as e:
        logger.error(f"Q&A mode error: {e}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Production SemRAG Pipeline for Political Knowledge System"
    )
    parser.add_argument(
        "--mode",
        choices=["pipeline", "qa", "both"],
        default="both",
        help="Mode: 'pipeline' (build indexes), 'qa' (interactive Q&A), or 'both'"
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode in ["pipeline", "both"]:
            orchestrator = PipelineOrchestrator()
            report = orchestrator.run_pipeline()
            
            if args.mode == "both":
                print("\nPipeline complete. Starting Q&A mode...")
                interactive_qa_mode()
        
        elif args.mode == "qa":
            interactive_qa_mode()
    
    except KeyboardInterrupt:
        logger.info("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
