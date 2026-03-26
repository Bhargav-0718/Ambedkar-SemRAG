"""
Chunking-only pipeline runner.
Runs PDF extraction -> page filtering -> sentence splitting -> semantic chunking.
Uses SemRAG-style semantic chunking based on cosine similarity of sentence embeddings.
Annotation is a separate pipeline step.
Langfuse tracking is enabled (if credentials are present).
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from src.config import (
    INPUT_PDF,
    EXTRACTED_PAGES,
    FILTERED_PAGES,
    CHUNKS_FILE,
    PROMPTS_DIR,
    LOGS_DIR,
    CHUNKING_MODE,
    ensure_directories,
    validate_config,
)
from src.utils.langfuse_client import init_langfuse, get_langfuse_client
from .pdf_extractor import run_pdf_extraction
from .page_filter import run_page_filtering
from .sentence_splitter import run_sentence_splitting
from .semantic_chunker import run_semantic_chunking


def check_checkpoint_exists(checkpoint_path: Path) -> bool:
    """Check if a checkpoint file exists and is valid."""
    if not checkpoint_path.exists():
        return False
    
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
            if not first_line.strip():
                return False
        return True
    except Exception:
        return False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "chunking_pipeline.log"),
    ],
)
logger = logging.getLogger("chunking_pipeline")


def check_chunks_exist(chunks_path: Path) -> bool:
    """Check if chunks for this PDF already exist (avoid re-chunking)."""
    if not chunks_path.exists():
        return False
    
    try:
        with open(chunks_path, "r", encoding="utf-8") as f:
            first_line = f.readline()
            if not first_line.strip():
                return False
        logger.info(f"Chunks already exist at {chunks_path}")
        return True
    except Exception:
        return False


def run_chunking_pipeline() -> Dict[str, Any]:
    """Run chunking-only pipeline and return stats."""
    start = datetime.now()
    stats: Dict[str, Any] = {}

    # Setup
    ensure_directories()
    validate_config()
    langfuse = init_langfuse()

    # Checkpoint: Check if chunks already exist (skip expensive re-chunking)
    logger.info("[CHECKPOINT] Checking if chunks already exist...")
    if check_chunks_exist(CHUNKS_FILE):
        logger.info("Chunks already exist. Skipping chunking pipeline.")
        logger.info("To re-chunk, delete chunks.json and run again.")
        return {
            "status": "skipped",
            "message": "Chunks already exist",
            "chunks_path": str(CHUNKS_FILE),
        }

    logger.info("Chunks not found. Starting chunking pipeline...")

    # Step 1: PDF extraction (with normalization)
    logger.info("[1/4] PDF extraction starting...")
    if check_checkpoint_exists(EXTRACTED_PAGES):
        logger.info("[CHECKPOINT] Extracted pages already exist. Skipping PDF extraction.")
        stats["pdf_extraction"] = {"status": "skipped", "checkpoint_used": True}
    else:
        stats["pdf_extraction"] = run_pdf_extraction(INPUT_PDF, EXTRACTED_PAGES)

    # Step 2: Page filtering
    logger.info("[2/4] Page filtering starting...")
    if check_checkpoint_exists(FILTERED_PAGES):
        logger.info("[CHECKPOINT] Filtered pages already exist. Skipping page filtering.")
        stats["page_filtering"] = {"status": "skipped", "checkpoint_used": True}
    else:
        page_prompt = PROMPTS_DIR / "page_classifier.txt"
        stats["page_filtering"] = run_page_filtering(EXTRACTED_PAGES, FILTERED_PAGES, page_prompt)

    # Step 3: Sentence splitting
    logger.info("[3/4] Sentence splitting starting...")
    sentences_file = FILTERED_PAGES.parent / "sentences.json"
    stats["sentence_splitting"] = run_sentence_splitting(FILTERED_PAGES, sentences_file)

    # Step 4: Semantic chunking (SemRAG-style, cosine similarity based)
    logger.info("[4/4] Semantic chunking starting...")
    stats["semantic_chunking"] = run_semantic_chunking(sentences_file, CHUNKS_FILE)

    logger.info("[OK] Chunking complete! Run annotation separately: python -m src.annotation.annotation_pipeline")

    # Flush Langfuse (if enabled)
    if langfuse:
        langfuse.flush()

    duration = (datetime.now() - start).total_seconds()
    stats["duration_seconds"] = round(duration, 2)
    logger.info("Chunking pipeline complete in %.2f seconds", duration)

    return stats


def main():
    try:
        result = run_chunking_pipeline()
        logger.info("Chunking stats: %s", result)
    except Exception as exc:
        logger.error("Chunking pipeline failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
