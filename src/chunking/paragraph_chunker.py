"""
Paragraph-Based Chunking Module.
Chunks text based on paragraph boundaries with overlap.
"""

import logging
import json
import re
from pathlib import Path
from typing import List, Dict, Any

from src.config import (
    MIN_PARAGRAPH_CHARS,
    MAX_CHUNK_PARAGRAPHS,
    CHUNK_OVERLAP_PARAGRAPHS,
    MIN_CHUNK_CHARS,
    MAX_CHUNK_CHARS,
)

logger = logging.getLogger(__name__)


class ParagraphChunker:
    """
    Chunk filtered pages by paragraph boundaries.
    
    Algorithm:
    1. Load filtered pages
    2. Split text into paragraphs (double newline)
    3. Group paragraphs into chunks (up to MAX_CHUNK_PARAGRAPHS)
    4. Add overlap (CHUNK_OVERLAP_PARAGRAPHS from previous chunk)
    5. Enforce char limits (MIN/MAX_CHUNK_CHARS)
    """
    
    def __init__(self, input_path: Path, output_path: Path):
        """
        Initialize paragraph chunker.
        
        Args:
            input_path: Path to filtered_pages.jsonl
            output_path: Path to chunks.jsonl
        """
        self.input_path = input_path
        self.output_path = output_path
        
        self.stats = {
            "total_pages": 0,
            "total_paragraphs": 0,
            "total_chunks": 0,
            "avg_paragraphs_per_chunk": 0,
        }
    
    def load_filtered_pages(self) -> List[Dict[str, Any]]:
        """Load filtered pages (substantive only)."""
        with open(self.input_path, "r", encoding="utf-8") as f:
            all_pages = json.load(f)
        pages = []
        for page in all_pages:
            if page.get("filter_decision") == "keep":
                pages.append(page)
        
        self.stats["total_pages"] = len(pages)
        logger.info(f"Loaded {len(pages)} filtered pages")
        return pages
    
    def split_into_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs.
        
        Paragraphs separated by double newlines or significant breaks.
        """
        # Split on double newlines (paragraph breaks)
        paragraphs = re.split(r'\n\n+', text)
        
        # Filter out very short paragraphs (likely noise)
        paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= MIN_PARAGRAPH_CHARS]
        
        return paragraphs
    
    def create_chunks_from_paragraphs(
        self,
        paragraphs: List[str],
        page_number: int
    ) -> List[Dict[str, Any]]:
        """
        Create chunks from paragraphs with overlap.
        
        Args:
            paragraphs: List of paragraph texts
            page_number: Source page number
        
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        i = 0
        chunk_index = 0
        
        while i < len(paragraphs):
            # Collect paragraphs for this chunk
            chunk_paragraphs = []
            
            # Add overlap from previous chunk if not first chunk
            if i > 0 and CHUNK_OVERLAP_PARAGRAPHS > 0:
                overlap_start = max(0, i - CHUNK_OVERLAP_PARAGRAPHS)
                overlap_paragraphs = paragraphs[overlap_start:i]
                chunk_paragraphs.extend(overlap_paragraphs)
            
            # Add new paragraphs up to MAX_CHUNK_PARAGRAPHS
            remaining_slots = MAX_CHUNK_PARAGRAPHS - len(chunk_paragraphs)
            new_paragraphs = paragraphs[i:i + remaining_slots]
            chunk_paragraphs.extend(new_paragraphs)
            
            # Combine paragraphs into chunk text
            chunk_text = "\n\n".join(chunk_paragraphs)
            
            # Enforce character limits
            if len(chunk_text) < MIN_CHUNK_CHARS:
                # Try to add more paragraphs
                while i + len(new_paragraphs) < len(paragraphs) and len(chunk_text) < MIN_CHUNK_CHARS:
                    next_para = paragraphs[i + len(new_paragraphs)]
                    chunk_text += "\n\n" + next_para
                    new_paragraphs.append(next_para)
                    chunk_paragraphs.append(next_para)
            
            # If still too small, skip (likely end of document)
            if len(chunk_text) < MIN_CHUNK_CHARS:
                break
            
            # Truncate if too large
            if len(chunk_text) > MAX_CHUNK_CHARS:
                chunk_text = chunk_text[:MAX_CHUNK_CHARS]
            
            # Create chunk
            chunk = {
                "chunk_id": f"chunk_{len(chunks):04d}",
                "text": chunk_text,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "num_paragraphs": len(new_paragraphs),  # Exclude overlap
                "char_count": len(chunk_text),
            }
            
            chunks.append(chunk)
            chunk_index += 1
            
            # Move to next set of paragraphs (skip overlap)
            i += len(new_paragraphs)
        
        return chunks
    
    def chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk all pages into paragraph-based chunks.
        
        Args:
            pages: List of filtered page dictionaries
        
        Returns:
            List of chunk dictionaries
        """
        logger.info("Creating paragraph-based chunks...")
        
        all_chunks = []
        total_paragraphs = 0
        
        for page in pages:
            page_number = page["page_number"]
            text = page["text"]
            
            paragraphs = self.split_into_paragraphs(text)
            total_paragraphs += len(paragraphs)
            
            page_chunks = self.create_chunks_from_paragraphs(paragraphs, page_number)
            all_chunks.extend(page_chunks)
            
            if page_number % 50 == 0:
                logger.info(f"  Processed page {page_number}...")
        
        # Re-index chunk IDs globally
        for idx, chunk in enumerate(all_chunks):
            chunk["chunk_id"] = f"chunk_{idx:04d}"
        
        self.stats["total_paragraphs"] = total_paragraphs
        self.stats["total_chunks"] = len(all_chunks)
        self.stats["avg_paragraphs_per_chunk"] = (
            total_paragraphs / len(all_chunks) if all_chunks else 0
        )
        
        logger.info(f"Created {len(all_chunks)} chunks from {total_paragraphs} paragraphs")
        return all_chunks
    
    def save_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """Save chunks to JSONL file."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        
        logger.info(f"Saved {len(chunks)} chunks to {self.output_path}")
    
    def run(self) -> Dict[str, Any]:
        """Run complete paragraph chunking pipeline."""
        pages = self.load_filtered_pages()
        chunks = self.chunk_pages(pages)
        self.save_chunks(chunks)
        
        logger.info(f"Paragraph Chunking Complete: {self.stats}")
        return self.stats


def run_paragraph_chunking(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """
    Convenience function to run paragraph chunking.
    
    Args:
        input_path: Path to filtered_pages.jsonl
        output_path: Path to chunks.jsonl
    
    Returns:
        Chunking statistics
    """
    chunker = ParagraphChunker(input_path, output_path)
    return chunker.run()


if __name__ == "__main__":
    from src.config import FILTERED_PAGES, CHUNKS_FILE
    
    logging.basicConfig(level=logging.INFO)
    
    if FILTERED_PAGES.exists():
        stats = run_paragraph_chunking(FILTERED_PAGES, CHUNKS_FILE)
        print(f"\nParagraph chunking complete: {stats}")
    else:
        print(f"Input not found: {FILTERED_PAGES}")
        print("  Run page_filter.py first")
