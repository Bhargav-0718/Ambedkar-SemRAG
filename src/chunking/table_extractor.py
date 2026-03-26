"""
Extract tables from PDF and create separate index.
Handles garbage chunks by re-extracting from source PDF.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logging.warning("pdfplumber not installed")

from src.config import INPUT_PDF

logger = logging.getLogger(__name__)


def extract_tables_from_pages(
    pdf_path: Path,
    page_ranges: List[tuple],
) -> Dict[str, Any]:
    """
    Extract tables from specific pages in PDF.
    
    Args:
        pdf_path: Path to PDF
        page_ranges: List of (start_page, end_page) tuples
    
    Returns:
        Dict with table_id -> table data
    """
    if not PDFPLUMBER_AVAILABLE:
        raise RuntimeError("pdfplumber required for table extraction")
    
    tables = {}
    table_id = 0
    
    with pdfplumber.open(pdf_path) as pdf:
        for start_page, end_page in page_ranges:
            for page_num in range(start_page, end_page + 1):
                if page_num >= len(pdf.pages):
                    continue
                
                page = pdf.pages[page_num]
                
                try:
                    # Extract tables from page
                    page_tables = page.extract_tables()
                    
                    if not page_tables:
                        continue
                    
                    for table_data in page_tables:
                        # Convert table to JSON-friendly format
                        table_text = "\n".join([
                            " | ".join(str(cell) if cell else "" for cell in row)
                            for row in table_data
                        ])
                        
                        tables[f"table_{table_id:04d}"] = {
                            "table_id": f"table_{table_id:04d}",
                            "page_number": page_num + 1,  # 1-indexed
                            "raw_data": table_data,  # Structured rows
                            "text": table_text,  # Text representation
                            "status": "extracted_from_pdf",
                        }
                        table_id += 1
                
                except Exception as e:
                    logger.warning(f"Failed to extract table from page {page_num}: {e}")
    
    return tables


def create_garbage_chunk_mapping(chunks: List[Dict]) -> Dict[str, Any]:
    """
    Identify garbage chunks and map their page ranges.
    
    Returns:
        {
            'garbage_chunk_ids': [...],
            'page_ranges': [(start, end), ...],
            'page_to_chunks': {page_num: [chunk_id, ...]},
        }
    """
    import re
    
    def is_garbage_chunk(text):
        reversed_words = re.findall(r'\b[a-z]{4,}\b', text)
        reversed_ratio = sum(1 for w in reversed_words if w == w[::-1] and len(w) > 3) / max(len(reversed_words), 1)
        
        numbers = len(re.findall(r'\d+', text))
        words = len(re.findall(r'\b[a-zA-Z]{2,}\b', text))
        number_ratio = numbers / max(words, 1)
        
        ocr_artifacts = [r'\(cid:\d+\)', r'elbaT', r'SEITINUMMOC', r'NOITALUPOP']
        has_artifacts = any(re.search(pat, text) for pat in ocr_artifacts)
        
        special_chars = len(re.findall(r'[^a-zA-Z0-9\s\.\,\-]', text))
        special_ratio = special_chars / len(text) if text else 0
        
        return reversed_ratio > 0.3 or number_ratio > 5 or has_artifacts or special_ratio > 0.15
    
    garbage_chunk_ids = []
    page_to_chunks = {}
    page_ranges = []
    
    for chunk in chunks:
        if is_garbage_chunk(chunk['text']):
            garbage_chunk_ids.append(chunk['chunk_id'])
            
            # Track pages
            page_start, page_end = chunk['page_range']
            for page in range(page_start, page_end + 1):
                if page not in page_to_chunks:
                    page_to_chunks[page] = []
                page_to_chunks[page].append(chunk['chunk_id'])
            
            # Add to page ranges for extraction
            if not page_ranges or page_ranges[-1][1] < page_start - 1:
                page_ranges.append((page_start, page_end))
            else:
                # Merge overlapping ranges
                page_ranges[-1] = (page_ranges[-1][0], max(page_ranges[-1][1], page_end))
    
    return {
        'garbage_chunk_ids': garbage_chunk_ids,
        'page_ranges': page_ranges,
        'page_to_chunks': page_to_chunks,
    }


def create_tables_index(
    chunks_path: Path,
    pdf_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    """
    Extract tables from PDF and create index linking to chunks.
    
    Args:
        chunks_path: Path to chunks.json
        pdf_path: Path to source PDF
        output_path: Path to output tables_index.json
    
    Returns:
        Summary stats
    """
    # Load chunks
    with open(chunks_path, encoding='utf-8') as f:
        chunks = json.load(f)
    
    logger.info(f"Loaded {len(chunks)} chunks")
    
    # Find garbage chunks and page ranges
    mapping = create_garbage_chunk_mapping(chunks)
    garbage_chunk_ids = mapping['garbage_chunk_ids']
    page_ranges = mapping['page_ranges']
    page_to_chunks = mapping['page_to_chunks']
    
    logger.info(f"Found {len(garbage_chunk_ids)} garbage chunks on {len(page_to_chunks)} pages")
    
    if not garbage_chunk_ids:
        logger.info("No garbage chunks found. Skipping table extraction.")
        return {"status": "no_garbage", "tables_extracted": 0}
    
    # Extract tables from PDF
    logger.info(f"Extracting tables from {len(page_ranges)} page ranges...")
    tables = extract_tables_from_pages(pdf_path, page_ranges)
    
    # Create index with links
    tables_index = {
        "metadata": {
            "total_tables": len(tables),
            "source_garbage_chunks": len(garbage_chunk_ids),
            "pages_covered": list(page_to_chunks.keys()),
        },
        "tables": {}
    }
    
    for table_id, table_data in tables.items():
        page_num = table_data['page_number']
        related_chunks = page_to_chunks.get(page_num, [])
        
        tables_index['tables'][table_id] = {
            **table_data,
            "related_garbage_chunks": related_chunks,
        }
    
    # Save index
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tables_index, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {len(tables)} tables to {output_path}")
    
    return {
        "status": "success",
        "tables_extracted": len(tables),
        "garbage_chunks_handled": len(garbage_chunk_ids),
        "pages_processed": len(page_to_chunks),
    }


def clean_chunks(
    chunks_path: Path,
    output_path: Path,
    garbage_chunk_ids: List[str],
) -> Dict[str, Any]:
    """
    Remove garbage chunks from chunks.json.
    
    Args:
        chunks_path: Original chunks.json
        output_path: Cleaned chunks.json
        garbage_chunk_ids: List of chunk IDs to remove
    
    Returns:
        Summary stats
    """
    garbage_set = set(garbage_chunk_ids)
    clean_chunks = []
    removed_count = 0
    removed_chars = 0
    
    with open(chunks_path, encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            if chunk['chunk_id'] not in garbage_set:
                clean_chunks.append(chunk)
            else:
                removed_count += 1
                removed_chars += len(chunk['text'])
    
    # Save cleaned chunks
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for chunk in clean_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    
    logger.info(f"Saved {len(clean_chunks)} clean chunks to {output_path}")
    
    return {
        "status": "success",
        "total_chunks_original": len(garbage_set) + len(clean_chunks),
        "chunks_removed": removed_count,
        "chunks_retained": len(clean_chunks),
        "chars_removed": removed_chars,
        "percent_data_recovered": 100 - (100 * removed_chars / sum(len(c['text']) for c in clean_chunks + [{'text': ''}]) if clean_chunks else 0),
    }


def run_table_extraction():
    """Main entry point."""
    from src.config import CHUNKS_FILE, DATA_DIR
    
    tables_index_path = DATA_DIR / "tables_index.json"
    chunks_cleaned_path = DATA_DIR / "chunks_cleaned.json"
    
    # Extract tables and create index
    logger.info("="*60)
    logger.info("TABLE EXTRACTION")
    logger.info("="*60)
    
    table_stats = create_tables_index(CHUNKS_FILE, INPUT_PDF, tables_index_path)
    logger.info(f"Table extraction: {table_stats}")
    
    # Clean chunks
    logger.info("\n" + "="*60)
    logger.info("CHUNK CLEANING")
    logger.info("="*60)
    
    with open(CHUNKS_FILE, encoding='utf-8') as f:
        chunks_data = json.load(f)
    mapping = create_garbage_chunk_mapping(chunks_data)
    clean_stats = clean_chunks(CHUNKS_FILE, chunks_cleaned_path, mapping['garbage_chunk_ids'])
    logger.info(f"Chunk cleaning: {clean_stats}")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("SUMMARY")
    logger.info("="*60)
    logger.info(f"Tables extracted: {table_stats.get('tables_extracted', 0)}")
    logger.info(f"Chunks cleaned: {clean_stats.get('chunks_removed', 0)}")
    logger.info(f"Output files:")
    logger.info(f"  - Tables: {tables_index_path}")
    logger.info(f"  - Chunks: {chunks_cleaned_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_table_extraction()
