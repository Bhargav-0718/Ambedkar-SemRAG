"""
PDF Extraction Module (Step 1).
Extracts page-level text from PDF with Langfuse tracking.
"""

import logging
import json
import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Any

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logging.warning("pdfplumber not installed")

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logging.warning("PyMuPDF not installed")

from src.utils.langfuse_client import get_langfuse_client

logger = logging.getLogger(__name__)


class PDFExtractor:
    """
    Extract page-level text from PDF files.
    
    Strategy:
    1. Primary: pdfplumber (better text extraction)
    2. Fallback: PyMuPDF (fitz) if pdfplumber fails
    
    Responsibilities:
    - Extract text from each page
    - Preserve page numbers
    - Track extraction in Langfuse
    - Output to extracted_pages.jsonl
    """
    
    def __init__(self, pdf_path: Path, output_path: Path):
        """
        Initialize PDF extractor.
        
        Args:
            pdf_path: Path to input PDF
            output_path: Path to output JSONL file
        """
        self.pdf_path = pdf_path
        self.output_path = output_path
        self.langfuse = get_langfuse_client()
        
        if not PDFPLUMBER_AVAILABLE and not PYMUPDF_AVAILABLE:
            raise RuntimeError(
                "No PDF library available. "
                "Install pdfplumber: pip install pdfplumber or "
                "PyMuPDF: pip install PyMuPDF"
            )
    
    def is_reversed_text(self, text: str) -> bool:
        """
        Detect if text is reversed/flipped (RTL rendered as LTR).
        
        Common indicators:
        - Backslash-n sequences (\\n instead of newlines)
        - Reversed common words (ESAELER, SEMULOV)
        - High proportion of backslashes
        """
        if not text or len(text) < 50:
            return False
        
        # Check for escaped newlines (indicator of reversed text)
        if text.count("\\n") > text.count("\n") * 2:
            return True
        
        # Check for reversed common English words
        reversed_indicators = ["ESAELER", "SEMULOV", "ABWC", "HSILGNE"]
        if any(indicator in text for indicator in reversed_indicators):
            return True
        
        return False
    
    def fix_reversed_text(self, text: str) -> str:
        """
        Fix reversed/flipped text by reversing it back.
        """
        if not self.is_reversed_text(text):
            return text
        
        logger.warning("Detected reversed text, attempting to fix...")
        
        # Replace literal \\n with newlines
        text = text.replace("\\n", "\n")
        
        # Split by lines, reverse each line, reverse line order
        lines = text.split("\n")
        lines = [line[::-1] for line in lines]  # Reverse each line
        lines = lines[::-1]  # Reverse line order
        text = "\n".join(lines)
        
        return text
    
    def normalize_text(self, text: str) -> str:
        """Normalize OCR text to improve downstream quality.
        
        - Detect and fix reversed/flipped text
        - Replace literal \\n sequences with spaces
        - Unicode normalize (NFKC)
        - Remove soft hyphens
        - Fix common OCR artifacts and ligatures
        - Join hyphenated line breaks
        - Collapse whitespace
        """
        if not text:
            return ""
        
        # Fix reversed text FIRST (before other normalization)
        text = self.fix_reversed_text(text)
        
        # Remove literal \n sequences (replace with space)
        text = text.replace("\\n", " ")
        
        # Unicode normalization
        normalized = unicodedata.normalize("NFKC", text)
        
        # Remove soft hyphens
        normalized = normalized.replace("\u00ad", "")
        
        # Fix common ligatures
        normalized = normalized.replace("\ufb01", "fi").replace("\ufb02", "fl")
        
        # Fix OCR artifact: ù -> -
        normalized = normalized.replace("ù", "-")
        
        # Join hyphenated line breaks: "repre-\nsentation" -> "representation"
        normalized = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", normalized)
        
        # Replace ALL newlines/tabs with spaces (for consistent embedding)
        normalized = re.sub(r"[\r\n\t]+", " ", normalized)
        
        # Collapse repeated whitespace
        normalized = re.sub(r" +", " ", normalized)
        
        return normalized.strip()
    
    def extract_with_pdfplumber(self) -> List[Dict[str, Any]]:
        """
        Extract pages using pdfplumber (primary method).
        
        Returns:
            List of page dictionaries with page_number and text
        """
        if not PDFPLUMBER_AVAILABLE:
            raise RuntimeError("pdfplumber not available")
        
        logger.info(f"Extracting PDF with pdfplumber: {self.pdf_path}")
        pages = []
        
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    raw_text = page.extract_text() or ""
                    text = self.normalize_text(raw_text)
                    
                    page_data = {
                        "page_number": page_num,
                        "text": text,
                        "char_count": len(text),
                        "extraction_method": "pdfplumber"
                    }
                    pages.append(page_data)
                    
                    # Track in Langfuse
                    self.langfuse.trace_page_ingestion(
                        page_number=page_num,
                        char_count=len(text),
                        metadata={"extraction_method": "pdfplumber"}
                    )
                    
                    if page_num % 10 == 0:
                        logger.info(f"  Extracted {page_num} pages...")
            
            logger.info(f"Extracted {len(pages)} pages with pdfplumber")
            return pages
        
        except Exception as e:
            logger.error(f"pdfplumber extraction failed: {e}")
            raise
    
    def extract_with_pymupdf(self) -> List[Dict[str, Any]]:
        """
        Extract pages using PyMuPDF (fallback method).
        
        Returns:
            List of page dictionaries with page_number and text
        """
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError("PyMuPDF not available")
        
        logger.info(f"Extracting PDF with PyMuPDF: {self.pdf_path}")
        pages = []
        
        try:
            doc = fitz.open(self.pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                raw_text = page.get_text() or ""
                text = self.normalize_text(raw_text)
                
                page_data = {
                    "page_number": page_num + 1,  # 1-indexed
                    "text": text,
                    "char_count": len(text),
                    "extraction_method": "pymupdf"
                }
                pages.append(page_data)
                
                # Track in Langfuse
                self.langfuse.trace_page_ingestion(
                    page_number=page_num + 1,
                    char_count=len(text),
                    metadata={"extraction_method": "pymupdf"}
                )
                
                if (page_num + 1) % 10 == 0:
                    logger.info(f"  Extracted {page_num + 1} pages...")
            
            doc.close()
            logger.info(f"Extracted {len(pages)} pages with PyMuPDF")
            return pages
        
        except Exception as e:
            logger.error(f"PyMuPDF extraction failed: {e}")
            raise
    
    def extract(self) -> List[Dict[str, Any]]:
        """
        Extract pages using primary method with fallback.
        
        Returns:
            List of page dictionaries
        """
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        
        logger.info(f"Starting PDF extraction: {self.pdf_path}")
        
        # Try pdfplumber first
        if PDFPLUMBER_AVAILABLE:
            try:
                return self.extract_with_pdfplumber()
            except Exception as e:
                logger.warning(f"pdfplumber failed, trying PyMuPDF: {e}")
        
        # Fallback to PyMuPDF
        if PYMUPDF_AVAILABLE:
            try:
                return self.extract_with_pymupdf()
            except Exception as e:
                logger.error(f"PyMuPDF also failed: {e}")
                raise RuntimeError("All PDF extraction methods failed")
        
        raise RuntimeError("No PDF extraction library available")
    
    def save_pages(self, pages: List[Dict[str, Any]]) -> None:
        """
        Save extracted pages to JSONL file.
        
        Args:
            pages: List of page dictionaries
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            for page in pages:
                f.write(json.dumps(page, ensure_ascii=False) + "\n")
        
        logger.info(f"Saved {len(pages)} pages to {self.output_path}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run complete PDF extraction pipeline.
        
        Returns:
            Summary statistics
        """
        pages = self.extract()
        self.save_pages(pages)
        
        total_chars = sum(p["char_count"] for p in pages)
        
        stats = {
            "total_pages": len(pages),
            "total_characters": total_chars,
            "avg_chars_per_page": total_chars / len(pages) if pages else 0,
            "output_file": str(self.output_path)
        }
        
        logger.info(f"PDF Extraction Complete: {stats}")
        return stats


def run_pdf_extraction(pdf_path: Path, output_path: Path) -> Dict[str, Any]:
    """
    Convenience function to run PDF extraction.
    
    Args:
        pdf_path: Path to input PDF
        output_path: Path to output JSONL
    
    Returns:
        Extraction statistics
    """
    extractor = PDFExtractor(pdf_path, output_path)
    return extractor.run()


if __name__ == "__main__":
    # Test extraction
    from config import INPUT_PDF, EXTRACTED_PAGES
    
    logging.basicConfig(level=logging.INFO)
    
    if INPUT_PDF.exists():
        stats = run_pdf_extraction(INPUT_PDF, EXTRACTED_PAGES)
        print(f"\nExtraction complete: {stats}")
    else:
        print(f"PDF not found: {INPUT_PDF}")
        print("  Place Volume1.pdf in data/raw/ directory")
