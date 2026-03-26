"""
Sentence Splitting Module (Step 3).
Splits filtered pages into sentences with unique IDs.
"""

import logging
import json
import re
from pathlib import Path
from typing import List, Dict, Any
import hashlib
import unicodedata

try:
    import nltk
    from nltk.tokenize import sent_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    logging.warning("NLTK not installed")

from src.config import MIN_SENTENCE_LENGTH

logger = logging.getLogger(__name__)


class SentenceSplitter:
    """
    Split filtered pages into sentences.
    
    Responsibilities:
    - Load filtered pages (only substantive ones)
    - Split into sentences using NLTK
    - Assign unique sentence_id
    - Preserve page_number per sentence
    - Output to sentences.jsonl
    """
    
    def __init__(self, input_path: Path, output_path: Path):
        """
        Initialize sentence splitter.
        
        Args:
            input_path: Path to filtered_pages.jsonl
            output_path: Path to sentences.jsonl
        """
        self.input_path = input_path
        self.output_path = output_path
        
        if NLTK_AVAILABLE:
            # Ensure punkt tokenizer is available
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                logger.info("Downloading NLTK punkt tokenizer...")
                nltk.download('punkt', quiet=True)
        else:
            logger.warning("NLTK not available, using fallback sentence splitter")
        
        self.stats = {
            "total_pages_processed": 0,
            "substantive_pages": 0,
            "total_sentences": 0,
            "sentences_per_page_avg": 0
        }
    
    def load_substantive_pages(self) -> List[Dict[str, Any]]:
        """
        Load only substantive pages from filtered output.
        
        Returns:
            List of substantive page dictionaries
        """
        with open(self.input_path, "r", encoding="utf-8") as f:
            all_pages = json.load(f)
        pages = []
        for page in all_pages:
            self.stats["total_pages_processed"] += 1
            
            if page.get("filter_decision") == "keep":
                pages.append(page)
                self.stats["substantive_pages"] += 1
        
        logger.info(
            f"Loaded {self.stats['substantive_pages']} substantive pages "
            f"(filtered {self.stats['total_pages_processed'] - self.stats['substantive_pages']} pages)"
        )
        return pages
    
    def split_with_nltk(self, text: str) -> List[str]:
        """
        Split text into sentences using NLTK with abbreviation handling.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        # Pre-process abbreviations to prevent sentence breaks
        # Replace common abbreviations with placeholders
        text = self._protect_abbreviations(text)
        
        # Split sentences using NLTK
        sentences = sent_tokenize(text)
        
        # Restore abbreviations
        sentences = [self._restore_abbreviations(s) for s in sentences]
        
        return sentences
    
    def _protect_abbreviations(self, text: str) -> str:
        """
        Replace common abbreviations with placeholders to prevent sentence breaking.
        
        Args:
            text: Input text
        
        Returns:
            Text with abbreviations protected
        """
        # Common abbreviations that should NOT cause sentence breaks
        abbreviations = [
            r'\bDr\.',      # Doctor
            r'\bMr\.',      # Mister
            r'\bMrs\.',     # Mistress
            r'\bMs\.',      # Ms.
            r'\bProf\.',    # Professor
            r'\bSt\.',      # Saint
            r'\bEtc\.',     # Etc.
            r'\bVs\.',      # Versus
            r'\bNo\.',      # Number
            r'\bVol\.',     # Volume
            r'\bp\.',       # page
            r'\bpp\.',      # pages
            r'\be\.g\.',    # for example
            r'\bi\.e\.',    # that is
            r'\bU\.S\.',    # United States
            r'\bGovt\.',   # Government
            r'\bInc\.',    # Incorporated
            r'\bGov\.',    # Governor
            r'\bU\.K\.',    # United Kingdom
            r'\bB\.R\.',    # Initials (B.R.)
            r'\bA\.V\.',    # Initials (A.V.)
            r'\b[A-Z]\.[A-Z]\.',  # General initials pattern (e.g., A.B.)
        ]
        
        protected = text
        for i, abbr in enumerate(abbreviations):
            # Replace with unique placeholder
            protected = re.sub(abbr, f'__ABBR_{i}__', protected, flags=re.IGNORECASE)
        
        return protected
    
    def _restore_abbreviations(self, text: str) -> str:
        """
        Restore protected abbreviations.
        
        Args:
            text: Text with placeholders
        
        Returns:
            Text with abbreviations restored
        """
        abbreviations = [
            'Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.', 'St.', 'Etc.', 'Vs.',
            'No.', 'Vol.', 'Govt.', 'Inc.', 'Gov.', 'p.', 'pp.', 'e.g.', 'i.e.', 'U.S.', 'U.K.',
            'B.R.', 'A.V.'
        ]
        
        restored = text
        for i, abbr in enumerate(abbreviations):
            restored = restored.replace(f'__ABBR_{i}__', abbr)
        
        # Restore remaining abbreviations with initials pattern
        restored = re.sub(r'__ABBR_(\d+)__', lambda m: abbreviations[int(m.group(1))] if int(m.group(1)) < len(abbreviations) else m.group(0), restored)
        
        return restored
    
    def split_with_fallback(self, text: str) -> List[str]:
        """
        Fallback sentence splitter using regex.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        # Simple regex-based sentence splitting
        # Split on period, question mark, exclamation followed by space/newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def split_text_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using best available method.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        if NLTK_AVAILABLE:
            sentences = self.split_with_nltk(text)
        else:
            sentences = self.split_with_fallback(text)
        
        # Filter out very short sentences (likely noise)
        sentences = [
            s.strip() for s in sentences
            if len(s.strip()) >= MIN_SENTENCE_LENGTH
        ]
        
        return sentences

    def normalize_text(self, text: str) -> str:
        """
        Normalize OCR text before sentence splitting.

        - Unicode normalize (NFKC)
        - Remove soft hyphen
        - Fix common OCR artifacts
        - Join hyphenated line breaks
        - Collapse whitespace
        """
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\u00ad", "")  # soft hyphen
        normalized = normalized.replace("\ufb01", "fi").replace("\ufb02", "fl")
        normalized = normalized.replace("ù", "-")

        # Join hyphenated line breaks: e.g., "repre-\nsentation" -> "representation"
        normalized = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", normalized)

        # Replace newlines and tabs with spaces
        normalized = re.sub(r"[\r\n\t]+", " ", normalized)

        # Collapse repeated whitespace
        normalized = re.sub(r"\s+", " ", normalized).strip()

        return normalized
    
    def generate_sentence_id(self, page_number: int, sentence_index: int, text: str) -> str:
        """
        Generate unique sentence ID.
        
        Format: sent_{page}_{index}_{hash}
        
        Args:
            page_number: Page number
            sentence_index: Index within page (0-based)
            text: Sentence text (for uniqueness)
        
        Returns:
            Unique sentence ID
        """
        # Use hash of text for additional uniqueness guarantee
        text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
        return f"sent_{page_number:04d}_{sentence_index:03d}_{text_hash}"
    
    def extract_sentences_from_pages(
        self,
        pages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Extract sentences from all pages.
        
        Args:
            pages: List of page dictionaries
        
        Returns:
            List of sentence dictionaries
        """
        logger.info("Splitting pages into sentences...")
        
        all_sentences = []
        
        for page in pages:
            page_number = page["page_number"]
            text = self.normalize_text(page["text"])
            
            sentences = self.split_text_into_sentences(text)
            
            for idx, sentence_text in enumerate(sentences):
                sentence_id = self.generate_sentence_id(page_number, idx, sentence_text)
                
                sentence_data = {
                    "sentence_id": sentence_id,
                    "text": sentence_text,
                    "page_number": page_number,
                    "sentence_index_in_page": idx,
                    "char_count": len(sentence_text)
                }
                
                all_sentences.append(sentence_data)
            
            if page_number % 50 == 0:
                logger.info(f"  Processed page {page_number}...")
        
        self.stats["total_sentences"] = len(all_sentences)
        self.stats["sentences_per_page_avg"] = (
            len(all_sentences) / len(pages) if pages else 0
        )
        
        logger.info(f"Extracted {len(all_sentences)} sentences from {len(pages)} pages")
        return all_sentences
    
    def save_sentences(self, sentences: List[Dict[str, Any]]) -> None:
        """
        Save sentences to JSON array file.
        
        Args:
            sentences: List of sentence dictionaries
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(sentences, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(sentences)} sentences to {self.output_path}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run complete sentence splitting pipeline.
        
        Returns:
            Sentence extraction statistics
        """
        pages = self.load_substantive_pages()
        sentences = self.extract_sentences_from_pages(pages)
        self.save_sentences(sentences)
        
        logger.info(f"Sentence Splitting Complete: {self.stats}")
        return self.stats


def run_sentence_splitting(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """
    Convenience function to run sentence splitting.
    
    Args:
        input_path: Path to filtered_pages.jsonl
        output_path: Path to sentences.jsonl
    
    Returns:
        Splitting statistics
    """
    splitter = SentenceSplitter(input_path, output_path)
    return splitter.run()


if __name__ == "__main__":
    from config import FILTERED_PAGES, SENTENCES_FILE
    
    logging.basicConfig(level=logging.INFO)
    
    if FILTERED_PAGES.exists():
        stats = run_sentence_splitting(FILTERED_PAGES, SENTENCES_FILE)
        print(f"\nSentence splitting complete: {stats}")
    else:
        print(f"Input not found: {FILTERED_PAGES}")
        print("  Run page_filter.py first")
