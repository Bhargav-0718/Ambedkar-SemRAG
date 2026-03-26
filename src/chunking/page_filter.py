"""
Page Filtering Module (Step 2).
Two-stage filter: heuristic (no LLM) + LLM classifier for ambiguous pages.
"""

import logging
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from enum import Enum

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    logging.warning("google-genai not installed")

from src.utils.langfuse_client import get_langfuse_client
from src.config import (
    JUNK_PAGE_KEYWORDS,
    AMBIGUOUS_PAGE_KEYWORDS,
    PAGE_CLASSIFIER_MODEL,
    PAGE_CLASSIFIER_TEMPERATURE,
    PAGE_CLASSIFIER_MAX_TOKENS,
    GOOGLE_API_KEY,
    PROMPTS_DIR,
)

logger = logging.getLogger(__name__)


class FilterReason(Enum):
    """Fixed enumeration of filter reasons for audit trail."""

    TABLE_OF_CONTENTS = "table_of_contents"
    COPYRIGHT = "copyright_page"
    PUBLISHER_INFO = "publisher_info"
    IMAGE_ONLY = "image_only"
    INDEX = "index_page"
    BIBLIOGRAPHY = "bibliography"
    ACKNOWLEDGMENT = "acknowledgment"
    ABOUT_AUTHOR = "about_author"
    LLM_EDITORIAL = "llm_editorial"
    LLM_METADATA = "llm_metadata"
    LLM_NON_SUBSTANTIVE = "llm_non_substantive"
    SUBSTANTIVE = "substantive"  # Not filtered


class PageFilter:
    """Two-stage page filter: heuristic then LLM for ambiguous pages."""

    def __init__(self, input_path: Path, output_path: Path, prompt_path: Path):
        self.input_path = input_path
        self.output_path = output_path
        self.prompt_path = prompt_path
        self.langfuse = get_langfuse_client()

        if GENAI_AVAILABLE:
            self.genai_client = genai.Client(api_key=GOOGLE_API_KEY)
            self.genai_available = True
        else:
            self.genai_available = False
            logger.warning("Google GenAI not available, LLM filtering disabled")

        self.stats = {
            "total_pages": 0,
            "heuristic_filtered": 0,
            "llm_filtered": 0,
            "substantive_pages": 0,
            "filter_reasons": {},
        }

    def load_pages(self) -> List[Dict[str, Any]]:
        """Load extracted pages from JSON."""
        with open(self.input_path, "r", encoding="utf-8") as f:
            pages = json.load(f)

        self.stats["total_pages"] = len(pages)
        logger.info(f"Loaded {len(pages)} pages for filtering")
        return pages

    def heuristic_filter(self, page: Dict[str, Any]) -> Optional[FilterReason]:
        """Stage A: Fast heuristic filter using keyword matching."""
        text_lower = page["text"].lower()

        for keyword in JUNK_PAGE_KEYWORDS:
            if keyword in text_lower:
                if "table of contents" in text_lower or "contents" == text_lower.strip():
                    return FilterReason.TABLE_OF_CONTENTS
                if "isbn" in text_lower or "copyright" in text_lower or "all rights reserved" in text_lower:
                    return FilterReason.COPYRIGHT
                if "publisher" in text_lower or "printed in" in text_lower or "published by" in text_lower:
                    return FilterReason.PUBLISHER_INFO
                if "index" in text_lower and len(text_lower) < 200:
                    return FilterReason.INDEX
                if "bibliography" in text_lower:
                    return FilterReason.BIBLIOGRAPHY
                if "acknowledgment" in text_lower or "acknowledgement" in text_lower:
                    return FilterReason.ACKNOWLEDGMENT
                if "about the author" in text_lower or "about the editor" in text_lower:
                    return FilterReason.ABOUT_AUTHOR

        if len(page["text"].strip()) < 50:
            return FilterReason.IMAGE_ONLY

        for keyword in AMBIGUOUS_PAGE_KEYWORDS:
            if keyword in text_lower:
                return None

        return FilterReason.SUBSTANTIVE

    def load_classifier_prompt(self) -> str:
        """Load the LLM page classifier prompt."""
        if self.prompt_path.exists():
            with open(self.prompt_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        return """You are a page classifier for an academic political science book.

Classify this page as SUBSTANTIVE or NON-SUBSTANTIVE.

SUBSTANTIVE pages contain:
- Argumentative analysis
- Policy discussion
- Historical narrative
- Theoretical frameworks
- Data analysis
- Case studies

NON-SUBSTANTIVE pages contain:
- Editorial notes
- Forewords by other authors
- Prefaces about the book itself
- Publisher metadata
- Disclaimers

Return ONLY valid JSON:
{
  "is_substantive": true | false,
  "reason": "argumentative" | "editorial" | "metadata"
}

Page text:
{page_text}"""

    def llm_classify_page(self, page: Dict[str, Any]) -> FilterReason:
        """Stage B: LLM classification for ambiguous pages."""
        if not self.genai_available:
            logger.warning("Google GenAI unavailable, defaulting to substantive")
            return FilterReason.SUBSTANTIVE

        prompt_template = self.load_classifier_prompt()
        prompt = prompt_template.replace("{page_text}", page["text"][:2000])

        try:
            response = self.genai_client.models.generate_content(
                model=PAGE_CLASSIFIER_MODEL,
                contents=prompt,
                config={
                    "temperature": PAGE_CLASSIFIER_TEMPERATURE,
                    "max_output_tokens": PAGE_CLASSIFIER_MAX_TOKENS,
                    "response_mime_type": "application/json",
                },
            )

            result_text = response.text
            result = json.loads(result_text)

            input_tokens = self.genai_client.models.count_tokens(
                model=PAGE_CLASSIFIER_MODEL,
                contents=prompt,
            ).total_tokens
            output_tokens = self.genai_client.models.count_tokens(
                model=PAGE_CLASSIFIER_MODEL,
                contents=result_text,
            ).total_tokens

            # Langfuse will calculate cost server-side
            self.langfuse.trace_llm_call(
                operation="page_classification",
                model=PAGE_CLASSIFIER_MODEL,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                metadata={
                    "page_number": page["page_number"],
                    "is_substantive": result.get("is_substantive"),
                    "reason": result.get("reason"),
                },
            )

            if result.get("is_substantive"):
                return FilterReason.SUBSTANTIVE
            reason = result.get("reason", "non_substantive")
            if reason == "editorial":
                return FilterReason.LLM_EDITORIAL
            if reason == "metadata":
                return FilterReason.LLM_METADATA
            return FilterReason.LLM_NON_SUBSTANTIVE

        except Exception as exc:
            error_msg = str(exc)
            # Check if it's a 429 rate limit error
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg or "quota" in error_msg.lower():
                logger.warning(f"Rate limit hit for page {page['page_number']}, defaulting to substantive")
            else:
                logger.error(f"LLM classification failed for page {page['page_number']}: {exc}")
            # Always default to substantive on any error to keep pipeline running
            return FilterReason.SUBSTANTIVE

    def filter_page(self, page: Dict[str, Any]) -> Dict[str, Any]:
        """Apply two-stage filtering to a page."""
        heuristic_result = self.heuristic_filter(page)

        if heuristic_result == FilterReason.SUBSTANTIVE:
            page["filter_decision"] = "keep"
            page["filter_reason"] = heuristic_result.value
            page["filter_stage"] = "heuristic"
            self.stats["substantive_pages"] += 1
        elif heuristic_result is None:
            llm_result = self.llm_classify_page(page)
            if llm_result == FilterReason.SUBSTANTIVE:
                page["filter_decision"] = "keep"
                page["filter_reason"] = llm_result.value
                page["filter_stage"] = "llm"
                self.stats["substantive_pages"] += 1
            else:
                page["filter_decision"] = "drop"
                page["filter_reason"] = llm_result.value
                page["filter_stage"] = "llm"
                self.stats["llm_filtered"] += 1
                self.langfuse.trace_page_filtered(
                    page_number=page["page_number"],
                    reason=llm_result.value,
                    filter_stage="llm",
                )
        else:
            page["filter_decision"] = "drop"
            page["filter_reason"] = heuristic_result.value
            page["filter_stage"] = "heuristic"
            self.stats["heuristic_filtered"] += 1
            self.langfuse.trace_page_filtered(
                page_number=page["page_number"],
                reason=heuristic_result.value,
                filter_stage="heuristic",
            )

        reason = page["filter_reason"]
        self.stats["filter_reasons"][reason] = self.stats["filter_reasons"].get(reason, 0) + 1

        return page

    def filter_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter all pages through two-stage filter."""
        logger.info("Starting two-stage page filtering...")

        filtered_pages = []
        for i, page in enumerate(pages, 1):
            filtered_page = self.filter_page(page)
            filtered_pages.append(filtered_page)

            if i % 50 == 0:
                logger.info(f"  Filtered {i}/{len(pages)} pages...")

        logger.info(f"Filtered {len(pages)} pages")
        return filtered_pages

    def save_filtered_pages(self, pages: List[Dict[str, Any]]) -> None:
        """Save filtered pages (keep + drop decisions)."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.output_path, "w", encoding="utf-8") as f:
            for page in pages:
                f.write(json.dumps(page, ensure_ascii=False) + "\n")

        logger.info(f"Saved {len(pages)} filtered pages to {self.output_path}")

    def run(self) -> Dict[str, Any]:
        """Run complete page filtering pipeline."""
        pages = self.load_pages()
        filtered_pages = self.filter_pages(pages)
        self.save_filtered_pages(filtered_pages)

        logger.info(f"Page Filtering Complete: {self.stats}")
        return self.stats


def run_page_filtering(
    input_path: Path,
    output_path: Path,
    prompt_path: Path,
) -> Dict[str, Any]:
    """Convenience function to run page filtering."""
    filter_obj = PageFilter(input_path, output_path, prompt_path)
    return filter_obj.run()


if __name__ == "__main__":
    from config import EXTRACTED_PAGES, FILTERED_PAGES

    logging.basicConfig(level=logging.INFO)

    prompt_path = PROMPTS_DIR / "page_classifier.txt"

    if EXTRACTED_PAGES.exists():
        stats = run_page_filtering(EXTRACTED_PAGES, FILTERED_PAGES, prompt_path)
        print(f"\nFiltering complete: {stats}")
    else:
        print(f"Input not found: {EXTRACTED_PAGES}")
        print("  Run pdf_extractor.py first")
