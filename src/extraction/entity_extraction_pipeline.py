"""Entity Extraction Pipeline - OpenAI GPT-4o Mini

Extracts entities and relationships from semantic chunks.
Uses OpenAI GPT-4o Mini with JSON mode for reliable structured output.
"""

import logging
import sys
import json
import time
import threading
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

from tqdm import tqdm
from openai import OpenAI, APIError, RateLimitError
from dotenv import load_dotenv

from src.config import (
    CHUNKS_FILE,
    ENTITIES_FILE,
    RELATIONSHIPS_FILE,
    ENTITY_EXTRACTION_PROVIDER,
    ENTITY_EXTRACTION_MODEL,
    ENTITY_EXTRACTION_TEMPERATURE,
    ENTITY_EXTRACTION_MAX_TOKENS,
    PROMPTS_DIR,
    LOGS_DIR,
    ensure_directories,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "entity_extraction.log"),
    ],
)
logger = logging.getLogger("entity_extraction")

# Load environment variables from .env if present
load_dotenv()

# Suppress verbose HTTP client logs
logging.getLogger("httpx").setLevel(logging.WARNING)

# === CONSTANTS ===
RETRY_MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_SEC = 1.0
REQUEST_MIN_DELAY_SEC = 0.1  # Minimum delay between requests

# === BATCH CONFIG ===
USE_BATCH_PROCESSING = True
BATCH_SIZE = 8
MAX_WORKERS = 3


class EntityExtractor:
    """Extract entities and relationships using OpenAI GPT-4o Mini."""

    def __init__(self):
        """
        Initialize extractor.
        """
        if ENTITY_EXTRACTION_PROVIDER.lower() != "openai":
            logger.warning(f"Expected OpenAI provider, got {ENTITY_EXTRACTION_PROVIDER}")
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set in environment")
        
        self.client = OpenAI(api_key=api_key)
        
        # Verify model is gpt-4o-mini
        if ENTITY_EXTRACTION_MODEL != "gpt-4o-mini":
            logger.warning(f"Expected gpt-4o-mini, got {ENTITY_EXTRACTION_MODEL}")
        
        logger.info(f"Initialized EntityExtractor with {ENTITY_EXTRACTION_MODEL}")
        
        # Statistics
        self.stats = {
            "total_chunks": 0,
            "processed_chunks": 0,
            "extraction_errors": 0,
            "total_entities": 0,
            "total_relationships": 0,
            "api_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
        }
        self._lock = threading.Lock()

    def load_entity_prompt(self) -> str:
        """Load standard entity extraction prompt."""
        prompt_file = PROMPTS_DIR / "entity_extraction.txt"
        
        if prompt_file.exists():
            with open(prompt_file, "r", encoding="utf-8") as f:
                return f.read().strip()
        
        # Fallback: comprehensive prompt
        return """Extract all entities and relationships from the following text.

Return VALID JSON (no markdown, no formatting) with this exact structure:
{
  "entities": [
    {
      "name": "entity name",
      "type": "PERSON|ORGANIZATION|LOCATION|EVENT|CONCEPT|DATE",
      "description": "brief description of the entity"
    }
  ],
  "relationships": [
    {
      "source": "entity1 name",
      "relation": "relationship type",
      "target": "entity2 name",
      "description": "context about the relationship"
    }
  ]
}

TEXT TO EXTRACT FROM:
{chunk_text}

REQUIREMENTS:
1. Extract ALL significant entities mentioned
2. Link entities with their relationships
3. Return ONLY valid JSON - no markdown, no code blocks, no extra text
4. Entity types must be one of: PERSON, ORGANIZATION, LOCATION, EVENT, CONCEPT, DATE
5. Relationship types should be clear and specific (e.g., "wrote", "founded", "member of", "caused")
6. If no entities found, return empty arrays: {{"entities": [], "relationships": []}}
"""



    def extract_from_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract entities from a single chunk.
        
        Args:
            chunk: Chunk dictionary with 'chunk_id' and 'text'
            
        Returns:
            Dictionary with 'entities' and 'relationships' lists
        """
        chunk_id = chunk.get("chunk_id", "unknown")
        chunk_text = chunk["text"]
        
        # Prepare prompt
        prompt_template = self.load_entity_prompt()
        prompt = prompt_template.replace("{chunk_text}", chunk_text)
        
        # Try extraction with retry logic
        for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
            try:
                # Call OpenAI API with JSON mode
                response = self.client.chat.completions.create(
                    model=ENTITY_EXTRACTION_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=ENTITY_EXTRACTION_TEMPERATURE,
                    max_tokens=ENTITY_EXTRACTION_MAX_TOKENS,
                    response_format={"type": "json_object"},  # Enforce valid JSON
                )
                
                # Track API usage
                with self._lock:
                    self.stats["api_calls"] += 1
                    self.stats["total_input_tokens"] += response.usage.prompt_tokens
                    self.stats["total_output_tokens"] += response.usage.completion_tokens
                
                result_text = response.choices[0].message.content.strip()
                
                # Parse JSON
                try:
                    extraction = json.loads(result_text)
                except json.JSONDecodeError as json_err:
                    logger.error(
                        f"Chunk {chunk_id} - Invalid JSON from API (attempt {attempt}/{RETRY_MAX_ATTEMPTS}): {json_err}"
                    )
                    if attempt < RETRY_MAX_ATTEMPTS:
                        time.sleep(RETRY_BASE_DELAY_SEC * attempt)
                        continue
                    else:
                        raise
                
                # Add chunk reference
                for entity in extraction.get("entities", []):
                    entity["source_chunk"] = chunk_id
                
                for rel in extraction.get("relationships", []):
                    rel["source_chunk"] = chunk_id
                
                # Update statistics
                with self._lock:
                    self.stats["processed_chunks"] += 1
                    self.stats["total_entities"] += len(extraction.get("entities", []))
                    self.stats["total_relationships"] += len(extraction.get("relationships", []))
                
                # Respect rate limits
                time.sleep(REQUEST_MIN_DELAY_SEC)
                
                return extraction
            
            except RateLimitError as e:
                # Handle rate limiting with exponential backoff
                delay = RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                if attempt < RETRY_MAX_ATTEMPTS:
                    logger.warning(f"Chunk {chunk_id} - Rate limited (attempt {attempt}), waiting {delay}s...")
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"Chunk {chunk_id} - Rate limit exceeded after {RETRY_MAX_ATTEMPTS} attempts")
                    with self._lock:
                        self.stats["extraction_errors"] += 1
                    return {"entities": [], "relationships": []}
            
            except APIError as e:
                # Handle API errors
                logger.error(f"Chunk {chunk_id} - API Error (attempt {attempt}/{RETRY_MAX_ATTEMPTS}): {e}")
                if attempt < RETRY_MAX_ATTEMPTS:
                    time.sleep(RETRY_BASE_DELAY_SEC * attempt)
                    continue
                else:
                    with self._lock:
                        self.stats["extraction_errors"] += 1
                    return {"entities": [], "relationships": []}
            
            except Exception as e:
                # Catch all other exceptions
                logger.error(f"Chunk {chunk_id} - Unexpected error (attempt {attempt}/{RETRY_MAX_ATTEMPTS}): {type(e).__name__}: {e}")
                if attempt < RETRY_MAX_ATTEMPTS:
                    time.sleep(RETRY_BASE_DELAY_SEC * attempt)
                    continue
                else:
                    with self._lock:
                        self.stats["extraction_errors"] += 1
                    return {"entities": [], "relationships": []}
        
        # Should not reach here, but just in case
        with self._lock:
            self.stats["extraction_errors"] += 1
        return {"entities": [], "relationships": []}

    def extract_from_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract entities from multiple chunks.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Dictionary with aggregated 'entities', 'relationships', and 'stats'
        """
        all_entities = []
        all_relationships = []
        
        self.stats["total_chunks"] = len(chunks)
        
        with tqdm(total=len(chunks), desc="Entity Extraction", unit="chunk") as pbar:
            if USE_BATCH_PROCESSING:
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                    for batch_start in range(0, len(chunks), BATCH_SIZE):
                        batch = chunks[batch_start:batch_start + BATCH_SIZE]
                        futures = {executor.submit(self.extract_from_chunk, c): c for c in batch}
                        for future in as_completed(futures):
                            extraction = future.result()
                            all_entities.extend(extraction.get("entities", []))
                            all_relationships.extend(extraction.get("relationships", []))
                            pbar.update(1)
            else:
                for chunk in chunks:
                    extraction = self.extract_from_chunk(chunk)
                    
                    all_entities.extend(extraction.get("entities", []))
                    all_relationships.extend(extraction.get("relationships", []))
                    
                    pbar.update(1)
        
        # Deduplicate entities by (name, type)
        unique_entities = self._deduplicate_entities(all_entities)
        
        return {
            "entities": unique_entities,
            "relationships": all_relationships,
            "stats": self.stats,
        }

    def _deduplicate_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deduplicate entities by name and type, add unique IDs.
        
        Args:
            entities: List of entity dictionaries
            
        Returns:
            List of deduplicated entities with entity_id field
        """
        seen = {}  # (name, type) -> list of entity dicts
        
        for entity in entities:
            name = entity.get("name", "").strip().lower()
            entity_type = entity.get("type", "").upper()
            
            if not name or not entity_type:
                continue
            
            key = (name, entity_type)
            if key not in seen:
                seen[key] = []
            seen[key].append(entity)
        
        # Build deduplicated list with entity_id
        unique_entities = []
        for (name, entity_type), entity_list in seen.items():
            # Use first occurrence as canonical
            canonical = entity_list[0]

            # Aggregate source chunks and frequency
            source_chunks = set()
            for ent in entity_list:
                if ent.get("source_chunk"):
                    source_chunks.add(ent.get("source_chunk"))
                for sc in ent.get("source_chunks", []) or []:
                    source_chunks.add(sc)
            if source_chunks:
                canonical["source_chunks"] = sorted(source_chunks)
            canonical["frequency"] = len(entity_list)
            
            # Generate entity_id: TYPE_name_###
            entity_id = f"{entity_type}_{name.replace(' ', '_')[:30]}_{len(unique_entities):03d}"
            canonical["entity_id"] = entity_id
            
            unique_entities.append(canonical)
        
        return unique_entities


def run_extraction() -> Dict[str, Any]:
    """Run entity extraction on chunks."""
    logger.info("=" * 70)
    logger.info("SemRAG - Entity Extraction")
    logger.info("=" * 70)
    
    # Load chunks
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    logger.info(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")
    
    # Extract entities
    extractor = EntityExtractor()
    results = extractor.extract_from_chunks(chunks)
    
    # Save results
    ENTITIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    with open(ENTITIES_FILE, "w", encoding="utf-8") as f:
        json.dump(results["entities"], f, indent=2, ensure_ascii=False)
    
    with open(RELATIONSHIPS_FILE, "w", encoding="utf-8") as f:
        json.dump(results["relationships"], f, indent=2, ensure_ascii=False)
    
    logger.info(f"\n[OK] Extraction complete:")
    logger.info(f"  - {len(results['entities'])} unique entities")
    logger.info(f"  - {len(results['relationships'])} relationships")
    logger.info(f"  - {results['stats']['extraction_errors']} extraction errors")
    logger.info(f"  - {results['stats']['processed_chunks']}/{results['stats']['total_chunks']} chunks processed")
    logger.info(f"\n[OK] Saved to:")
    logger.info(f"  - {ENTITIES_FILE}")
    logger.info(f"  - {RELATIONSHIPS_FILE}")
    
    return results


def main():
    """Run entity extraction pipeline."""
    ensure_directories()
    
    logger.info("=" * 70)
    logger.info("ENTITY EXTRACTION PIPELINE")
    logger.info("=" * 70)
    logger.info("")
    
    start_time = datetime.now()
    
    # Run extraction
    results = run_extraction()
    
    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("EXTRACTION SUMMARY")
    logger.info("=" * 70)
    logger.info(f"\nEntities: {len(results['entities'])}")
    logger.info(f"Relationships: {len(results['relationships'])}")
    logger.info(f"Errors: {results['stats']['extraction_errors']}")
    logger.info(f"API Calls: {results['stats']['api_calls']}")
    logger.info(f"Input Tokens: {results['stats']['total_input_tokens']:,}")
    logger.info(f"Output Tokens: {results['stats']['total_output_tokens']:,}")
    logger.info(f"Elapsed Time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    
    if elapsed > 0:
        logger.info(f"Chunks per Second: {(results['stats']['total_chunks'] / elapsed):.1f}")
    
    logger.info("\n[OK] Entity extraction pipeline complete!")


if __name__ == "__main__":
    main()
