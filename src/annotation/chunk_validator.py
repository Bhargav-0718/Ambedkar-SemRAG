"""
Validate that semantic chunks cover all sentences exactly once as primary,
with buffer rules matching the semantic chunker invariants.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def run_validation(
    sentences_path: Path,
    chunks_path: Path,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load sentences.json and chunks.json and verify SemRAG chunking invariants.

    Returns:
        Dict with ``passed`` (bool) and ``stats`` (coverage / assignment counts).
    """
    del strict  # reserved for future relaxed modes

    if not sentences_path.exists():
        raise FileNotFoundError(f"Sentences file not found: {sentences_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    with open(sentences_path, "r", encoding="utf-8") as f:
        sentences: List[Dict[str, Any]] = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: List[Dict[str, Any]] = json.load(f)

    all_sentence_ids = {s["sentence_id"] for s in sentences}
    primary_assignments: Dict[str, str] = {}
    buffer_assignments: Dict[str, str] = {}

    errors: List[str] = []

    for chunk in chunks:
        cid = chunk.get("chunk_id", "?")
        for sent_id in chunk.get("primary_sentence_ids", []):
            if sent_id in primary_assignments:
                errors.append(
                    f"Sentence {sent_id} primary in {primary_assignments[sent_id]} and {cid}"
                )
            primary_assignments[sent_id] = str(cid)
        for sent_id in chunk.get("buffer_sentence_ids", []):
            if sent_id in buffer_assignments:
                errors.append(
                    f"Sentence {sent_id} buffer in {buffer_assignments[sent_id]} and {cid}"
                )
            buffer_assignments[sent_id] = str(cid)

    unassigned = all_sentence_ids - set(primary_assignments.keys())
    if unassigned:
        sample = list(unassigned)[:10]
        errors.append(f"{len(unassigned)} sentences not primary in any chunk (e.g. {sample})")

    extra = set(primary_assignments.keys()) - all_sentence_ids
    if extra:
        sample = list(extra)[:10]
        errors.append(f"{len(extra)} unknown sentence ids in chunks (e.g. {sample})")

    passed = len(errors) == 0
    if errors:
        for msg in errors:
            logger.error("Validation: %s", msg)

    stats = {
        "total_sentences": len(sentences),
        "total_chunks": len(chunks),
        "total_primary_assignments": len(primary_assignments),
        "total_buffer_assignments": len(buffer_assignments),
    }

    logger.info(
        "Chunk validation: %s (%d sentences, %d chunks)",
        "PASSED" if passed else "FAILED",
        stats["total_sentences"],
        stats["total_chunks"],
    )

    return {"passed": passed, "stats": stats, "errors": errors}
