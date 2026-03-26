"""
Semantic Chunking Module (Step 4).
Embedding-based semantic chunking with exactly 1 buffer sentence.
"""

import logging
import json
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from tqdm import tqdm

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    logging.warning("google-genai not installed")

from src.utils.langfuse_client import get_langfuse_client
from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    SIMILARITY_THRESHOLD,
    MIN_CHUNK_SENTENCES,
    MAX_CHUNK_SENTENCES,
    BUFFER_SENTENCES,
    MIN_CHUNK_CHARS,
    MAX_CHUNK_CHARS,
    BATCH_EMBEDDINGS_ENABLED,
    BATCH_EMBEDDINGS_MAX_REQUESTS,
    BATCH_EMBEDDINGS_POLL_SECONDS,
)

logger = logging.getLogger(__name__)


@dataclass
class Sentence:
    """Sentence data with embedding."""
    sentence_id: str
    text: str
    page_number: int
    sentence_index_in_page: int
    embedding: np.ndarray = None


class SemanticChunker:
    """
    Semantic chunker using embedding-based similarity.
    
    Algorithm:
    1. Embed all sentences
    2. Compute cosine similarity between consecutive sentences
    3. Break chunk when similarity < threshold
    4. Add exactly 1 buffer sentence from previous chunk
    
    HARD RULES (enforced with assertions):
    - Every sentence is PRIMARY in exactly one chunk
    - Every sentence (except first) may be BUFFER in at most one chunk
    - No sentence is unassigned
    - No sentence is primary twice
    """
    
    def __init__(self, input_path: Path, output_path: Path):
        """
        Initialize semantic chunker.
        
        Args:
            input_path: Path to sentences.jsonl
            output_path: Path to chunks.jsonl
        """
        self.input_path = input_path
        self.output_path = output_path
        self.langfuse = get_langfuse_client()
        
        if GENAI_AVAILABLE:
            self.genai_client = genai.Client(api_key=GOOGLE_API_KEY)
        else:
            raise RuntimeError("google-genai required for embeddings")
        
        self.stats = {
            "total_sentences": 0,
            "total_chunks": 0,
            "avg_sentences_per_chunk": 0,
            "min_chunk_size": 0,
            "max_chunk_size": 0,
        }
    
    def load_sentences(self) -> List[Sentence]:
        """
        Load sentences from JSON array file.
        
        Returns:
            List of Sentence objects
        """
        with open(self.input_path, "r", encoding="utf-8") as f:
            data_list = json.load(f)
        
        sentences = []
        for data in data_list:
            sentences.append(
                Sentence(
                    sentence_id=data["sentence_id"],
                    text=data["text"],
                    page_number=data["page_number"],
                    sentence_index_in_page=data["sentence_index_in_page"],
                )
            )

        self.stats["total_sentences"] = len(sentences)
        logger.info(f"Loaded {len(sentences)} sentences for embedding")
        return sentences

    def embed_sentences_batch(
        self,
        sentences: List[Sentence],
        batch_size: int = 50,
    ) -> List[Sentence]:
        """Generate embeddings for sentences in batches (sequential embed calls)."""
        if BATCH_EMBEDDINGS_ENABLED:
            return self.embed_sentences_batch_api(
                sentences,
                batch_size=BATCH_EMBEDDINGS_MAX_REQUESTS,
            )

        total_tokens = 0
        
        # Create progress bar
        num_batches = (len(sentences) + batch_size - 1) // batch_size
        pbar = tqdm(total=len(sentences), desc="Embedding sentences", unit="sent")

        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            texts = [s.text for s in batch]

            try:
                # Use correct google.genai API: contents can be string or list
                resp = self.genai_client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts,
                )

                # Extract embeddings from response
                # When contents is a list, response has .embeddings (list)
                # When contents is a string, response has .embedding (single)
                if hasattr(resp, 'embeddings'):
                    embeddings = [np.array(emb.values) for emb in resp.embeddings]
                else:
                    embeddings = [np.array(resp.embedding.values)]

                for j, embedding in enumerate(embeddings):
                    batch[j].embedding = embedding

                tokens = sum(int(len(text.split()) * 1.3) for text in texts)
                total_tokens += tokens
                
                # Update progress bar
                pbar.update(len(batch))
                
                # Track embedding batch with Langfuse
                self.langfuse.trace_embedding_call(
                    operation=f"embed_batch_{i//batch_size}",
                    model=EMBEDDING_MODEL,
                    token_count=tokens,
                    num_embeddings=len(embeddings),
                    metadata={
                        "batch_index": i // batch_size,
                        "batch_size": len(texts),
                        "embedding_dim": len(embeddings[0]) if embeddings else 0,
                    }
                )

            except Exception as exc:
                pbar.close()
                logger.error(f"Embedding batch {i} failed: {exc}")
                self.langfuse.flush()
                raise

        # Close progress bar and flush traces
        pbar.close()
        self.langfuse.flush()
        logger.info(f"[OK] Generated {len(sentences)} embeddings ({total_tokens} tokens)")
        
        return sentences

    def embed_sentences_batch_api(
        self,
        sentences: List[Sentence],
        batch_size: int = 1000,
    ) -> List[Sentence]:
        """Generate embeddings using Gemini Batch API (async)."""
        total_tokens = 0
        pbar = tqdm(total=len(sentences), desc="Embedding sentences (batch)", unit="sent")

        completed_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }

        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]

            inlined_requests = {
                "contents": [{"parts": [{"text": s.text}]} for s in batch],
                "config": {
                    "output_dimensionality": EMBEDDING_DIMENSION,
                },
            }

            try:
                batch_job = self.genai_client.batches.create_embeddings(
                    model=EMBEDDING_MODEL,
                    src={"inlined_requests": inlined_requests},
                    config={"display_name": f"embed_batch_{i // batch_size}"},
                )

                job_name = batch_job.name
                while batch_job.state.name not in completed_states:
                    time.sleep(BATCH_EMBEDDINGS_POLL_SECONDS)
                    batch_job = self.genai_client.batches.get(name=job_name)

                if batch_job.state.name != "JOB_STATE_SUCCEEDED":
                    raise RuntimeError(
                        f"Batch job {job_name} failed with state {batch_job.state.name}"
                    )

                responses = None
                if batch_job.dest:
                    responses = batch_job.dest.inlined_embed_content_responses

                if not responses:
                    raise RuntimeError(f"Batch job {job_name} returned no responses")

                if len(responses) != len(batch):
                    raise RuntimeError(
                        f"Batch job {job_name} response count mismatch: {len(responses)} != {len(batch)}"
                    )

                batch_tokens = 0
                for sent, resp in zip(batch, responses):
                    if resp.error:
                        raise RuntimeError(f"Embedding error: {resp.error}")
                    if not resp.response or not resp.response.embedding:
                        raise RuntimeError("Missing embedding response")

                    values = resp.response.embedding.values or []
                    sent.embedding = np.array(values)
                    if resp.response.token_count:
                        batch_tokens += resp.response.token_count

                if batch_tokens == 0:
                    batch_tokens = sum(int(len(s.text.split()) * 1.3) for s in batch)

                total_tokens += batch_tokens

                pbar.update(len(batch))

                self.langfuse.trace_embedding_call(
                    operation=f"embed_batch_{i // batch_size}",
                    model=EMBEDDING_MODEL,
                    token_count=batch_tokens,
                    num_embeddings=len(batch),
                    metadata={
                        "batch_index": i // batch_size,
                        "batch_size": len(batch),
                        "embedding_dim": len(values) if values else 0,
                        "batch_api": True,
                    },
                )

            except Exception as exc:
                pbar.close()
                logger.error(f"Embedding batch {i} failed: {exc}")
                self.langfuse.flush()
                raise

        pbar.close()
        self.langfuse.flush()
        logger.info(f"[OK] Generated {len(sentences)} embeddings ({total_tokens} tokens)")
        return sentences
    
    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1: First embedding
            emb2: Second embedding
        
        Returns:
            Cosine similarity (-1 to 1)
        """
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def create_chunks(self, sentences: List[Sentence]) -> List[Dict[str, Any]]:
        """
        Create semantic chunks with buffer sentences.
        
        Algorithm:
        1. Start new chunk
        2. Add sentences until similarity drops below threshold
        3. When breaking, add 1 buffer sentence from previous chunk
        4. Continue until all sentences assigned
        
        Args:
            sentences: List of sentences with embeddings
        
        Returns:
            List of chunk dictionaries
        """
        logger.info(f"Creating semantic chunks (threshold: {SIMILARITY_THRESHOLD})...")
        
        chunks = []
        current_chunk_sentences = []
        current_buffer_sentence: Sentence | None = None
        chunk_id = 0
        
        for i, sentence in enumerate(sentences):
            # Add first sentence or check similarity
            if i == 0:
                current_chunk_sentences.append(sentence)
            else:
                # Compute similarity with last sentence in current chunk
                last_sentence = current_chunk_sentences[-1]
                similarity = self.cosine_similarity(
                    sentence.embedding,
                    last_sentence.embedding
                )
                
                # Decide whether to continue chunk or break
                should_break = (
                    similarity < SIMILARITY_THRESHOLD or
                    len(current_chunk_sentences) >= MAX_CHUNK_SENTENCES
                )
                
                if should_break and len(current_chunk_sentences) >= MIN_CHUNK_SENTENCES:
                    # Finalize the current chunk, attaching any buffer set for it
                    chunk = self.finalize_chunk(
                        chunk_id,
                        current_chunk_sentences,
                        buffer_sentence=current_buffer_sentence,
                    )
                    chunks.append(chunk)
                    chunk_id += 1

                    # Prepare buffer for the NEXT chunk: last sentence of the chunk just closed
                    current_buffer_sentence = current_chunk_sentences[-1] if BUFFER_SENTENCES > 0 else None

                    # Start the next chunk with the current sentence
                    current_chunk_sentences = [sentence]
                else:
                    # Continue current chunk
                    current_chunk_sentences.append(sentence)
        
        # Finalize last chunk
        if current_chunk_sentences:
            # Finalize the last chunk, attaching its buffer (from previous chunk if any)
            chunk = self.finalize_chunk(
                chunk_id,
                current_chunk_sentences,
                buffer_sentence=current_buffer_sentence,
            )
            chunks.append(chunk)
        
        # Post-process: merge too-small and split too-large by character count
        chunks = self._refine_chunks_by_char(sentences, chunks)

        # Recompute buffers: buffer of chunk i is last primary sentence of chunk i-1
        for idx, chunk in enumerate(chunks):
            if idx == 0 or BUFFER_SENTENCES == 0:
                chunk["buffer_sentence_ids"] = []
                chunk["num_buffer_sentences"] = 0
            else:
                prev_last = chunks[idx - 1]["primary_sentence_ids"][-1]
                chunk["buffer_sentence_ids"] = [prev_last]
                chunk["num_buffer_sentences"] = 1

        self.stats["total_chunks"] = len(chunks)
        logger.info(f"Created {len(chunks)} semantic chunks (refined)")
        return chunks

    def _refine_chunks_by_char(
        self,
        sentences: List[Sentence],
        chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge small chunks and split large ones using character thresholds."""
        # Build map from sentence_id to Sentence
        sent_map = {s.sentence_id: s for s in sentences}

        # First pass: aggressively merge ALL chunks that are below MIN_CHUNK_CHARS
        # with adjacent chunks until we reach the minimum size
        def pass_merge_small_chunks(chunks_in):
            """Merge all small chunks forward until they reach minimum size or end of list."""
            if not chunks_in:
                return []

            merged = []
            i = 0
            while i < len(chunks_in):
                current = chunks_in[i].copy()

                # Keep merging with next chunks until current reaches MIN_CHUNK_CHARS
                j = i + 1
                while current["char_count"] < MIN_CHUNK_CHARS and j < len(chunks_in):
                    next_chunk = chunks_in[j]
                    current["primary_sentence_ids"] += next_chunk["primary_sentence_ids"]
                    current["text"] = current["text"] + " " + next_chunk["text"]
                    current["char_count"] = len(current["text"])
                    current["num_primary_sentences"] = len(current["primary_sentence_ids"])
                    current["page_range"] = [
                        min(current["page_range"][0], next_chunk["page_range"][0]),
                        max(current["page_range"][1], next_chunk["page_range"][1]),
                    ]
                    j += 1

                # If we hit the end and still small, merge backwards into previous chunk
                if current["char_count"] < MIN_CHUNK_CHARS and j >= len(chunks_in) and merged:
                    prev = merged[-1]
                    prev["primary_sentence_ids"] += current["primary_sentence_ids"]
                    prev["text"] = prev["text"] + " " + current["text"]
                    prev["char_count"] = len(prev["text"])
                    prev["num_primary_sentences"] = len(prev["primary_sentence_ids"])
                    prev["page_range"] = [
                        min(prev["page_range"][0], current["page_range"][0]),
                        max(prev["page_range"][1], current["page_range"][1]),
                    ]
                else:
                    merged.append(current)
                i = j

            return merged
        
        # Apply merging until no more changes (iterate until stable)
        current_chunks = chunks
        max_iterations = 10
        iteration = 0
        while iteration < max_iterations:
            new_chunks = pass_merge_small_chunks(current_chunks)
            # Check if any chunk is still below MIN_CHUNK_CHARS
            still_small = any(ch["char_count"] < MIN_CHUNK_CHARS for ch in new_chunks)
            if not still_small or len(new_chunks) == len(current_chunks):
                current_chunks = new_chunks
                break
            current_chunks = new_chunks
            iteration += 1
        
        if iteration > 0:
            logger.info(f"Merged chunks: {len(chunks)} → {len(current_chunks)} chunks after {iteration} passes")

        # Split chunks that exceed max chars
        refined: List[Dict[str, Any]] = []
        next_id = 0
        for ch in current_chunks:
            if ch["char_count"] <= MAX_CHUNK_CHARS:
                ch["chunk_id"] = f"chunk_{next_id:04d}"
                next_id += 1
                refined.append(ch)
                continue

            # Split by sentence boundaries until <= MAX_CHUNK_CHARS
            split_start_index = len(refined)
            prim_ids = ch["primary_sentence_ids"]
            start = 0
            while start < len(prim_ids):
                cur_ids = []
                cur_text_parts = []
                cur_pages = []
                cur_len = 0
                while start < len(prim_ids) and cur_len < MAX_CHUNK_CHARS:
                    sid = prim_ids[start]
                    s = sent_map[sid]
                    cur_ids.append(sid)
                    cur_text_parts.append(s.text)
                    cur_pages.append(s.page_number)
                    cur_len += len(s.text) + (1 if cur_text_parts else 0)
                    start += 1

                text = " ".join(cur_text_parts)
                refined.append({
                    "chunk_id": f"chunk_{next_id:04d}",
                    "primary_sentence_ids": cur_ids,
                    "buffer_sentence_ids": [],  # will be recomputed later
                    "page_range": [min(cur_pages), max(cur_pages)] if cur_pages else ch["page_range"],
                    "num_primary_sentences": len(cur_ids),
                    "num_buffer_sentences": 0,
                    "text": text,
                    "char_count": len(text),
                })
                next_id += 1

            # If last split chunk is too small, merge it into previous chunk
            if len(refined) - split_start_index >= 2 and refined[-1]["char_count"] < MIN_CHUNK_CHARS:
                last = refined.pop()
                prev = refined[-1]
                prev["primary_sentence_ids"] += last["primary_sentence_ids"]
                prev["text"] = prev["text"] + " " + last["text"]
                prev["char_count"] = len(prev["text"])
                prev["num_primary_sentences"] = len(prev["primary_sentence_ids"])
                prev["page_range"] = [
                    min(prev["page_range"][0], last["page_range"][0]),
                    max(prev["page_range"][1], last["page_range"][1]),
                ]

        # Final pass to merge any remaining small chunks (e.g., trailing)
        final_chunks = pass_merge_small_chunks(refined)
        for idx, ch in enumerate(final_chunks):
            ch["chunk_id"] = f"chunk_{idx:04d}"

        return final_chunks
    
    def finalize_chunk(
        self,
        chunk_id: int,
        sentences: List[Sentence],
        buffer_sentence: Sentence = None
    ) -> Dict[str, Any]:
        """
        Finalize a chunk with metadata.
        
        Args:
            chunk_id: Unique chunk ID
            sentences: Primary sentences in chunk
            buffer_sentence: Buffer sentence (from previous chunk)
        
        Returns:
            Chunk dictionary
        """
        primary_ids = [s.sentence_id for s in sentences]
        buffer_ids = [buffer_sentence.sentence_id] if buffer_sentence else []
        
        page_numbers = [s.page_number for s in sentences]
        page_range = [min(page_numbers), max(page_numbers)]
        
        # Concatenate text
        full_text = " ".join(s.text for s in sentences)
        
        chunk = {
            "chunk_id": f"chunk_{chunk_id:04d}",
            "primary_sentence_ids": primary_ids,
            "buffer_sentence_ids": buffer_ids,
            "page_range": page_range,
            "num_primary_sentences": len(primary_ids),
            "num_buffer_sentences": len(buffer_ids),
            "text": full_text,
            "char_count": len(full_text)
        }
        
        return chunk
    
    def save_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Save chunks to JSON array file.
        
        Args:
            chunks: List of chunk dictionaries
        """
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(chunks)} chunks to {self.output_path}")
    
    def compute_chunk_stats(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Compute and update chunk statistics.
        
        Args:
            chunks: List of chunk dictionaries
        """
        chunk_sizes = [c["num_primary_sentences"] for c in chunks]
        
        self.stats["avg_sentences_per_chunk"] = np.mean(chunk_sizes)
        self.stats["min_chunk_size"] = min(chunk_sizes)
        self.stats["max_chunk_size"] = max(chunk_sizes)
    
    def validate_chunk_invariants(
        self,
        sentences: List[Sentence],
        chunks: List[Dict[str, Any]]
    ) -> None:
        """
        Validate SemRAG chunk invariants:
        1. Every sentence is PRIMARY in exactly one chunk
        2. Every sentence (except first) may be BUFFER in at most one chunk
        3. No sentence is unassigned
        4. No sentence is primary twice
        """
        logger.info("Validating chunk invariants...")
        
        all_sentence_ids = {s.sentence_id for s in sentences}
        
        # Track primary and buffer assignments
        primary_assignments = {}  # sentence_id -> chunk_id
        buffer_assignments = {}   # sentence_id -> chunk_id
        
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            
            # Check primary sentences
            for sent_id in chunk["primary_sentence_ids"]:
                if sent_id in primary_assignments:
                    raise AssertionError(
                        f"INVARIANT VIOLATED: Sentence {sent_id} is primary in multiple chunks: "
                        f"{primary_assignments[sent_id]} and {chunk_id}"
                    )
                primary_assignments[sent_id] = chunk_id
            
            # Check buffer sentences
            for sent_id in chunk["buffer_sentence_ids"]:
                if sent_id in buffer_assignments:
                    raise AssertionError(
                        f"INVARIANT VIOLATED: Sentence {sent_id} is buffer in multiple chunks: "
                        f"{buffer_assignments[sent_id]} and {chunk_id}"
                    )
                buffer_assignments[sent_id] = chunk_id
        
        # Check all sentences are assigned as primary
        assigned_primary = set(primary_assignments.keys())
        unassigned = all_sentence_ids - assigned_primary
        
        if unassigned:
            raise AssertionError(
                f"INVARIANT VIOLATED: {len(unassigned)} sentences not assigned as primary: "
                f"{list(unassigned)[:10]}..."
            )
        
        # Check no extra sentences
        extra = assigned_primary - all_sentence_ids
        if extra:
            raise AssertionError(
                f"INVARIANT VIOLATED: {len(extra)} unknown sentences in chunks: "
                f"{list(extra)[:10]}..."
            )
        
        logger.info(f"Chunk invariants validated: {len(sentences)} sentences, {len(chunks)} chunks")
        logger.info(f"  Primary assignments: {len(primary_assignments)}")
        logger.info(f"  Buffer assignments: {len(buffer_assignments)}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run complete semantic chunking pipeline.
        
        Returns:
            Chunking statistics
        """
        sentences = self.load_sentences()
        sentences = self.embed_sentences_batch(sentences)
        chunks = self.create_chunks(sentences)
        self.validate_chunk_invariants(sentences, chunks)
        self.compute_chunk_stats(chunks)
        self.save_chunks(chunks)
        
        logger.info(f"Semantic Chunking Complete: {self.stats}")
        return self.stats


def run_semantic_chunking(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """
    Convenience function to run semantic chunking.
    
    Args:
        input_path: Path to sentences.jsonl
        output_path: Path to chunks.jsonl
    
    Returns:
        Chunking statistics
    """
    chunker = SemanticChunker(input_path, output_path)
    return chunker.run()


if __name__ == "__main__":
    from config import SENTENCES_FILE, CHUNKS_FILE
    
    logging.basicConfig(level=logging.INFO)
    
    if SENTENCES_FILE.exists():
        stats = run_semantic_chunking(SENTENCES_FILE, CHUNKS_FILE)
        print(f"\nSemantic chunking complete: {stats}")
    else:
        print(f"Input not found: {SENTENCES_FILE}")
        print("  Run sentence_splitter.py first")
