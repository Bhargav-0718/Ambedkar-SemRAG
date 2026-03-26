"""
Configuration for production SemRAG pipeline.
All settings centralized for audit trail and reproducibility.
"""

import os
from pathlib import Path

# === PROJECT STRUCTURE ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PIPELINE_DIR = SRC_DIR / "pipeline"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# === DATA FILES ===
INPUT_PDF = RAW_DIR / "Volume1.pdf"
EXTRACTED_PAGES = DATA_DIR / "extracted_pages.json"
FILTERED_PAGES = DATA_DIR / "filtered_pages.json"
SENTENCES_FILE = DATA_DIR / "sentences.json"
CHUNKS_FILE = DATA_DIR / "chunks.json"  # Semantic chunks from chunking pipeline

# === GRAPH & ENTITY DATA ===
ENTITIES_DIR = DATA_DIR / "entities"
ENTITIES_FILE = ENTITIES_DIR / "entities.json"
RELATIONSHIPS_FILE = ENTITIES_DIR / "relationships.json"
GRAPH_FILE = ENTITIES_DIR / "graph.gpickle"

# === LANGFUSE CONFIG ===
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# === LLM CONFIG ===
# For page classification (cheap model)
PAGE_CLASSIFIER_MODEL = "gemini-2.5-flash-lite"
PAGE_CLASSIFIER_TEMPERATURE = 0.0
PAGE_CLASSIFIER_MAX_TOKENS = 100

# For answer generation (premium model)
ANSWER_MODEL = "gemini-2.5-flash"
ANSWER_TEMPERATURE = 0.3
ANSWER_MAX_TOKENS = 2000

# For community summaries (premium model)
SUMMARY_MODEL = "gemini-2.5-flash"
SUMMARY_TEMPERATURE = 0.2
SUMMARY_MAX_TOKENS = 1500

# === API KEYS ===
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # GPT-4o mini for entity extraction
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # Free tier: 30 req/min, 14,400/day
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")  # Local Ollama

# === EMBEDDING CONFIG ===
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMENSION = 768  # Truncated from default 3072 (requires normalization)

# Batch embeddings (Gemini Batch API)
BATCH_EMBEDDINGS_ENABLED = False  # Set True to use async batch embeddings
BATCH_EMBEDDINGS_MAX_REQUESTS = 1000  # Max contents per batch job (inline)
BATCH_EMBEDDINGS_POLL_SECONDS = 10  # Poll interval for batch job status

# Batch entity extraction (Gemini Batch API)
BATCH_ENTITY_EXTRACTION_ENABLED = False  # Set True to use async batch entity extraction (50% cost savings, requires quota)
BATCH_ENTITY_EXTRACTION_MAX_REQUESTS = 500  # Max extraction requests per batch job
BATCH_ENTITY_EXTRACTION_POLL_SECONDS = 15  # Poll interval for batch job status

# === CHUNKING CONFIG ===
# Semantic chunking based on SemRAG paper (groups sentences by cosine similarity)
CHUNKING_MODE = "semantic"  # "paragraph" or "semantic"

# Semantic chunking settings (from SemRAG paper Algorithm 1)
# Cosine similarity threshold for grouping adjacent sentences
SIMILARITY_THRESHOLD = 0.60  # Increased from 0.55 to capture more semantic coherence
MIN_CHUNK_SENTENCES = 3  # Minimum sentences to form a chunk (increased for better context)
MAX_CHUNK_SENTENCES = 30  # Increased from 20 to allow larger chunks
BUFFER_SENTENCES = 7  # Overlap 7 sentences between chunks for better context and lookahead

# Token-based splitting (when chunks exceed limits)
TOKEN_LIMIT = 1024  # Maximum tokens per chunk (from SemRAG paper)
OVERLAP_TOKENS = 128  # Overlap tokens for sub-chunks if splitting needed

# Character limits as fallback
MIN_CHUNK_CHARS = 600  # Increased from 450
MAX_CHUNK_CHARS = 2000  # Increased from 1400 to allow larger semantic chunks

# === SENTENCE SPLITTING CONFIG ===
MIN_SENTENCE_LENGTH = 10  # Minimum characters to be considered a sentence

# === PAGE FILTERING CONFIG ===
# Heuristic filter keywords (NO LLM)
JUNK_PAGE_KEYWORDS = [
    "table of contents",
    "isbn",
    "copyright",
    "publisher",
    "all rights reserved",
    "printed in",
    "published by",
    "index",
    "bibliography",
    "acknowledgment",
    "acknowledgement",
    "about the author",
    "about the editor",
]

# Pages requiring LLM classification
AMBIGUOUS_PAGE_KEYWORDS = [
    "preface",
    "foreword",
    "introduction",
    "prologue",
]

# === SEMRAG CONFIG ===
# Local retrieval
LOCAL_RETRIEVAL_TOP_K = 10

# Global retrieval
GLOBAL_RETRIEVAL_TOP_K = 5
COMMUNITY_DETECTION_RESOLUTION = 1.0  # Louvain algorithm resolution

# === PINECONE CONFIG ===
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "eu-west-2-aws")
PINECONE_INDEX = "ambedkar-writing-speech-2026-vol1"  # SemRAG index

# Entity extraction model
ENTITY_EXTRACTION_PROVIDER = "openai"  # "openai" (gpt-4o-mini), "groq", "ollama" (local), or "google"
ENTITY_EXTRACTION_MODEL = "gpt-4o-mini"  # OpenAI: gpt-4o-mini; Groq: llama-3.1-70b-versatile; Ollama: mistral, llama2; Google: gemini-2.5-flash-lite
ENTITY_EXTRACTION_TEMPERATURE = 0.2
ENTITY_EXTRACTION_MAX_TOKENS = 3000

# === VALIDATION CONFIG ===
STRICT_VALIDATION = True  # Fail hard on any data loss
ENABLE_ASSERTIONS = True  # Enable all assert statements

# === BOOK METADATA ===
# These should be extracted dynamically or configured per book
BOOK_NAME = "Volume 1"  # Update based on actual PDF
VOLUME_NUMBER = 1
PUBLICATION_YEAR = 2024  # Update based on actual PDF

# === LOGGING ===
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# === COST TRACKING ===
# Google Gemini pricing (as of Jan 2026, verify current rates)
# ============================================================
# GEMINI PRICING (per token)
# ============================================================

PRICING = {

    # ------------------------
    # Gemini Flash Lite
    # ------------------------
    "gemini-2.5-flash-lite": {
        "input": 0.10 / 1_000_000,
        "output": 0.40 / 1_000_000
    },
    "gemini-2.5-flash-lite-batch": {
        "input": 0.05 / 1_000_000,
        "output": 0.20 / 1_000_000
    },

    # ------------------------
    # Gemini Flash
    # ------------------------
    "gemini-2.5-flash": {
        "input": 0.30 / 1_000_000,
        "output": 2.50 / 1_000_000
    },
    "gemini-2.5-flash-batch": {
        "input": 0.15 / 1_000_000,
        "output": 1.25 / 1_000_000
    },

    # ------------------------
    # Gemini Pro
    # ------------------------
    "gemini-2.5-pro": {
        "input": 1.25 / 1_000_000,
        "output": 10.00 / 1_000_000
    },
    "gemini-2.5-pro-batch": {
        "input": 0.625 / 1_000_000,
        "output": 5.00 / 1_000_000
    },

    # ------------------------
    # Embeddings
    # ------------------------
    "models/gemini-embedding-001": {
        "input": 0.15 / 1_000_000,
        "output": 0.0
    },
    "models/gemini-embedding-001-batch": {
        "input": 0.075 / 1_000_000,
        "output": 0.0
    },
}



def ensure_directories():
    """Create all required directories if they don't exist."""
    directories = [
        DATA_DIR,
        RAW_DIR,
        PIPELINE_DIR,
        PROMPTS_DIR,
        LOGS_DIR,
        RESULTS_DIR,
        ENTITIES_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# === DEEPSEEK (RAGXplain) CONFIG ===
# These are used by the RAGXplain evaluator when calling DeepSeek v3.2
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v3.2")
DEEPSEEK_TIMEOUT = int(os.getenv("DEEPSEEK_TIMEOUT", "60"))



def validate_config():
    """Validate that all required configuration is present."""
    errors = []
    
    if not GOOGLE_API_KEY:
        errors.append("GOOGLE_API_KEY environment variable not set")

    if not INPUT_PDF.exists():
        errors.append(f"Input PDF not found at {INPUT_PDF}")
    
    if errors:
        raise ValueError(f"Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))


if __name__ == "__main__":
    ensure_directories()
    try:
        validate_config()
        print("Configuration valid")
    except ValueError as e:
        print(f"Configuration errors:\n{e}")
