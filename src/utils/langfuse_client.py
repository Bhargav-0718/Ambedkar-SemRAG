"""
Langfuse-compatible no-op client for minimal / open-source installs.

The full Langfuse integration is kept out of version control (see .gitignore);
this module preserves import paths and call sites without requiring credentials.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class LangfuseClient:
    """Stub: same public surface as the real client; tracing is disabled."""

    enabled: bool = False

    def __init__(self) -> None:
        self.client = _NullSdk()

    def start_trace(self, name: str, metadata: Optional[Dict[str, Any]] = None):
        return None

    def end_trace(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def log_llm(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log_embedding(self, *args: Any, **kwargs: Any) -> None:
        pass

    def trace_llm_call(self, *args: Any, **kwargs: Any) -> None:
        pass

    def trace_embedding_call(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log_event(self, *args: Any, **kwargs: Any) -> None:
        pass

    def trace_page_ingestion(self, *args: Any, **kwargs: Any) -> None:
        pass

    def trace_page_filtered(self, *args: Any, **kwargs: Any) -> None:
        pass


class _NullSdk:
    def flush(self) -> None:
        pass


_langfuse_singleton: Optional[LangfuseClient] = None


def get_langfuse() -> LangfuseClient:
    global _langfuse_singleton
    if _langfuse_singleton is None:
        _langfuse_singleton = LangfuseClient()
    return _langfuse_singleton


def get_langfuse_client() -> LangfuseClient:
    return get_langfuse()


def init_langfuse(trace_name: str = "SemRAG_pipeline") -> LangfuseClient:
    lf = get_langfuse_client()
    lf.start_trace(trace_name)
    return lf
