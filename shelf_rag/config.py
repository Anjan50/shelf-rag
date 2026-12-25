"""Settings shared by indexing and querying."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    index_path: Path = field(
        default_factory=lambda: Path(os.environ.get("SHELF_INDEX", ".shelf/index.json"))
    )
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_words: int = 180
    chunk_overlap: int = 30
    top_k: int = 6
    # Read at call time from ANTHROPIC_API_KEY; never stored by this project.
    answer_model: str = field(
        default_factory=lambda: os.environ.get("SHELF_ANSWER_MODEL", "claude-sonnet-5-6")
    )
