"""Environment-based configuration with safe offline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    index_path: Path = Path("data/sentinel_index.json")
    docs_dir: Path = Path("sample_data")
    chunk_size: int = 600
    chunk_overlap: int = 120
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MiB
    default_top_k: int = 5
    rrf_k: int = 60
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.getenv("SENTINEL_HOST", "127.0.0.1"),
            port=int(os.getenv("SENTINEL_PORT", "8000")),
            index_path=Path(os.getenv("SENTINEL_INDEX_PATH", "data/sentinel_index.json")),
            docs_dir=Path(os.getenv("SENTINEL_DOCS_DIR", "sample_data")),
            chunk_size=max(100, int(os.getenv("SENTINEL_CHUNK_SIZE", "600"))),
            chunk_overlap=max(0, int(os.getenv("SENTINEL_CHUNK_OVERLAP", "120"))),
            max_upload_bytes=max(1024, int(os.getenv("SENTINEL_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))),
            default_top_k=max(1, min(50, int(os.getenv("SENTINEL_DEFAULT_TOP_K", "5")))),
            rrf_k=max(1, int(os.getenv("SENTINEL_RRF_K", "60"))),
            llm_api_base=os.getenv("SENTINEL_LLM_API_BASE", "").strip(),
            llm_api_key=os.getenv("SENTINEL_LLM_API_KEY", "").strip(),
            llm_model=os.getenv("SENTINEL_LLM_MODEL", "gpt-4o-mini").strip(),
        )
