"""Flat application configuration using environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "Veridian Retail India AI Support Agent"
    sqlite_path: Path = Path(
        os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "sqlite" / "retail_support.db"))
    )
    chroma_dir: Path = Path(
        os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma"))
    )
    documents_dir: Path = Path(
        os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "data" / "documents"))
    )
    source_register_path: Path = Path(
        os.getenv("SOURCE_REGISTER_PATH", str(BASE_DIR / "data" / "source_register.csv"))
    )
    synthetic_dir: Path = Path(
        os.getenv("SYNTHETIC_DIR", str(BASE_DIR / "data" / "synthetic"))
    )

    # LLM configuration (MOCK_LLM=true default for deterministic offline dev/testing)
    mock_llm: bool = os.getenv("MOCK_LLM", "true").lower() in ("1", "true", "yes")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    enable_cloud_fallback: bool = os.getenv("ENABLE_CLOUD_FALLBACK", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    # Retrieval configuration (default selected after empirical evaluation in Section 7)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")

    # Security / Admin
    admin_api_key: str = os.getenv("ADMIN_API_KEY", "veridian-admin-dev-key")


def get_settings() -> Settings:
    """Return a freshly read Settings instance (reads current env vars)."""
    return Settings(
        sqlite_path=Path(
            os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "sqlite" / "retail_support.db"))
        ),
        chroma_dir=Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma"))),
        documents_dir=Path(os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "data" / "documents"))),
        source_register_path=Path(
            os.getenv("SOURCE_REGISTER_PATH", str(BASE_DIR / "data" / "source_register.csv"))
        ),
        synthetic_dir=Path(os.getenv("SYNTHETIC_DIR", str(BASE_DIR / "data" / "synthetic"))),
        mock_llm=os.getenv("MOCK_LLM", "true").lower() in ("1", "true", "yes"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
        enable_cloud_fallback=os.getenv("ENABLE_CLOUD_FALLBACK", "false").lower()
        in ("1", "true", "yes"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
        admin_api_key=os.getenv("ADMIN_API_KEY", "veridian-admin-dev-key"),
    )
