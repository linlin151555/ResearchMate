import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class Settings:
    llm_model: str | None
    openai_api_key: str | None = field(repr=False)
    embedding_model: str
    tavily_api_key: str | None = field(repr=False)
    chroma_dir: Path


def _optional_env(name: str) -> str | None:
    return os.getenv(name, "").strip() or None


def load_settings() -> Settings:
    """Load the project configuration, giving environment variables precedence."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    chroma_dir = Path(_optional_env("CHROMA_DIR") or "data/chroma").expanduser()

    return Settings(
        llm_model=_optional_env("LLM_MODEL"),
        openai_api_key=_optional_env("OPENAI_API_KEY"),
        embedding_model=_optional_env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        tavily_api_key=_optional_env("TAVILY_API_KEY"),
        chroma_dir=(PROJECT_ROOT / chroma_dir).resolve(),
    )
