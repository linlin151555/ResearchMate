import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_PDF_MAX_DISTANCE = 16.0


@dataclass(frozen=True)
class Settings:
    llm_model: str | None
    openai_api_key: str | None = field(repr=False)
    embedding_model: str
    tavily_api_key: str | None = field(repr=False)
    chroma_dir: Path
    pdf_max_distance: float = DEFAULT_PDF_MAX_DISTANCE


def _optional_env(name: str) -> str | None:
    return os.getenv(name, "").strip() or None


def load_settings() -> Settings:
    """Load the project configuration, giving environment variables precedence."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    chroma_dir = Path(_optional_env("CHROMA_DIR") or "data/chroma").expanduser()
    max_distance = _optional_env("PDF_MAX_DISTANCE")
    try:
        pdf_max_distance = float(max_distance) if max_distance is not None else DEFAULT_PDF_MAX_DISTANCE
    except ValueError:
        raise ValueError("PDF_MAX_DISTANCE 必须是有限的非负数。") from None
    if not isfinite(pdf_max_distance) or pdf_max_distance < 0:
        raise ValueError("PDF_MAX_DISTANCE 必须是有限的非负数。")

    return Settings(
        llm_model=_optional_env("LLM_MODEL"),
        openai_api_key=_optional_env("OPENAI_API_KEY"),
        embedding_model=_optional_env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        tavily_api_key=_optional_env("TAVILY_API_KEY"),
        chroma_dir=(PROJECT_ROOT / chroma_dir).resolve(),
        pdf_max_distance=pdf_max_distance,
    )
