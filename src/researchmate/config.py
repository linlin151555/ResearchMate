import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PARENT_CHILD_STRATEGY = "parent-child"
PDF_RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
PDF_CHUNKING_SIZES = {
    "legacy": (120, 24),
    "english-prose": (120, 24),
    "english-prose-240": (240, 48),
    PARENT_CHILD_STRATEGY: (200, 10),
}
DEFAULT_PDF_MAX_DISTANCE = 16.0
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
DEFAULT_UPLOADS_DIR = PROJECT_ROOT / "data" / "documents" / "uploads"


@dataclass(frozen=True)
class Settings:
    llm_model: str | None
    openai_api_key: str | None = field(repr=False)
    embedding_model: str
    tavily_api_key: str | None = field(repr=False)
    chroma_dir: Path
    pdf_max_distance: float = DEFAULT_PDF_MAX_DISTANCE
    session_db: Path = PROJECT_ROOT / "data" / "sessions" / "researchmate.sqlite3"
    reports_dir: Path = DEFAULT_REPORTS_DIR
    uploads_dir: Path = DEFAULT_UPLOADS_DIR
    pdf_chunking_strategy: str = PARENT_CHILD_STRATEGY
    pdf_retrieval_mode: str = "hybrid"
    pdf_rerank_model: str | None = None


def _optional_env(name: str) -> str | None:
    return os.getenv(name, "").strip() or None


def load_settings() -> Settings:
    """Load the project configuration, giving environment variables precedence."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    chroma_dir = Path(_optional_env("CHROMA_DIR") or "data/chroma").expanduser()
    session_db = Path(_optional_env("SESSION_DB") or "data/sessions/researchmate.sqlite3").expanduser()
    reports_dir = Path(_optional_env("REPORTS_DIR") or DEFAULT_REPORTS_DIR).expanduser()
    uploads_dir = Path(_optional_env("UPLOADS_DIR") or DEFAULT_UPLOADS_DIR).expanduser()
    max_distance = _optional_env("PDF_MAX_DISTANCE")
    try:
        pdf_max_distance = float(max_distance) if max_distance is not None else DEFAULT_PDF_MAX_DISTANCE
    except ValueError:
        raise ValueError("PDF_MAX_DISTANCE 必须是有限的非负数。") from None
    if not isfinite(pdf_max_distance) or pdf_max_distance < 0:
        raise ValueError("PDF_MAX_DISTANCE 必须是有限的非负数。")
    pdf_chunking_strategy = _optional_env("PDF_CHUNKING_STRATEGY") or PARENT_CHILD_STRATEGY
    if pdf_chunking_strategy not in PDF_CHUNKING_SIZES:
        choices = "、".join(PDF_CHUNKING_SIZES)
        raise ValueError(f"PDF_CHUNKING_STRATEGY 必须是以下值之一：{choices}。")
    pdf_retrieval_mode = _optional_env("PDF_RETRIEVAL_MODE") or "hybrid"
    if pdf_retrieval_mode not in PDF_RETRIEVAL_MODES:
        raise ValueError("PDF_RETRIEVAL_MODE 必须是 vector、bm25 或 hybrid。")
    if pdf_retrieval_mode == "bm25" and pdf_chunking_strategy != PARENT_CHILD_STRATEGY:
        raise ValueError("BM25 模式需要使用 parent-child 切块策略。")
    pdf_rerank_model = _optional_env("PDF_RERANK_MODEL")
    if pdf_rerank_model and pdf_chunking_strategy != PARENT_CHILD_STRATEGY:
        raise ValueError("PDF 重排需要使用 parent-child 切块策略。")

    return Settings(
        llm_model=_optional_env("LLM_MODEL"),
        openai_api_key=_optional_env("OPENAI_API_KEY"),
        embedding_model=_optional_env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        tavily_api_key=_optional_env("TAVILY_API_KEY"),
        chroma_dir=(PROJECT_ROOT / chroma_dir).resolve(),
        pdf_max_distance=pdf_max_distance,
        session_db=(PROJECT_ROOT / session_db).resolve(),
        reports_dir=(PROJECT_ROOT / reports_dir).resolve(),
        uploads_dir=(PROJECT_ROOT / uploads_dir).resolve(),
        pdf_chunking_strategy=pdf_chunking_strategy,
        pdf_retrieval_mode=pdf_retrieval_mode,
        pdf_rerank_model=pdf_rerank_model,
    )
