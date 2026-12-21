from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.api.models.Collection import Collection
from fastembed import TextEmbedding
from filelock import FileLock
from langchain.tools import tool

from .config import PROJECT_ROOT, Settings
from .evidence import Evidence
from .pdf import PdfChunk, load_pdf_chunks


_chroma_init_lock = Lock()


@dataclass(frozen=True)
class PdfSearchResult:
    chunks: list[PdfChunk]
    index_empty: bool = False

    @property
    def no_hits_message(self) -> str:
        if self.index_empty:
            return "当前模型的索引为空，请先用 ingest 导入 PDF。"
        return "本地索引中没有找到相关 PDF 片段。"


def _embedding_model(settings: Settings) -> TextEmbedding:
    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=str(PROJECT_ROOT / "data" / "models"),
    )


def _persistent_client(settings: Settings):
    # Parallel Agent tools must wait until Chroma has initialized its shared client state.
    with _chroma_init_lock:
        return chromadb.PersistentClient(path=str(settings.chroma_dir))


def _open_collection(settings: Settings) -> Collection:
    model_id = sha256(settings.embedding_model.encode("utf-8")).hexdigest()[:16]
    return _persistent_client(settings).get_or_create_collection(
        name=f"researchmate_pdfs_{model_id}",
        embedding_function=None,
    )


def ingest_pdf(path: Path, settings: Settings) -> tuple[int, int]:
    chunks = load_pdf_chunks(path)
    with document_lock(chunks[0].document_id, settings):
        return index_pdf_chunks(chunks, settings)


def document_lock(document_id: str, settings: Settings) -> FileLock:
    lock_dir = settings.chroma_dir / ".document-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(lock_dir / f"{document_id}.lock", timeout=30)


def index_pdf_chunks(chunks: list[PdfChunk], settings: Settings) -> tuple[int, int]:
    collection = _open_collection(settings)
    model = None
    added = 0
    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        existing = set(collection.get(ids=[chunk.source_id for chunk in batch], include=[])["ids"])
        missing = [chunk for chunk in batch if chunk.source_id not in existing]
        if not missing:
            continue

        if model is None:
            model = _embedding_model(settings)
        texts = [chunk.text for chunk in missing]
        vectors = [vector.tolist() for vector in model.embed(texts, batch_size=16)]
        collection.upsert(
            ids=[chunk.source_id for chunk in missing],
            embeddings=vectors,
            documents=texts,
            metadatas=[
                {
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in missing
            ],
        )
        added += len(missing)
    return added, len(chunks) - added


def delete_document_vectors(document_id: str, settings: Settings) -> None:
    client = _persistent_client(settings)
    for collection in client.list_collections():
        if collection.name.startswith("researchmate_pdfs_"):
            collection.delete(where={"document_id": document_id})


def document_chunk_count(document_id: str, settings: Settings) -> int:
    return len(_open_collection(settings).get(where={"document_id": document_id}, include=[])["ids"])


def search_documents(query: str, settings: Settings, top_k: int = 5) -> list[PdfChunk]:
    return search_pdf_index(query, settings, top_k).chunks


def search_pdf_index(query: str, settings: Settings, top_k: int = 5) -> PdfSearchResult:
    query = query.strip()
    if not query:
        raise ValueError("请输入要检索的问题。")
    if top_k < 1:
        raise ValueError("--top-k 至少为 1。")

    collection = _open_collection(settings)
    count = collection.count()
    if not count:
        return PdfSearchResult([], index_empty=True)

    vector = next(_embedding_model(settings).embed([query])).tolist()
    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    chunks = [
        PdfChunk(**metadata, text=text)
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        )
        if distance <= settings.pdf_max_distance
    ]
    return PdfSearchResult(chunks)


def make_pdf_tool(settings: Settings):
    @tool(response_format="content_and_artifact")
    def search_pdf(query: str) -> tuple[str, dict]:
        """在用户已导入的本地 PDF 中查找原文片段和页码。"""
        result = search_pdf_index(query, settings, top_k=5)
        if not result.chunks:
            return result.no_hits_message, {
                "evidence": [], "status": result.no_hits_message, "retryable": not result.index_empty,
            }

        evidence = [
            Evidence(
                source_id=chunk.source_id,
                kind="pdf",
                title=chunk.title,
                content=chunk.text,
                page=chunk.page,
            )
            for chunk in result.chunks
        ]

        content = "\n\n".join(
            f"[{item.source_id}]\n"
            f"来源：{item.title}，第 {item.page} 页\n"
            f"摘录：{item.content}"
            for item in evidence
        )
        artifact = {"evidence": [asdict(item) for item in evidence]}
        return content, artifact

    return search_pdf
