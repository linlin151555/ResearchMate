from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Lock

import chromadb
from chromadb.api.models.Collection import Collection
from fastembed import TextEmbedding
from langchain.tools import tool

from .config import PROJECT_ROOT, Settings
from .evidence import Evidence
from .pdf import PdfChunk, load_pdf_chunks


_chroma_init_lock = Lock()


def _embedding_model(settings: Settings) -> TextEmbedding:
    return TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=str(PROJECT_ROOT / "data" / "models"),
    )


def _open_collection(settings: Settings) -> Collection:
    model_id = sha256(settings.embedding_model.encode("utf-8")).hexdigest()[:16]
    # Parallel Agent tools must wait until Chroma has initialized its shared client state.
    with _chroma_init_lock:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=f"researchmate_pdfs_{model_id}",
        embedding_function=None,
    )


def ingest_pdf(path: Path, settings: Settings) -> tuple[int, int]:
    chunks = load_pdf_chunks(path)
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


def search_documents(query: str, settings: Settings, top_k: int = 5) -> list[PdfChunk]:
    query = query.strip()
    if not query:
        raise ValueError("请输入要检索的问题。")
    if top_k < 1:
        raise ValueError("--top-k 至少为 1。")

    collection = _open_collection(settings)
    count = collection.count()
    if not count:
        return []

    vector = next(_embedding_model(settings).embed([query])).tolist()
    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas"],
    )
    return [
        PdfChunk(**metadata, text=text)
        for text, metadata in zip(result["documents"][0], result["metadatas"][0], strict=True)
    ]


def make_pdf_tool(settings: Settings):
    @tool(response_format="content_and_artifact")
    def search_pdf(query: str) -> tuple[str, dict]:
        """在用户已导入的本地 PDF 中查找原文片段和页码。"""
        chunks = search_documents(query, settings, top_k=5)

        evidence = [
            Evidence(
                source_id=chunk.source_id,
                kind="pdf",
                title=chunk.title,
                content=chunk.text,
                page=chunk.page,
            )
            for chunk in chunks
        ]

        if not evidence:
            return "本轮本地检索没有返回片段。", {"evidence": []}

        content = "\n\n".join(
            f"[{item.source_id}]\n"
            f"来源：{item.title}，第 {item.page} 页\n"
            f"摘录：{item.content}"
            for item in evidence
        )
        artifact = {"evidence": [asdict(item) for item in evidence]}
        return content, artifact

    return search_pdf
