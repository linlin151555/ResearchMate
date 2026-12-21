import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from math import hypot, isfinite
from pathlib import Path
from threading import Lock
from unicodedata import normalize

import chromadb
from chromadb.api.models.Collection import Collection
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from filelock import FileLock
from langchain.tools import tool

from .config import PARENT_CHILD_STRATEGY, PROJECT_ROOT, Settings
from .evidence import Evidence
from .pdf import PdfChunk, load_pdf_chunks


_chroma_init_lock = Lock()
_MULTILINGUAL_E5_LARGE = "intfloat/multilingual-e5-large"
_RRF_CONSTANT = 60
_HYBRID_CANDIDATES = 30
PDF_RERANK_CANDIDATE_DEPTH = 5
_PDF_RERANK_ANSWER_DEPTH = 3
_KEYWORD = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u3400-\u9fff]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can could do does for from how in is it local of on only or pdf pdfs "
    "should than that the their then there these they this to use used was were what when where which who why with would"
    .split()
)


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


def _query_vector(query: str, settings: Settings) -> list[float]:
    if settings.embedding_model == _MULTILINGUAL_E5_LARGE:
        query = f"query: {query}"
    vector = next(_embedding_model(settings).embed([query])).tolist()
    return _embedding_values(vector, settings)


def _embedding_values(vector: list[float], settings: Settings) -> list[float]:
    if settings.embedding_model == _MULTILINGUAL_E5_LARGE:
        # FastEmbed's E5 backend mean-pools token vectors without applying E5's L2 normalization.
        norm = hypot(*vector)
        if not norm:
            raise ValueError("E5 返回了零向量。")
        return [value / norm for value in vector]
    return vector


def _persistent_client(settings: Settings):
    # Parallel Agent tools must wait until Chroma has initialized its shared client state.
    with _chroma_init_lock:
        return chromadb.PersistentClient(path=str(settings.chroma_dir))


def _open_collection(settings: Settings) -> Collection:
    model_id = sha256(settings.embedding_model.encode("utf-8")).hexdigest()[:16]
    if settings.embedding_model == _MULTILINGUAL_E5_LARGE:
        model_id += "_l2v1"
    strategy = settings.pdf_chunking_strategy
    suffix = "" if strategy == "legacy" else f"_{strategy}"
    return _persistent_client(settings).get_or_create_collection(
        name=f"researchmate_pdfs_{model_id}{suffix}",
        embedding_function=None,
    )


def ingest_pdf(path: Path, settings: Settings) -> tuple[int, int]:
    chunks = load_pdf_chunks(path, chunking_strategy=settings.pdf_chunking_strategy)
    with document_lock(chunks[0].document_id, settings):
        return index_pdf_chunks(chunks, settings)


def document_lock(document_id: str, settings: Settings) -> FileLock:
    lock_dir = settings.chroma_dir / ".document-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(lock_dir / f"{document_id}.lock", timeout=30)


def index_pdf_chunks(chunks: list[PdfChunk], settings: Settings) -> tuple[int, int]:
    if any(chunk.chunking_strategy != settings.pdf_chunking_strategy for chunk in chunks):
        raise ValueError("待写入的 PDF 切分策略与当前索引不一致。")
    if settings.pdf_chunking_strategy == PARENT_CHILD_STRATEGY and any(chunk.parent is None for chunk in chunks):
        raise ValueError("父子索引需要带有父块的子块。")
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
        inputs = [f"passage: {text}" for text in texts] if settings.embedding_model == _MULTILINGUAL_E5_LARGE else texts
        vectors = [_embedding_values(vector.tolist(), settings) for vector in model.embed(inputs, batch_size=16)]
        collection.upsert(
            ids=[chunk.source_id for chunk in missing],
            embeddings=vectors,
            documents=texts,
            metadatas=[_chunk_metadata(chunk) for chunk in missing],
        )
        added += len(missing)
    return added, len(chunks) - added


def _chunk_metadata(chunk: PdfChunk) -> dict:
    metadata = {
        "document_id": chunk.document_id, "title": chunk.title, "page": chunk.page, "chunk_index": chunk.chunk_index,
    }
    if chunk.chunking_strategy != "legacy":
        metadata["chunking_strategy"] = chunk.chunking_strategy
    if parent := chunk.parent:
        metadata.update(parent_index=parent.chunk_index, parent_text=parent.text, parent_start=parent.start_offset)
    return metadata


def delete_document_vectors(document_id: str, settings: Settings) -> None:
    client = _persistent_client(settings)
    for collection in client.list_collections():
        if collection.name.startswith("researchmate_pdfs_"):
            collection.delete(where={"document_id": document_id})


def document_chunk_count(document_id: str, settings: Settings) -> int:
    return len(_open_collection(settings).get(where={"document_id": document_id}, include=[])["ids"])


def search_documents(
    query: str, settings: Settings, top_k: int = 5, *, keyword_query: str | None = None,
) -> list[PdfChunk]:
    return search_pdf_index(query, settings, top_k, keyword_query=keyword_query).chunks


def search_pdf_index(
    query: str, settings: Settings, top_k: int = 5, *, keyword_query: str | None = None,
) -> PdfSearchResult:
    query = query.strip()
    if not query:
        raise ValueError("请输入要检索的问题。")
    if top_k < 1:
        raise ValueError("--top-k 至少为 1。")
    if settings.pdf_rerank_model and top_k > PDF_RERANK_CANDIDATE_DEPTH:
        raise ValueError("PDF 重排的 --top-k 最多为 5。")

    collection = _open_collection(settings)
    count = collection.count()
    if not count:
        return PdfSearchResult([], index_empty=True)

    if settings.pdf_chunking_strategy == PARENT_CHILD_STRATEGY:
        depth = PDF_RERANK_CANDIDATE_DEPTH if settings.pdf_rerank_model else top_k
        parents = _retrieve_parents(collection, query, keyword_query, settings, count, depth)
        if settings.pdf_rerank_model and len(parents) > 1:
            parents = _rerank_parents(query, parents, settings.pdf_rerank_model)
        return PdfSearchResult(parents[:top_k])
    vector = _query_vector(query, settings)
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


@lru_cache(maxsize=1)
def _cross_encoder(model_name: str) -> TextCrossEncoder:
    return TextCrossEncoder(model_name, cache_dir=str(PROJECT_ROOT / "data" / "models"))


def _rerank_parents(query: str, parents: list[PdfChunk], model_name: str) -> list[PdfChunk]:
    scores = list(_cross_encoder(model_name).rerank(query, [parent.text for parent in parents]))
    if len(scores) != len(parents) or not all(isfinite(value) for value in scores):
        raise ValueError("Cross-Encoder 返回的评分无效。")
    ranked = sorted(zip(scores, parents, strict=True), key=lambda item: item[0], reverse=True)
    return [parent for _, parent in ranked]


def _retrieve_parents(
    collection: Collection, query: str, keyword_query: str | None, settings: Settings, count: int, top_k: int,
) -> list[PdfChunk]:
    mode = settings.pdf_retrieval_mode
    if mode == "bm25":
        return _bm25_parent_chunks(collection, keyword_query or query, top_k)
    depth = max(top_k, _HYBRID_CANDIDATES) if mode == "hybrid" else top_k
    vector = _query_vector(query, settings)
    dense = _search_parent_chunks(collection, vector, count, depth, settings.pdf_max_distance)
    if mode == "vector":
        return dense
    lexical = _bm25_parent_chunks(collection, keyword_query or query, depth)
    return _rrf(dense, lexical)[:top_k]


def _parent_from_metadata(metadata: dict) -> PdfChunk:
    return PdfChunk(
        metadata["document_id"], metadata["title"], metadata["page"], metadata["parent_index"],
        metadata["parent_text"], PARENT_CHILD_STRATEGY, start_offset=metadata["parent_start"],
    )


def _bm25_parent_chunks(collection: Collection, query: str, top_k: int) -> list[PdfChunk]:
    terms = dict.fromkeys(_KEYWORD.findall(normalize("NFKC", query).casefold()))
    match = " OR ".join(f'"{term}"' for term in terms if term not in _STOPWORDS and not term.isdecimal())
    if not match:
        return []

    # Derive the text index from the current Chroma snapshot so uploads and removals need no second write.
    rows = collection.get(include=["documents", "metadatas"])
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE children USING fts5(content, tokenize='porter unicode61')")
        db.executemany(
            "INSERT INTO children(rowid, content) VALUES (?, ?)",
            ((index, normalize("NFKC", text)) for index, text in enumerate(rows["documents"], start=1)),
        )
        ranked = db.execute(
            "SELECT rowid FROM children WHERE children MATCH ? ORDER BY bm25(children), rowid", (match,),
        )
        parents = {}
        for (rowid,) in ranked:
            parent = _parent_from_metadata(rows["metadatas"][rowid - 1])
            parents.setdefault(parent.source_id, parent)
            if len(parents) == top_k:
                break
    return list(parents.values())


def _rrf(*rankings: list[PdfChunk]) -> list[PdfChunk]:
    scores = {}
    parents = {}
    for ranking in rankings:
        seen = set()
        for parent in ranking:
            source_id = parent.source_id
            if source_id in seen:
                continue
            seen.add(source_id)
            parents.setdefault(source_id, parent)
            scores[source_id] = scores.get(source_id, 0.0) + 1 / (_RRF_CONSTANT + len(seen))
    return [parents[source_id] for source_id in sorted(scores, key=lambda source_id: (-scores[source_id], source_id))]


def _search_parent_chunks(
    collection: Collection, vector: list[float], count: int, top_k: int, max_distance: float,
) -> list[PdfChunk]:
    # Child hits arrive in distance order. The first hit for each parent sets its rank.
    depth = min(count, top_k * 2)
    while True:
        result = collection.query(query_embeddings=[vector], n_results=depth, include=["metadatas", "distances"])
        parents = {}
        for metadata, distance in zip(result["metadatas"][0], result["distances"][0], strict=True):
            if distance > max_distance:
                return list(parents.values())
            parent = _parent_from_metadata(metadata)
            parents.setdefault(parent.source_id, parent)
            if len(parents) == top_k:
                return list(parents.values())
        if depth == count:
            return list(parents.values())
        depth = min(count, depth * 2)


def make_pdf_tool(settings: Settings):
    @tool(response_format="content_and_artifact")
    def search_pdf(query: str, keyword_query: str | None = None) -> tuple[str, dict]:
        """检索本地 PDF。query 用于语义检索，keyword_query 可填写英文技术关键词。"""
        depth = _PDF_RERANK_ANSWER_DEPTH if settings.pdf_rerank_model else PDF_RERANK_CANDIDATE_DEPTH
        result = search_pdf_index(query, settings, top_k=depth, keyword_query=keyword_query)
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
