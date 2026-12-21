import re
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .config import Settings
from .pdf import load_pdf_chunks
from .retrieval import delete_document_vectors, document_chunk_count, document_lock, index_pdf_chunks


MAX_PDF_BYTES = 25 * 1024 * 1024
DOCUMENT_ID = re.compile(r"[0-9a-f]{64}")


def _stored_pdf(directory: Path) -> Path | None:
    return next((path for path in sorted(directory.glob("*.pdf")) if path.is_file() and not path.is_symlink()), None)


def list_uploads(settings: Settings) -> list[dict]:
    documents = []
    for directory in sorted(settings.uploads_dir.glob("*")):
        if not DOCUMENT_ID.fullmatch(directory.name) or not directory.is_dir() or directory.is_symlink():
            continue
        if path := _stored_pdf(directory):
            documents.append({
                "id": directory.name, "title": path.name,
                "indexed_chunks": document_chunk_count(directory.name, settings),
            })
    return documents


def store_upload(filename: str, content: bytes, settings: Settings) -> dict:
    name = PureWindowsPath(filename).name
    if not name.lower().endswith(".pdf") or not content:
        raise ValueError("请选择有效的 PDF 文件。")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name[:-4]).strip(" .")[:100] or "文档"
    name = f"{stem}.pdf"
    if PureWindowsPath(name).is_reserved():
        name = "_" + name
    if len(content) > MAX_PDF_BYTES:
        raise ValueError("PDF 文件最大为 25 MB。")
    document_id = sha256(content).hexdigest()
    directory = settings.uploads_dir / document_id
    with document_lock(document_id, settings):
        if directory.is_symlink():
            raise ValueError("上传目录无效。")
        path = _stored_pdf(directory)
        if path is None:
            settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=settings.uploads_dir) as temporary:
                staged = Path(temporary) / name
                staged.write_bytes(content)
                chunks = load_pdf_chunks(staged, chunking_strategy=settings.pdf_chunking_strategy)
                directory.mkdir(exist_ok=True)
                path = directory / name
                staged.replace(path)
        else:
            chunks = load_pdf_chunks(path, chunking_strategy=settings.pdf_chunking_strategy)
        added, existing = index_pdf_chunks(chunks, settings)
    return {"id": document_id, "title": path.name, "added_chunks": added, "indexed_chunks": added + existing}


def delete_upload(document_id: str, settings: Settings) -> bool:
    if not DOCUMENT_ID.fullmatch(document_id):
        return False
    directory = settings.uploads_dir / document_id
    with document_lock(document_id, settings):
        if directory.is_symlink() or not (path := _stored_pdf(directory)):
            return False
        delete_document_vectors(document_id, settings)
        path.unlink()
        directory.rmdir()
    return True
