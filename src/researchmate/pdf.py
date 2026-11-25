from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass(frozen=True)
class PdfChunk:
    document_id: str
    title: str
    page: int
    chunk_index: int
    text: str

    @property
    def source_id(self) -> str:
        return f"pdf_{self.document_id}_p{self.page}_c{self.chunk_index}"


def load_pdf_chunks(path: Path) -> list[PdfChunk]:
    if path.suffix.lower() != ".pdf" or not path.is_file():
        raise ValueError(f"找不到可导入的 PDF 文件：{path}")

    data = path.read_bytes()
    document_id = sha256(data).hexdigest()
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError(f"请先解密 PDF：{path.name}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=120,
        chunk_overlap=24,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        for index, chunk in enumerate(splitter.split_text(text), start=1):
            chunks.append(PdfChunk(document_id, path.name, page_number, index, chunk))

    if not chunks:
        raise ValueError(f"{path.name} 没有可提取的文字。扫描件请先做 OCR。")
    return chunks
