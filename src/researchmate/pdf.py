import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import PARENT_CHILD_STRATEGY, PDF_CHUNKING_SIZES


_ENGLISH_WORD = re.compile(r"\b[A-Za-z]+\b", re.ASCII)
_CJK_TEXT = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_WRAPPED_LINE_START = re.compile(r"[a-z]")
_ENGLISH_SENTENCE_END = (
    r"(?<!\b[A-Za-z]\.)(?<!\b[Ff]ig\.)(?<!\b[Ee]q\.)(?<!\b[Ee]qs\.)"
    r"(?<!\b[Rr]ef\.)(?<!\b[Ss]ec\.)(?<!\b[Vv]ol\.)(?<!\b[Nn]o\.)"
    r"(?<!\b[Dd]r\.)(?<!\b[Mm]r\.)(?<!\b[Pp]rof\.)"
    r"(?<!\bet al\.)(?<=\.|!|\?)[ \t]+(?=[\"'“‘(]*[A-Z0-9])"
)
_LEGACY_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
_ENGLISH_SEPARATORS = [
    r"\n[ \t]*\n+", _ENGLISH_SENTENCE_END, r"[。！？]", "\n", r"[；;，,]", r"[ \t]+", "",
]
_PARAGRAPH_BREAK = r"\r?\n(?:[^\S\r\n]*\r?\n)+"
_LINE_BREAK = r"\r?\n"
_PERIOD = r"[。．]|\.(?![A-Za-z0-9])"
_PARENT_BOUNDARIES = (re.compile(f"{_PARAGRAPH_BREAK}|{_LINE_BREAK}|{_PERIOD}"),)
_CHILD_BOUNDARIES = tuple(map(re.compile, (
    _PARAGRAPH_BREAK, _LINE_BREAK, _PERIOD, r"[!！]", r"[?？]",
    r"[;；]", r"[,，]", r"[^\S\r\n]+",
)))


@dataclass(frozen=True)
class PdfChunk:
    document_id: str
    title: str
    page: int
    chunk_index: int
    text: str
    chunking_strategy: str = "legacy"
    start_offset: int = 0
    parent: "PdfChunk | None" = None

    @property
    def source_id(self) -> str:
        if self.parent is not None:
            return f"{self.parent.source_id}_s{self.chunk_index}"
        prefix = "pdf" if self.chunking_strategy == "legacy" else f"pdf_{self.chunking_strategy}"
        return f"{prefix}_{self.document_id}_p{self.page}_c{self.chunk_index}"


def _join_english_wrapped_lines(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    if not lines:
        return text
    normalized = [lines[0]]
    for previous, current in zip(lines, lines[1:]):
        if (
            len(_ENGLISH_WORD.findall(previous)) >= 5
            and not _CJK_TEXT.search(previous)
            and not _CJK_TEXT.search(current)
            and not previous.endswith((".", "!", "?", ":", ";"))
            and _WRAPPED_LINE_START.match(current)
        ):
            if previous.endswith("\u00ad"):
                normalized[-1] = normalized[-1][:-1] + current
            else:
                normalized[-1] += ("" if previous.endswith("-") else " ") + current
        else:
            normalized.append(current)
    return "\n".join(normalized)


def _inside_english_word(text: str, position: int) -> bool:
    return 0 < position < len(text) and all(
        char.isascii() and (char.isalnum() or char in "_-'")
        for char in text[position - 1:position + 1]
    )


def _bounded_spans(
    text: str, limit: int, overlap: int, boundaries: tuple[re.Pattern, ...], *, protect_words: bool = False,
) -> Iterator[tuple[int, int]]:
    points = [[match.end() for match in pattern.finditer(text)] for pattern in boundaries]
    start = previous_end = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            candidates = []
            for positions in points:
                index = bisect_right(positions, end) - 1
                if index >= 0 and positions[index] > max(start, previous_end):
                    candidates.append(positions[index])
            if candidates:
                end = max(candidates) if protect_words and _inside_english_word(text, end) else candidates[0]
        segment = text[start:end]
        if clean := segment.strip():
            left = start + len(segment) - len(segment.lstrip())
            yield left, left + len(clean)
        if end == len(text):
            break
        previous_end = end
        start = max(start + 1, end - overlap)
        if protect_words:
            while start < end and _inside_english_word(text, start):
                start += 1


def _parent_child_chunks(text: str, document_id: str, title: str, page: int) -> Iterator[PdfChunk]:
    child_limit, child_overlap = PDF_CHUNKING_SIZES[PARENT_CHILD_STRATEGY]
    for parent_index, (start, end) in enumerate(_bounded_spans(text, 800, 80, _PARENT_BOUNDARIES), start=1):
        parent = PdfChunk(document_id, title, page, parent_index, text[start:end], PARENT_CHILD_STRATEGY, start)
        spans = _bounded_spans(parent.text, child_limit, child_overlap, _CHILD_BOUNDARIES, protect_words=True)
        for child_index, (left, right) in enumerate(spans, start=1):
            yield PdfChunk(
                document_id, title, page, child_index, parent.text[left:right], PARENT_CHILD_STRATEGY,
                start_offset=left, parent=parent,
            )


def load_pdf_chunks(path: Path, *, chunking_strategy: str = PARENT_CHILD_STRATEGY) -> list[PdfChunk]:
    if path.suffix.lower() != ".pdf" or not path.is_file():
        raise ValueError(f"找不到可导入的 PDF 文件：{path}")

    data = path.read_bytes()
    document_id = sha256(data).hexdigest()
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError(f"请先解密 PDF：{path.name}")

    chunk_size, chunk_overlap = PDF_CHUNKING_SIZES[chunking_strategy]
    legacy_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_LEGACY_SEPARATORS,
    )
    english_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_ENGLISH_SEPARATORS,
        is_separator_regex=True,
        keep_separator="end",
    )
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if chunking_strategy == PARENT_CHILD_STRATEGY:
            chunks.extend(_parent_child_chunks(text, document_id, path.name, page_number))
            continue
        splitter = legacy_splitter
        if chunking_strategy != "legacy" and len(_ENGLISH_WORD.findall(text)) > len(_CJK_TEXT.findall(text)):
            text = _join_english_wrapped_lines(text)
            splitter = english_splitter
        for index, chunk in enumerate(splitter.split_text(text), start=1):
            chunks.append(PdfChunk(document_id, path.name, page_number, index, chunk, chunking_strategy))

    if not chunks:
        raise ValueError(f"{path.name} 没有可提取的文字。扫描件请先做 OCR。")
    return chunks
