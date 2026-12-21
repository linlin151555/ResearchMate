import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from chromadb.errors import ChromaError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from filelock import Timeout
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

from .cli import _build_configured_workflow, _run_question
from .config import load_settings
from .documents import MAX_PDF_BYTES, delete_upload, list_uploads, store_upload
from .reports import render_markdown
from .sessions import open_session_store
from .workflow import _workflow_config, decide_report, pending_report


app = FastAPI(title="ResearchMate", description="本地单用户的研究问答与报告审批 API")


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    question: str | None = Field(default=None, max_length=6000)
    mode: Literal["answer", "report", "resume"] = "answer"


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    report_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    approved: bool


@app.exception_handler(ValueError)
@app.exception_handler(PdfReadError)
def bad_input(_, error):
    return JSONResponse(status_code=400, content={"detail": str(error)})


@app.exception_handler(RuntimeError)
def workflow_error(_, error):
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(OSError)
@app.exception_handler(sqlite3.Error)
@app.exception_handler(ChromaError)
@app.exception_handler(Timeout)
def storage_error(_, error):
    return JSONResponse(status_code=503, content={"detail": "当前无法访问本地存储或索引，请稍后再试。"})


@contextmanager
def _thread(thread_id: str):
    thread_id = thread_id.strip()
    if not thread_id or len(thread_id) > 128:
        raise ValueError("会话 ID 长度应为 1 至 128 个字符。")
    settings = load_settings()
    with open_session_store(settings.session_db, thread_id) as saver:
        yield _build_configured_workflow(settings, checkpointer=saver), thread_id


def _thread_response(workflow, thread_id: str) -> dict:
    snapshot = workflow.get_state(_workflow_config(thread_id))
    state = snapshot.values
    report = pending_report(workflow, thread_id)
    status = "pending_approval" if report else "interrupted" if snapshot.next else "completed" if state else "ready"
    return {
        "thread_id": thread_id, "status": status,
        "messages": [
            {"role": "user" if message.type == "human" else "assistant", "content": message.text}
            for message in state.get("messages", [])
        ],
        "sources": [asdict(item) for item in state.get("cited", [])] if status == "completed" else [],
        "unknown_citations": state.get("unknown", []) if status == "completed" else [],
        "pending_report": {"id": report["report_id"], "markdown": render_markdown(report)} if report else None,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/threads/{thread_id:path}")
def read_thread(thread_id: str):
    with _thread(thread_id) as (workflow, thread_id):
        return _thread_response(workflow, thread_id)


@app.post("/api/chat")
def chat(request: ChatRequest):
    if request.mode != "resume" and not (request.question or "").strip():
        raise ValueError("请输入问题。")
    with _thread(request.thread_id) as (workflow, thread_id):
        snapshot = workflow.get_state(_workflow_config(thread_id))
        if request.mode != "resume" and snapshot.next:
            raise HTTPException(status_code=409, detail="请先处理当前会话中未完成的任务。")
        _run_question(
            workflow, None if request.mode == "resume" else request.question,
            thread_id=thread_id, report=request.mode == "report",
        )
        return _thread_response(workflow, thread_id)


@app.post("/api/approvals")
def approval(request: ApprovalRequest):
    with _thread(request.thread_id) as (workflow, thread_id):
        decide_report(workflow, thread_id, request.report_id, approved=request.approved)
        return _thread_response(workflow, thread_id)


@app.get("/api/documents")
def documents():
    return list_uploads(load_settings())


@app.post("/api/documents", status_code=201)
def upload_document(file: UploadFile = File(...)):
    content = file.file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF 文件最大为 25 MB。")
    return store_upload(file.filename or "", content, load_settings())


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: str):
    if not delete_upload(document_id, load_settings()):
        raise HTTPException(status_code=404, detail="没有找到这份网页上传的 PDF。")


def _report_files() -> list[Path]:
    return sorted(
        (path for path in load_settings().reports_dir.glob("*.md")
         if len(path.stem) == 32 and all(char in "0123456789abcdef" for char in path.stem)
         and path.is_file() and not path.is_symlink()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


@app.get("/api/reports")
def reports():
    return [
        {"id": path.stem, "title": path.read_text(encoding="utf-8").partition("\n")[0].removeprefix("# ").strip() or path.stem}
        for path in _report_files()
    ]


@app.get("/api/reports/{report_id}", response_class=PlainTextResponse)
def read_report(report_id: str):
    for path in _report_files():
        if path.stem == report_id:
            return path.read_text(encoding="utf-8")
    raise HTTPException(status_code=404, detail="没有找到已保存的报告。")
