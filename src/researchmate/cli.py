import argparse
import logging
import os
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

from chromadb.errors import ChromaError
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pypdf.errors import PdfReadError

from .config import Settings, load_settings
from .evidence import Evidence
from .reports import ResearchReport, render_markdown
from .retrieval import ingest_pdf, make_pdf_tool, search_pdf_index
from .sessions import open_session_store
from .web_search import make_web_tool
from .workflow import build_workflow, decide_report, has_pending_turn, pending_report, run_workflow


_CLI_ERRORS = (ChromaError, PdfReadError, OSError, ValueError, RuntimeError, sqlite3.Error)


def _build_configured_workflow(settings: Settings, *, checkpointer=None):
    base_url = os.getenv("ZAI_BASE_URL", "").strip()
    api_key = os.getenv("ZAI_API_KEY", "").strip()
    if not settings.llm_model or not base_url or not api_key:
        raise ValueError("请在 .env 中设置 LLM_MODEL、ZAI_BASE_URL 和 ZAI_API_KEY。")

    model = ChatOpenAI(
        model=settings.llm_model,
        base_url=base_url,
        api_key=api_key,
        use_responses_api=False,
        timeout=30,
        max_retries=2,
    )
    return build_workflow(
        model, tools=[make_pdf_tool(settings), make_web_tool(settings)],
        checkpointer=checkpointer, reports_dir=settings.reports_dir,
    )


def _run_question(
    workflow,
    question: str | None,
    *,
    require_pdf: bool = False,
    thread_id: str | None = None,
    report: bool = False,
) -> tuple[str, list[Evidence], list[str]]:
    try:
        return run_workflow(workflow, question, require_pdf=require_pdf, thread_id=thread_id, report=report)
    except APITimeoutError as error:
        raise RuntimeError("Z.AI 请求在自动重试后仍然超时，请稍后再试。") from error
    except APIConnectionError as error:
        raise RuntimeError("自动重试后仍无法连接 Z.AI，请检查网络和当前终端的代理设置。") from error
    except APIStatusError as error:
        if error.status_code == 429:
            raise RuntimeError("Z.AI 返回 HTTP 429，请检查调用频率、套餐额度和 API 地址。") from error
        if error.status_code in (401, 403):
            raise RuntimeError(f"Z.AI 返回 HTTP {error.status_code}，请检查 API Key 和调用权限。") from error
        raise RuntimeError(f"Z.AI 请求失败（HTTP {error.status_code}）。") from error
    except GraphRecursionError as error:
        raise RuntimeError("本轮超过工作流执行步数上限，请把问题拆成更小的范围。") from error


def _print_answer(answer: str, cited: list[Evidence], unknown: list[str]) -> None:
    print(answer)
    if cited:
        print("\n来源")
        for item in cited:
            if item.kind == "web":
                print(f"- {item.title}，{item.url}")
            else:
                print(f"- {item.title}，第 {item.page} 页")
    if unknown:
        print("\n未核实的引用编号：", ", ".join(unknown))


def _print_report_preview(report: ResearchReport) -> None:
    report_id = report["report_id"]
    print(f"待审批报告 {report_id}")
    print(render_markdown(report))
    print(f"输入 /approve {report_id} 保存，或输入 /reject {report_id} 拒绝。")


def _chat(workflow, thread_id: str) -> int:
    print("ResearchMate 对话。输入 /exit 结束。")
    print(f"会话 ID：{thread_id}")
    if report := pending_report(workflow, thread_id):
        _print_report_preview(report)
    elif has_pending_turn(workflow, thread_id):
        print("有未完成的问答，输入 /resume 从检查点继续。")
    try:
        while True:
            question = input("你> ").strip()
            if question == "/exit":
                break
            if not question:
                continue
            try:
                command, *arguments = question.split(maxsplit=1)
                if command in ("/approve", "/reject"):
                    if not arguments:
                        raise ValueError(f"请输入 {command} <报告ID>。")
                    print(decide_report(workflow, thread_id, arguments[0], approved=command == "/approve"))
                    continue
                report_requested = command == "/report"
                if report_requested and not arguments:
                    raise ValueError("请输入 /report <研究主题>。")
                if report_requested:
                    question = arguments[0]
                answer, cited, unknown = _run_question(
                    workflow, None if question == "/resume" else question, thread_id=thread_id,
                    report=report_requested,
                )
            except _CLI_ERRORS as error:
                print(f"错误：{error}", file=sys.stderr)
                continue
            if report := pending_report(workflow, thread_id):
                _print_report_preview(report)
            else:
                _print_answer(answer, cited, unknown)
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchMate 本地 PDF 检索与问答")
    parser.add_argument("--log-level", choices=("INFO", "WARNING"), default="WARNING", help="控制工作流日志")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="将 PDF 导入本地向量索引")
    ingest.add_argument("pdf", type=Path)
    search = commands.add_parser("search", help="搜索本地索引并显示页码和片段")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5, metavar="N")
    search.add_argument("--keyword-query", help="BM25 分支使用的英文关键词")
    ask_parser = commands.add_parser("ask", help="根据本地 PDF 回答问题并给出引用")
    ask_parser.add_argument("question")
    chat_parser = commands.add_parser("chat", help="开始或恢复一段对话")
    chat_parser.add_argument("--thread", metavar="ID", help="复用指定会话 ID")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("researchmate").setLevel(args.log_level)

    try:
        settings = load_settings()
        if args.command == "ingest":
            added, existing = ingest_pdf(args.pdf, settings)
            print(f"{args.pdf.name}：新增 {added} 个文本块，已存在 {existing} 个。")
            return 0

        if args.command == "search":
            result = search_pdf_index(args.query, settings, args.top_k, keyword_query=args.keyword_query)
            if not result.chunks:
                print(result.no_hits_message)
            for index, hit in enumerate(result.chunks, start=1):
                print(f"[{index}] {hit.title} · 第 {hit.page} 页\n{hit.text}\n")
            return 0

        if args.command == "ask":
            workflow = _build_configured_workflow(settings)
            _print_answer(*_run_question(workflow, args.question, require_pdf=True))
            return 0
        thread_id = uuid4().hex if args.thread is None else args.thread.strip()
        if not thread_id:
            raise ValueError("会话 ID 不能为空。")
        with open_session_store(settings.session_db, thread_id) as checkpointer:
            workflow = _build_configured_workflow(settings, checkpointer=checkpointer)
            return _chat(workflow, thread_id)

    except _CLI_ERRORS as error:
        parser.exit(1, f"错误：{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
