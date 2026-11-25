import argparse
import os
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path

from chromadb.errors import ChromaError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pypdf.errors import PdfReadError

from .agent import ask, build_agent
from .config import Settings, load_settings
from .evidence import Evidence
from .retrieval import ingest_pdf, make_pdf_tool, search_pdf_index
from .web_search import make_web_tool


_CLI_ERRORS = (ChromaError, PdfReadError, OSError, ValueError, RuntimeError)
_HISTORY_TURNS = 10


def _build_configured_agent(settings: Settings):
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
    return build_agent(model, tools=[make_pdf_tool(settings), make_web_tool(settings)])


def _run_question(
    agent,
    question: str,
    history: Sequence[HumanMessage | AIMessage] = (),
    *,
    require_pdf: bool = False,
) -> tuple[str, list[Evidence], list[str]]:
    try:
        return ask(agent, question, history, require_pdf=require_pdf)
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
    except (ToolCallLimitExceededError, GraphRecursionError) as error:
        raise RuntimeError("本轮超过工具调用或执行步数上限，请把问题拆成更小的范围。") from error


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


def _chat(agent) -> int:
    history: deque[HumanMessage | AIMessage] = deque(maxlen=_HISTORY_TURNS * 2)
    print("ResearchMate 对话。输入 /exit 结束。")
    try:
        while True:
            question = input("你> ").strip()
            if question == "/exit":
                break
            if not question:
                continue
            try:
                answer, cited, unknown = _run_question(agent, question, tuple(history))
            except _CLI_ERRORS as error:
                print(f"错误：{error}", file=sys.stderr)
                continue
            _print_answer(answer, cited, unknown)
            history.extend((HumanMessage(content=question), AIMessage(content=answer)))
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchMate 本地 PDF 检索与问答")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="将 PDF 导入本地向量索引")
    ingest.add_argument("pdf", type=Path)
    search = commands.add_parser("search", help="搜索本地索引并显示页码和片段")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5, metavar="N")
    ask_parser = commands.add_parser("ask", help="根据本地 PDF 回答问题并给出引用")
    ask_parser.add_argument("question")
    commands.add_parser("chat", help="开始可连续追问的对话")
    args = parser.parse_args()

    try:
        settings = load_settings()
        if args.command == "ingest":
            added, existing = ingest_pdf(args.pdf, settings)
            print(f"{args.pdf.name}：新增 {added} 个文本块，已存在 {existing} 个。")
            return 0

        if args.command == "search":
            result = search_pdf_index(args.query, settings, args.top_k)
            if not result.chunks:
                print(result.no_hits_message)
            for index, hit in enumerate(result.chunks, start=1):
                print(f"[{index}] {hit.title} · 第 {hit.page} 页\n{hit.text}\n")
            return 0

        agent = _build_configured_agent(settings)
        if args.command == "ask":
            _print_answer(*_run_question(agent, args.question, require_pdf=True))
            return 0
        return _chat(agent)

    except _CLI_ERRORS as error:
        parser.exit(1, f"错误：{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
