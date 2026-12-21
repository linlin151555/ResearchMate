"""Capture retrieval or answer traces, then score them against explicit judgments."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import fmean
from uuid import uuid4


SOURCE_KINDS = ("pdf", "web")


def retrieval_scores(ranking: list[str], grades: dict[str, int], k: int) -> dict[str, float | None]:
    if k < 1:
        raise ValueError("K 必须大于 0。")
    if any(type(grade) is not int or not 0 <= grade <= 3 for grade in grades.values()):
        raise ValueError("相关性等级必须为 0 到 3 的整数。")
    all_grades = [grades.get(source_id, 0) for source_id in dict.fromkeys(ranking)]
    ranked_grades = all_grades[:k]
    positive = sum(grade > 0 for grade in grades.values())
    hits = sum(grade > 0 for grade in ranked_grades)
    first_hit = next((rank for rank, grade in enumerate(all_grades, start=1) if grade > 0), None)

    def dcg(values: list[int]) -> float:
        return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(values, start=1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return {
        f"recall@{k}": hits / positive if positive else None,
        f"precision@{k}": hits / k,
        "rr": 1 / first_hit if first_hit else 0.0,
        f"ndcg@{k}": dcg(ranked_grades) / ideal if ideal else None,
    }


def _ratio(verdicts: list[bool]) -> float | None:
    if not isinstance(verdicts, list) or any(type(value) is not bool for value in verdicts):
        raise ValueError("逐项判断必须是布尔值数组。")
    return sum(verdicts) / len(verdicts) if verdicts else None


def generation_scores(case: dict, trace: dict) -> dict[str, float | None]:
    scores = dict.fromkeys(("faithfulness", "answer_relevancy", "context_relevancy", "context_recall"))
    judgments = case.get("generation")
    if judgments is None:
        return scores
    if not isinstance(judgments, dict):
        raise ValueError("generation 必须是标注对象。")
    if judgments.get("trace_id") != trace_id(trace):
        raise ValueError(f"{case['id']} 的生成标注与当前采集结果不匹配。")

    if "claims" in judgments:
        if trace["answer"] is None:
            raise ValueError("忠实度需要生成答案。")
        claims = judgments["claims"]
        if not isinstance(claims, list) or any(
            not isinstance(claim, dict) or not isinstance(claim.get("text"), str) or not claim["text"].strip()
            for claim in claims
        ):
            raise ValueError("忠实度标注须逐条提供事实陈述 text 和布尔值 supported。")
        scores["faithfulness"] = _ratio([claim.get("supported") for claim in claims])
    if "answer_relevancy" in judgments:
        relevance = judgments["answer_relevancy"]
        if trace["answer"] is None or type(relevance) not in (int, float) or not 0 <= relevance <= 1:
            raise ValueError("答案相关性需要生成答案，分值须在 0 到 1 之间。")
        scores["answer_relevancy"] = float(relevance)
    if "context_usefulness" in judgments:
        usefulness = judgments["context_usefulness"]
        ids = {context["source_id"] for context in trace["contexts"]}
        if not isinstance(usefulness, dict) or set(usefulness) != ids:
            raise ValueError("上下文相关性需要为每条已采集证据标注是否有用。")
        scores["context_relevancy"] = _ratio(list(usefulness.values()))
    if "fact_coverage" in judgments:
        facts = case.get("reference_facts", [])
        coverage = judgments["fact_coverage"]
        if not isinstance(facts, list) or not isinstance(coverage, list) or len(coverage) != len(facts):
            raise ValueError("上下文召回的判断须与 reference_facts 一一对应。")
        scores["context_recall"] = _ratio(coverage)
    return scores


def trace_id(trace: dict) -> str:
    content = {name: trace[name] for name in ("id", "question", "mode", "answer", "contexts")}
    serialized = json.dumps(content, ensure_ascii=False, sort_keys=True)
    return sha256(serialized.encode("utf-8")).hexdigest()


def _case_keywords(case: dict) -> str:
    keywords = case.get("keyword_query")
    if keywords is None:
        return ""
    if not isinstance(keywords, str) or not keywords.strip():
        raise ValueError(f"{case['id']} 的 keyword_query 必须是非空字符串。")
    return keywords.strip()


def capture(cases: list[dict], mode: str, *, top_k: int) -> list[dict]:
    if top_k < 1:
        raise ValueError("--top-k 必须大于 0。")
    if mode not in ("pdf-retrieval", "answer", "report"):
        raise ValueError("未知采集模式。")
    if not cases:
        return []
    from .config import PARENT_CHILD_STRATEGY, load_settings

    settings = load_settings()
    if mode == "pdf-retrieval":
        from .retrieval import search_documents
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        from .cli import _build_configured_workflow
        from .sessions import checkpoint_serializer
        from .workflow import WORKFLOW_STEP_LIMIT

        saver = InMemorySaver(serde=checkpoint_serializer()) if mode == "report" else None
        workflow = _build_configured_workflow(settings, checkpointer=saver)

    traces = []
    for case in cases:
        question = case["question"]
        answer = None
        errors = {}
        report_ready = None
        task_type = None
        citations = None
        if mode == "pdf-retrieval":
            keywords = _case_keywords(case)
            search_args = {"keyword_query": keywords} if keywords else {}
            contexts = [
                {"source_id": chunk.source_id, "kind": "pdf", "content": chunk.text,
                 "title": chunk.title, "page": chunk.page, "url": None}
                for chunk in search_documents(question, settings, top_k=top_k, **search_args)
            ]
        else:
            inputs = {"question": question}
            config = {"recursion_limit": WORKFLOW_STEP_LIMIT}
            if mode == "report":
                inputs["report_id"] = uuid4().hex
                config["configurable"] = {"thread_id": uuid4().hex}
            state = workflow.invoke(inputs, config=config)
            contexts = [asdict(item) for item in state["evidence"]]
            answer = state["final_answer"]
            errors = state["tool_errors"]
            task_type = state["task_type"]
            citations = {"valid": len(state["cited"]), "unknown": len(state["unknown"])}
            if mode == "report":
                report_ready = state.get("report") is not None
        trace = {
            "id": case["id"], "question": question, "mode": mode,
            "contexts": contexts, "answer": answer, "tool_errors": errors, "report_ready": report_ready,
            "retrieval_depth": top_k if mode == "pdf-retrieval" else None,
            "task_type": task_type, "citations": citations,
        }
        if settings.pdf_chunking_strategy == PARENT_CHILD_STRATEGY:
            trace["pdf_unit"] = "parent"
            if mode == "pdf-retrieval":
                trace["pdf_retrieval_mode"] = settings.pdf_retrieval_mode
                if settings.pdf_rerank_model:
                    trace["pdf_rerank_model"] = settings.pdf_rerank_model
                if keywords and settings.pdf_retrieval_mode != "vector":
                    trace["keyword_query"] = keywords
        trace["trace_id"] = trace_id(trace)
        traces.append(trace)
    return traces


def _aggregate(rows: list[dict]) -> dict:
    names = dict.fromkeys(name for row in rows for name in row)
    result = {}
    for name in names:
        values = [row[name] for row in rows if row.get(name) is not None]
        result["mrr" if name == "rr" else name] = {
            "mean": fmean(values) if values else None, "count": len(values),
        }
    return result


def _workflow_scores(case: dict, trace: dict) -> dict[str, float | None]:
    route = trace.get("task_type")
    expected = case.get("expected_task_type")
    if expected is not None and expected not in ("general", "pdf", "web", "mixed"):
        raise ValueError("expected_task_type 必须为 general、pdf、web 或 mixed。")
    citations = trace.get("citations")
    total = citations["valid"] + citations["unknown"] if citations is not None else 0
    return {
        "route_accuracy": float(route == expected) if route is not None and expected is not None else None,
        "citation_validity": citations["valid"] / total if total else None,
    }


def score(cases: list[dict], traces: list[dict], k: int) -> dict:
    if k < 1:
        raise ValueError("K 必须大于 0。")
    by_id = {trace["id"]: trace for trace in traces}
    if set(by_id) != {case["id"] for case in cases}:
        raise ValueError("采集文件与案例文件的案例 ID 不一致。")
    results = []
    for case in cases:
        trace = by_id[case["id"]]
        if trace["question"] != case["question"]:
            raise ValueError(f"{case['id']} 的问题已修改，请重新采集。")
        if trace.get("pdf_retrieval_mode") in ("bm25", "hybrid") and _case_keywords(case) != trace.get("keyword_query", ""):
            raise ValueError(f"{case['id']} 的 keyword_query 已修改，请重新采集。")
        depth = trace.get("retrieval_depth")
        if trace["mode"] == "pdf-retrieval" and depth is not None and k > depth:
            raise ValueError(f"{case['id']} 的评分 K={k} 超过采集深度 {depth}，请降低 K 或重新采集。")
        relevance = case.get("relevance", {})
        if not isinstance(relevance, dict):
            raise ValueError("relevance 必须是按来源组织的标注对象。")
        if "pdf" in relevance and case.get("pdf_unit", "chunk") != trace.get("pdf_unit", "chunk"):
            raise ValueError(f"{case['id']} 的 PDF 标注与采集结果使用了不同的评估单位。")
        rankings = {}
        for kind, grades in relevance.items():
            if kind not in SOURCE_KINDS or not isinstance(grades, dict):
                raise ValueError("relevance 的来源必须是 pdf 或 web，并提供证据 ID 的等级字典。")
            if trace["mode"] == "pdf-retrieval" and kind != "pdf":
                raise ValueError("PDF 直检采集只用于 PDF 排名评估。")
            ranking = [context["source_id"] for context in trace["contexts"] if context["kind"] == kind]
            rankings[kind] = retrieval_scores(ranking, grades, k)
        results.append({
            "id": case["id"], "retrieval": rankings, "generation": generation_scores(case, trace),
            "workflow": _workflow_scores(case, trace), "tool_errors": trace.get("tool_errors", {}),
        })
    return {
        "k": k,
        "cases": results,
        "retrieval": {
            kind: _aggregate([row["retrieval"][kind] for row in results if kind in row["retrieval"]])
            for kind in SOURCE_KINDS
        },
        "generation": _aggregate([row["generation"] for row in results]),
        "workflow": _aggregate([row["workflow"] for row in results]),
    }


def _read_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip()
        or not isinstance(row.get("question"), str) or not row["question"].strip()
        for row in rows
    ):
        raise ValueError("评估文件应为 JSON 数组，每条记录须有非空的 id 和 question。")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("评估文件的案例 ID 必须唯一。")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchMate 检索与生成评估")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("capture", help="采集排序结果、证据与答案")
    collect.add_argument("cases", type=Path)
    collect.add_argument("output", type=Path)
    collect.add_argument("--mode", choices=("pdf-retrieval", "answer", "report"), default="pdf-retrieval")
    collect.add_argument("--top-k", type=int, default=5, help="PDF 直检采集深度")
    evaluate = commands.add_parser("score", help="根据人工标注离线评分")
    evaluate.add_argument("cases", type=Path)
    evaluate.add_argument("traces", type=Path)
    evaluate.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    try:
        cases = _read_rows(args.cases)
        if args.command == "capture":
            if args.output.exists():
                raise ValueError("采集输出文件已存在，请指定新的输出路径。")
            traces = capture(cases, args.mode, top_k=args.top_k)
            with args.output.open("x", encoding="utf-8") as output:
                json.dump(traces, output, ensure_ascii=False, indent=2)
            print(f"已采集 {len(traces)} 条记录，保存到 {args.output}")
        else:
            print(json.dumps(score(cases, _read_rows(args.traces), args.k), ensure_ascii=False, indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"评估失败：{error}\n")


if __name__ == "__main__":
    main()
