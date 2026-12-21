import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from researchmate.agent import ask, build_agent
from researchmate.cli import main
from researchmate.evidence import Evidence
from researchmate.web_search import make_web_tool
from researchmate.workflow import build_workflow, run_workflow


class ScriptedModel(GenericFakeChatModel):
    tool_offers: list[set[str]]

    def bind_tools(self, tools, **kwargs):
        self.tool_offers.append({tool.name for tool in tools})
        return self


class SearchPermissionsTests(unittest.TestCase):
    def setUp(self):
        self.pdf = Evidence("pdf_test", "pdf", "paper.pdf", "PDF evidence", page=1)
        self.web = Evidence("web_test", "web", "Official page", "Web evidence", url="https://example.com/")

        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Search the test PDF."""
            return "[pdf_test] PDF evidence", {"evidence": [asdict(self.pdf)]}

        self.pdf_tool = search_pdf
        self.web_tool = make_web_tool(SimpleNamespace(tavily_api_key="test-only"))

    def make_agent(self, *tool_names):
        calls = [
            {"name": name, "args": {"query": "test"}, "id": f"call-{index}"}
            for index, name in enumerate(tool_names)
        ]
        answer = " ".join(f"[{'pdf' if name == 'search_pdf' else 'web'}_test]" for name in tool_names)
        model = ScriptedModel(
            messages=iter([AIMessage(content="", tool_calls=calls), AIMessage(content=answer)]),
            tool_offers=[],
        )
        return build_agent(model, [self.pdf_tool, self.web_tool]), model

    @patch("researchmate.web_search.web_search")
    def test_pdf_only_rejects_model_web_call(self, search_web):
        search_web.return_value = [self.web]
        for question, options in (
            ("请查一下官网", {"require_pdf": True}),
            ("只用本地 PDF 回答", {}),
            ("根据本地 PDF 回答，不要联网搜索", {}),
            ("参考这份 PDF，不要使用网页搜索", {}),
            ("根据本地 PDF 回答，别上网", {"require_web": True}),
        ):
            with self.subTest(question=question, options=options):
                agent, model = self.make_agent("search_pdf", "web_search")
                answer, sources, _ = ask(agent, question, **options)
                self.assertEqual([self.pdf], sources)
                self.assertNotIn("[web_test]", answer)
                self.assertTrue(model.tool_offers)
                self.assertTrue(all("web_search" not in names for names in model.tool_offers))
        search_web.assert_not_called()

    @patch("researchmate.web_search.web_search")
    def test_mixed_and_web_routes_still_work(self, search_web):
        search_web.return_value = [self.web]
        mixed, _ = self.make_agent("search_pdf", "web_search")
        self.assertEqual([self.pdf, self.web], ask(mixed, "只用本地 PDF 和官网资料比较")[1])
        online, _ = self.make_agent("web_search")
        self.assertEqual([self.web], ask(online, "请查一下官网")[1])
        self.assertEqual(2, search_web.call_count)

    def test_no_relevant_pdf_status_is_visible_in_answer(self):
        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Return no matching PDF evidence."""
            status = "本地索引中没有找到相关 PDF 片段。"
            return status, {"evidence": [], "status": status}

        model = ScriptedModel(
            messages=iter([
                AIMessage(content="", tool_calls=[
                    {"name": "search_pdf", "args": {"query": "test"}, "id": "pdf"}
                ]),
                AIMessage(content="No reliable evidence"),
            ]),
            tool_offers=[],
        )
        answer, sources, _ = ask(build_agent(model, [search_pdf]), "根据本地 PDF 回答")
        self.assertEqual([], sources)
        self.assertIn("本地索引中没有找到相关 PDF 片段", answer)


class ExplicitWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.pdf = Evidence("pdf_example", "pdf", "example.pdf", "PDF evidence", page=2)
        self.web = Evidence("web_example", "web", "Online guide", "Web evidence", url="https://example.com/")
        self.calls = []
        self.web_results = iter([{"evidence": [asdict(self.web)]}])

        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Retrieve local test evidence."""
            self.calls.append(("pdf", query))
            return self.pdf.content, {"evidence": [asdict(self.pdf)]}

        @tool(response_format="content_and_artifact")
        def web_search(query: str):
            """Retrieve web test evidence."""
            self.calls.append(("web", query))
            return self.web.content, next(self.web_results)

        self.tools = [search_pdf, web_search]

    def plan(self, name, query="topic", *, extra_calls=()):
        calls = [(name, query), *extra_calls]
        return AIMessage(content="", tool_calls=[
            {"name": tool_name, "args": {"query": text}, "id": f"{tool_name}-{i}"}
            for i, (tool_name, text) in enumerate(calls)
        ])

    def workflow(self, *responses, tools=None, checkpointer=None):
        model = ScriptedModel(
            messages=iter(AIMessage(content=r) if isinstance(r, str) else r for r in responses),
            tool_offers=[],
        )
        return build_workflow(model, self.tools if tools is None else tools, checkpointer=checkpointer), model

    def test_general_skips_all_tools(self):
        graph, model = self.workflow("普通回答")
        state = graph.invoke({"question": "什么是向量？"})
        self.assertEqual("general", state["task_type"])
        self.assertEqual("普通回答", state["final_answer"])
        self.assertEqual([], model.tool_offers)
        self.assertEqual([], self.calls)

    def test_pdf_mode_never_dispatches_unlisted_calls(self):
        graph, model = self.workflow(
            self.plan("web_search"), "找到 [pdf_example] [web_stale]",
        )
        answer, sources, unknown = run_workflow(graph, "查一下官网", require_pdf=True)
        self.assertEqual([self.pdf], sources)
        self.assertEqual(["web_stale"], unknown)
        self.assertIn("（引用未核实）", answer)
        self.assertEqual([("pdf", "查一下官网")], self.calls)
        self.assertEqual([{"search_pdf"}], model.tool_offers)

    def test_pdf_planner_keeps_semantic_query_and_english_keywords(self):
        @tool(response_format="content_and_artifact")
        def search_pdf(query: str, keyword_query: str | None = None):
            """Record both local retrieval queries."""
            self.calls.append((query, keyword_query))
            return self.pdf.content, {"evidence": [asdict(self.pdf)]}

        plan = AIMessage(content="", tool_calls=[{
            "name": "search_pdf", "id": "planned-pdf",
            "args": {"query": "流体天线的调度延迟", "keyword_query": "fluid antenna scheduling delay"},
        }])
        graph, model = self.workflow(plan, "根据 [pdf_example] 回答", tools=[search_pdf])
        self.assertEqual([self.pdf], run_workflow(graph, "只根据本地 PDF 回答")[1])
        self.assertEqual([("流体天线的调度延迟", "fluid antenna scheduling delay")], self.calls)
        self.assertEqual([{"search_pdf"}], model.tool_offers)

    def test_online_mode_runs_web_only_once_even_if_model_repeats_call(self):
        graph, model = self.workflow(
            self.plan("web_search", extra_calls=(("web_search", "duplicate"), ("search_pdf", "wrong"))),
            "根据 [web_example] 回答",
        )
        self.assertEqual([self.web], run_workflow(graph, "搜一下官网")[1])
        self.assertEqual([("web", "topic")], self.calls)
        self.assertEqual([{"web_search"}], model.tool_offers)

    def test_mixed_retry_fetches_only_missing_source(self):
        self.web_results = iter([{"evidence": []}, {"evidence": [asdict(self.web)]}])
        graph, _ = self.workflow(
            self.plan("search_pdf", "local topic"), self.plan("web_search", "public topic"),
            "PDF 部分 [pdf_example]", self.plan("web_search", "refined public topic"),
            "两类证据 [pdf_example] [web_example]",
        )
        state = graph.invoke({"question": "对比本地 PDF 和官网资料"})
        self.assertEqual("mixed", state["task_type"])
        self.assertEqual(1, state["retrieval_retries"])
        self.assertEqual([self.pdf, self.web], state["cited"])
        self.assertEqual([], state["missing_sources"])
        self.assertEqual(
            [("pdf", "local topic"), ("web", "public topic"), ("web", "refined public topic")],
            self.calls,
        )

    def test_exhausted_retry_returns_only_verified_partial_evidence(self):
        self.web_results = iter([
            {"evidence": [], "error": "temporary failure"},
            {"evidence": [], "error": "still unavailable"},
        ])
        graph, _ = self.workflow(
            self.plan("search_pdf"), self.plan("web_search"), "部分 [pdf_example]",
            self.plan("web_search", "refined"), "未经支持的比较 [pdf_example]",
        )
        answer, sources, _ = run_workflow(graph, "对比本地 PDF 和官方资料")
        self.assertEqual([self.pdf], sources)
        self.assertIn("still unavailable", answer)
        self.assertIn("PDF evidence", answer)
        self.assertNotIn("未经支持的比较", answer)
        self.assertEqual([("pdf", "topic"), ("web", "topic"), ("web", "refined")], self.calls)

    def test_missing_web_key_reports_error_without_retry(self):
        graph, model = self.workflow(
            self.plan("web_search"),
            tools=[make_web_tool(SimpleNamespace(tavily_api_key=None))],
        )
        answer, sources, _ = run_workflow(graph, "请联网搜索")
        self.assertEqual([], sources)
        self.assertIn("TAVILY_API_KEY", answer)
        self.assertEqual([{"web_search"}], model.tool_offers)

    def test_citation_gap_does_not_repeat_successful_search(self):
        graph, _ = self.workflow(self.plan("search_pdf"), "引用了旧编号 [pdf_old]")
        answer, sources, unknown = run_workflow(graph, "根据本地 PDF 回答")
        self.assertIn("缺少可核实的 PDF 引用", answer)
        self.assertEqual([], sources)
        self.assertEqual(["pdf_old"], unknown)
        self.assertEqual([("pdf", "topic")], self.calls)

    def test_followup_uses_previous_task_with_current_permissions(self):
        graph, model = self.workflow(self.plan("search_pdf"), "找到 [pdf_example]")
        history = [HumanMessage("对比本地 PDF 和官网资料"), AIMessage("上一轮 [web_old]")]
        answer, sources, _ = run_workflow(graph, "它的结论是什么？不要联网", history)
        self.assertEqual([self.pdf], sources)
        self.assertNotIn("web_old", answer)
        self.assertEqual([{"search_pdf"}], model.tool_offers)

    def test_cli_ask_and_chat_use_workflow(self):
        for args, replies, user_inputs, source in (
            (["ask", "主要结论"], [self.plan("search_pdf"), "结论 [pdf_example]"], [], "example.pdf，第 2 页"),
            (["chat"], [self.plan("web_search"), "结论 [web_example]"], ["请联网搜索", "/exit"], "https://example.com/"),
        ):
            with self.subTest(args=args):
                with TemporaryDirectory() as directory:
                    settings = SimpleNamespace(session_db=Path(directory) / "test.sqlite3")
                    with (
                        patch("researchmate.cli.load_settings", return_value=settings),
                        patch("sys.argv", ["researchmate", *args]),
                        patch(
                            "researchmate.cli._build_configured_workflow",
                            side_effect=lambda _, checkpointer=None: self.workflow(*replies, checkpointer=checkpointer)[0],
                        ),
                        patch("builtins.input", side_effect=user_inputs), redirect_stdout(StringIO()) as stdout,
                    ):
                        self.assertEqual(0, main())
                    self.assertIn(source, stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
