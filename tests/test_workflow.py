import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

from langchain.messages import AIMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from researchmate.agent import ask, build_agent
from researchmate.evidence import Evidence
from researchmate.web_search import make_web_tool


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


if __name__ == "__main__":
    unittest.main()
