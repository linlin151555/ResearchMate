import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from langchain.messages import AIMessage
from langchain.tools import tool

from researchmate.cli import _chat
from researchmate.evidence import Evidence
from researchmate.reports import publish_report, render_markdown, report_version
from researchmate.sessions import open_session_store
from researchmate.workflow import build_workflow, decide_report, pending_report, run_workflow


class ReportApprovalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.db = root / "state.sqlite3"
        self.reports_dir = root / "reports"
        self.evidence = Evidence("pdf_demo", "pdf", "demo.pdf", "Synthetic source", page=3)
        self.model = Mock()
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            "", tool_calls=[{"name": "search_pdf", "args": {"query": "demo"}, "id": "plan"}],
        )
        self.draft = {
            "title": "Demo report",
            "summary": "Evidence summary [pdf_demo]",
            "sections": [{"heading": "Findings", "body": "A finding [pdf_demo]"}],
        }
        self.model.invoke.return_value = AIMessage(json.dumps(self.draft))

        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Return evidence from a test document."""
            return self.evidence.content, {"evidence": [asdict(self.evidence)]}

        self.tools = [search_pdf]

    def graph(self, saver):
        return build_workflow(self.model, self.tools, checkpointer=saver, reports_dir=self.reports_dir)

    def preview(self, thread_id="report"):
        with open_session_store(self.db, thread_id) as saver:
            graph = self.graph(saver)
            run_workflow(graph, "Research theme", thread_id=thread_id, report=True)
            return pending_report(graph, thread_id)

    def test_reopen_then_approve_exact_preview_only_once(self):
        report = self.preview()
        self.assertFalse(self.reports_dir.exists())
        self.model.reset_mock()
        with open_session_store(self.db, "report") as saver:
            graph = self.graph(saver)
            self.assertEqual(report, pending_report(graph, "report"))
            with self.assertRaisesRegex(ValueError, "ID"):
                decide_report(graph, "report", "wrong", approved=True)
            with self.assertRaisesRegex(ValueError, "没有待审批"):
                decide_report(graph, "other", report["report_id"], approved=True)
            with self.assertRaisesRegex(ValueError, "/approve"):
                run_workflow(graph, None, thread_id="report")
            decide_report(graph, "report", report["report_id"], approved=True)
            with self.assertRaisesRegex(ValueError, "没有待审批"):
                decide_report(graph, "report", report["report_id"], approved=True)
        self.model.invoke.assert_not_called()
        path, = self.reports_dir.glob("*.md")
        self.assertEqual(render_markdown(report).encode("utf-8"), path.read_bytes())
        self.assertIn("demo.pdf · 第 3 页", path.read_text(encoding="utf-8"))

    def test_cli_reopens_preview_and_rejects_without_writing(self):
        report = self.preview()
        with open_session_store(self.db, "report") as saver:
            graph = self.graph(saver)
            with (
                patch("builtins.input", side_effect=[f"/reject {report['report_id']}", "/exit"]),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(0, _chat(graph, "report"))
            self.assertIn("待审批报告", output.getvalue())
            self.assertIn("已拒绝报告", output.getvalue())
            self.assertIsNone(pending_report(graph, "report"))
        self.assertFalse(self.reports_dir.exists())

    def test_unknown_citation_never_reaches_approval(self):
        self.draft["summary"] = "Verified [pdf_demo] and invented [web_fake]."
        self.model.invoke.return_value = AIMessage(json.dumps(self.draft))
        with open_session_store(self.db, "report") as saver:
            graph = self.graph(saver)
            answer, _, unknown = run_workflow(graph, "Research theme", thread_id="report", report=True)
            self.assertIn("无法提交审批", answer)
            self.assertEqual(["web_fake"], unknown)
            self.assertIsNone(pending_report(graph, "report"))
        self.assertFalse(self.reports_dir.exists())

    def test_save_recovery_does_not_duplicate_or_overwrite(self):
        report = self.preview()

        def publish_then_interrupt(*args):
            publish_report(*args)
            raise RuntimeError("interrupted after publishing")

        with open_session_store(self.db, "report") as saver:
            with patch("researchmate.workflow.publish_report", side_effect=publish_then_interrupt):
                with self.assertRaisesRegex(RuntimeError, "after publishing"):
                    decide_report(self.graph(saver), "report", report["report_id"], approved=True)
        path, = self.reports_dir.glob("*.md")
        with open_session_store(self.db, "report") as saver:
            answer, _, _ = run_workflow(self.graph(saver), None, thread_id="report")
        self.assertIn("报告已保存", answer)
        self.assertEqual([path], list(self.reports_dir.iterdir()))
        approval = {"report_id": report["report_id"], "version": report_version(report), "approved": True}
        with self.assertRaisesRegex(ValueError, "未授权"):
            publish_report(self.reports_dir, {**report, "title": "Changed"}, approval)
        path.write_text("Existing content", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "同名报告"):
            publish_report(self.reports_dir, report, approval)
        self.assertEqual("Existing content", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
