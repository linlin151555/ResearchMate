import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain.messages import AIMessage
from langchain.tools import tool

from researchmate.api import app
from researchmate.config import DEFAULT_EMBEDDING_MODEL, Settings
from researchmate.workflow import build_workflow


class WebApiTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        settings = Settings(None, None, DEFAULT_EMBEDDING_MODEL, None, root / "chroma")
        self.settings = replace(
            settings, uploads_dir=root / "uploads", session_db=root / "chat.sqlite3", reports_dir=root / "reports",
        )
        self.model = Mock()
        self.model.bind_tools.return_value.invoke.return_value = AIMessage(
            "", tool_calls=[{"name": "search_pdf", "args": {"query": "example"}, "id": "plan"}],
        )

        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Retrieve local test evidence."""
            return "Sample", {"evidence": [{
                "source_id": "pdf_example", "kind": "pdf", "title": "paper.pdf", "page": 3, "content": "Sample",
            }]}

        self.mock_settings = patch("researchmate.api.load_settings", return_value=self.settings)
        self.mock_workflow = patch(
            "researchmate.api._build_configured_workflow",
            side_effect=lambda settings, checkpointer=None: build_workflow(
                self.model, [search_pdf], checkpointer=checkpointer, reports_dir=settings.reports_dir,
            ),
        )
        self.mock_settings.start()
        self.mock_workflow.start()
        self.addCleanup(self.mock_settings.stop)
        self.addCleanup(self.mock_workflow.stop)
        self.client = self.enterContext(TestClient(app))

    def draft(self, thread_id: str) -> dict:
        self.model.invoke.return_value = AIMessage(json.dumps({
            "title": "Example report", "summary": "Summary [pdf_example]",
            "sections": [{"heading": "Finding", "body": "Finding [pdf_example]"}],
        }))
        response = self.client.post("/api/chat", json={
            "thread_id": thread_id, "question": "Report topic", "mode": "report",
        })
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("pending_approval", response.json()["status"])
        return response.json()["pending_report"]

    def test_chat_reads_session_history_and_pdf_citation(self):
        self.model.invoke.return_value = AIMessage("Found [pdf_example]")
        response = self.client.post("/api/chat", json={"thread_id": "papers", "question": "根据本地 PDF 回答"})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(3, response.json()["sources"][0]["page"])
        self.assertEqual(2, len(self.client.get("/api/threads/papers").json()["messages"]))
        self.assertEqual([], self.client.get("/api/threads/new").json()["messages"])

    def test_approval_validates_session_and_writes_exact_preview(self):
        report = self.draft("keep")
        self.assertFalse(self.settings.reports_dir.exists())
        self.assertEqual(report, self.client.get("/api/threads/keep").json()["pending_report"])
        decision = {"report_id": report["id"], "approved": True}
        self.assertEqual(400, self.client.post("/api/approvals", json={"thread_id": "other", **decision}).status_code)
        response = self.client.post("/api/approvals", json={"thread_id": "keep", **decision})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(report["markdown"], self.client.get(f"/api/reports/{report['id']}").text)
        self.assertEqual("Example report", self.client.get("/api/reports").json()[0]["title"])

    def test_rejection_and_malformed_upload(self):
        report = self.draft("discard")
        decision = {"thread_id": "discard", "report_id": report["id"], "approved": False}
        self.assertEqual(200, self.client.post("/api/approvals", json=decision).status_code)
        self.assertEqual([], self.client.get("/api/reports").json())
        response = self.client.post("/api/documents", files={"file": ("bad.pdf", b"broken", "application/pdf")})
        self.assertEqual(400, response.status_code)
        self.assertEqual([], self.client.get("/api/documents").json())
