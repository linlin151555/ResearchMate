import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from langchain.messages import AIMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from researchmate.evidence import Evidence
from researchmate.sessions import open_session_store
from researchmate.workflow import build_workflow, run_workflow


def session_config(thread_id):
    return {"configurable": {"thread_id": thread_id}}


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "sessions" / "test.sqlite3"

    def test_memory_checkpointer_isolates_threads(self):
        model = Mock()
        model.invoke.side_effect = [AIMessage("alpha"), AIMessage("beta")]
        graph = build_workflow(model, [], checkpointer=InMemorySaver())
        run_workflow(graph, "first", thread_id="alpha")
        run_workflow(graph, "second", thread_id="beta")
        for thread, question in (("alpha", "first"), ("beta", "second")):
            messages = graph.get_state(session_config(thread)).values["messages"]
            self.assertEqual([question, thread], [msg.content for msg in messages])

    def test_sqlite_reopen_reuses_history_without_duplicates(self):
        with open_session_store(self.db, "alpha") as saver:
            model = Mock()
            model.invoke.return_value = AIMessage("第一轮回答")
            graph = build_workflow(model, [], checkpointer=saver)
            run_workflow(graph, "第一轮问题", thread_id="alpha")
        with open_session_store(self.db, "alpha") as saver:
            model = Mock()
            model.invoke.return_value = AIMessage("第二轮回答")
            graph = build_workflow(model, [], checkpointer=saver)
            run_workflow(graph, "继续说明", thread_id="alpha")
            self.assertEqual(
                ["第一轮问题", "第一轮回答", "继续说明"],
                [msg.content for msg in model.invoke.call_args.args[0][1:]],
            )
            messages = graph.get_state(session_config("alpha")).values["messages"]
            self.assertEqual(["第一轮问题", "第一轮回答", "继续说明", "第二轮回答"], [msg.content for msg in messages])
            self.assertFalse(graph.get_state(session_config("unknown")).values)

    def test_resume_after_error_preserves_evidence_and_skips_completed_tool(self):
        evidence = Evidence("pdf_demo", "pdf", "demo.pdf", "Synthetic excerpt", page=1)
        calls = Mock()

        @tool(response_format="content_and_artifact")
        def search_pdf(query: str):
            """Return synthetic local evidence."""
            calls(query)
            return evidence.content, {"evidence": [asdict(evidence)]}

        with open_session_store(self.db, "resume") as saver:
            model = Mock()
            model.bind_tools.return_value.invoke.return_value = AIMessage(
                "", tool_calls=[{"name": "search_pdf", "args": {"query": "demo"}, "id": "pdf"}],
            )
            model.invoke.side_effect = RuntimeError("generation interrupted")
            graph = build_workflow(model, [search_pdf], checkpointer=saver)
            with self.assertRaisesRegex(RuntimeError, "generation interrupted"):
                run_workflow(graph, "根据本地 PDF 回答", thread_id="resume")
        with open_session_store(self.db, "resume") as saver:
            model = Mock()
            model.invoke.return_value = AIMessage("完成 [pdf_demo]")
            graph = build_workflow(model, [search_pdf], checkpointer=saver)
            pending = graph.get_state(session_config("resume"))
            self.assertEqual(("generate_answer",), pending.next)
            self.assertEqual([evidence], pending.values["evidence"])
            with self.assertRaisesRegex(ValueError, "/resume"):
                run_workflow(graph, "new question", thread_id="resume")
            answer, cited, _ = run_workflow(graph, None, thread_id="resume")
            self.assertEqual("完成 [pdf_demo]", answer)
            self.assertEqual([evidence], cited)
            calls.assert_called_once_with("demo")
            state = graph.get_state(session_config("resume"))
            self.assertFalse(state.next)
            self.assertEqual(["根据本地 PDF 回答", answer], [msg.content for msg in state.values["messages"]])
            with self.assertRaisesRegex(ValueError, "没有可继续"):
                run_workflow(graph, None, thread_id="resume")

    def test_model_receives_ten_turns_while_sqlite_keeps_history(self):
        with open_session_store(self.db, "history") as saver:
            model = Mock()
            model.invoke.return_value = AIMessage("answer")
            graph = build_workflow(model, [], checkpointer=saver)
            for i in range(12):
                run_workflow(graph, f"question {i}", thread_id="history")
            received = model.invoke.call_args.args[0]
            self.assertEqual(22, len(received))  # system, ten previous pairs, current question
            self.assertEqual("question 1", received[1].content)
            self.assertEqual("question 11", received[-1].content)
            self.assertEqual(24, len(graph.get_state(session_config("history")).values["messages"]))

    def test_same_thread_cannot_be_opened_twice(self):
        with open_session_store(self.db, "same"):
            with self.assertRaisesRegex(RuntimeError, "另一个终端"):
                with open_session_store(self.db, "same"):
                    self.fail("The same thread was opened twice.")
            with open_session_store(self.db, "other"):
                pass
        with open_session_store(self.db, "same"):
            pass


if __name__ == "__main__":
    unittest.main()
