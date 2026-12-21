from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from researchmate.pdf import load_pdf_chunks


class PdfChunkingTests(TestCase):
    def _chunks(self, *pages, strategy="english-prose"):
        reader = SimpleNamespace(
            is_encrypted=False,
            pages=[SimpleNamespace(extract_text=Mock(return_value=text)) for text in pages],
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(b"test pdf")
            with patch("researchmate.pdf.PdfReader", return_value=reader):
                return load_pdf_chunks(path, chunking_strategy=strategy)

    def test_english_wraps_sentences_and_paragraphs(self):
        text = (
            "Introduction\nThe authors compare several methods for semantic\n"
            "retrieval. Fig. 2 shows the mean is 3.14. "
            "A separate sentence is deliberately longer so that the splitter must choose a boundary.\n\n"
            "Methods\nThis stays in a separate paragraph."
        )
        chunks = self._chunks(text, "This remains on the second page.")
        self.assertEqual(
            ["Introduction\nThe authors compare several methods for semantic retrieval. Fig. 2 shows the mean is 3.14.",
             "A separate sentence is deliberately longer so that the splitter must choose a boundary.",
             "Methods\nThis stays in a separate paragraph.",
             "This remains on the second page."],
            [chunk.text for chunk in chunks],
        )
        self.assertEqual([(1, 1), (1, 2), (1, 3), (2, 1)], [(chunk.page, chunk.chunk_index) for chunk in chunks])
        self.assertTrue(all(len(chunk.text) <= 120 for chunk in chunks))
        self.assertNotEqual(self._chunks(text, strategy="legacy")[0].source_id, chunks[0].source_id)

    def test_chinese_page_keeps_legacy_boundaries(self):
        text = "中文资料里有专门的术语和公式 ABC。" * 20 + "\n下一段继续讨论实验结果。"
        legacy = self._chunks(text, strategy="legacy")
        trial = self._chunks(text)
        self.assertEqual([chunk.text for chunk in legacy], [chunk.text for chunk in trial])

    def test_larger_english_chunks_use_240_characters_and_48_overlap(self):
        text = "abcdefghijklmnopqrstuvwxyz" * 16
        chunks = self._chunks(text, strategy="english-prose-240")
        self.assertEqual([text[:240], text[192:]], [chunk.text for chunk in chunks])
        self.assertNotEqual(self._chunks(text)[0].source_id, chunks[0].source_id)

    def test_parent_uses_last_boundary_and_children_stay_inside_it(self):
        text = "甲" * 399 + "。\n" + "乙" * 344 + "." + "丙" * 310
        chunks = self._chunks(text, "Second page.", strategy="parent-child")
        first, second = list(dict.fromkeys(chunk.parent for chunk in chunks if chunk.page == 1))
        self.assertEqual(text[:746], first.text)
        self.assertEqual(666, second.start_offset)
        self.assertEqual(first.text[-80:], second.text[:80])
        self.assertEqual("Second page.", chunks[-1].parent.text)
        for child in chunks:
            self.assertLessEqual(len(child.parent.text), 800)
            self.assertLessEqual(len(child.text), 200)
            self.assertEqual(child.text, child.parent.text[child.start_offset:child.start_offset + len(child.text)])

    def test_child_uses_nearest_boundary_when_limit_splits_a_word(self):
        text = "a" * 99 + ". " + "b" * 87 + " " + "transmission " + "end."
        children = self._chunks(text, strategy="parent-child")
        self.assertEqual(text[:188], children[0].text)
        self.assertTrue(children[1].text.startswith("transmission"))

    def test_child_prefers_blank_line_when_limit_is_a_boundary(self):
        text = "a" * 40 + "\n\n" + "b" * 100 + "。" + "c" * 57 + "。 End."
        children = self._chunks(text, strategy="parent-child")
        self.assertEqual("a" * 40, children[0].text)

    def test_separator_free_text_still_respects_limits_and_overlap(self):
        text = "字" * 920
        children = self._chunks(text, strategy="parent-child")
        parents = list(dict.fromkeys(child.parent for child in children))
        self.assertEqual([800, 200], [len(parent.text) for parent in parents])
        self.assertEqual(720, parents[1].start_offset)
        self.assertEqual([0, 190], [child.start_offset for child in children[:2]])
