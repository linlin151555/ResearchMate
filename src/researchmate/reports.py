import json
import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict


class ReportSection(TypedDict):
    heading: str
    body: str


class ReportReference(TypedDict):
    source_id: str
    kind: Literal["pdf", "web"]
    title: str
    page: int | None
    url: str | None


class ReportDraft(TypedDict):
    title: str
    summary: str
    sections: list[ReportSection]


class ResearchReport(ReportDraft):
    report_id: str
    references: list[ReportReference]


class ReportApproval(TypedDict):
    report_id: str
    version: str
    approved: bool


def parse_report_draft(text: str) -> ReportDraft:
    """Read the model's JSON draft and validate the fields used by the renderer."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()

    def field(obj, key: str) -> str:
        value = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"报告草稿缺少有效字段 {key}。")
        return value.strip()

    try:
        draft = json.loads(text)
    except ValueError:
        raise ValueError("报告草稿格式无效，模型需要返回 JSON。") from None
    title = field(draft, "title")
    summary = field(draft, "summary")
    sections = draft.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("报告草稿缺少章节。")
    return {
        "title": title,
        "summary": summary,
        "sections": [{"heading": field(section, "heading"), "body": field(section, "body")} for section in sections],
    }


def report_body(draft: ReportDraft) -> str:
    parts = [f"# {draft['title']}", f"## 摘要\n\n{draft['summary']}"]
    parts.extend(f"## {section['heading']}\n\n{section['body']}" for section in draft["sections"])
    return "\n\n".join(parts)


def render_markdown(report: ResearchReport) -> str:
    references = []
    for source in report["references"]:
        label = f"第 {source['page']} 页" if source["kind"] == "pdf" else source["url"]
        references.append(f"- [{source['source_id']}] {source['title']} · {label}")
    return report_body(report) + "\n\n## 参考来源\n\n" + "\n".join(references) + "\n"


def report_version(report: ResearchReport) -> str:
    return sha256(render_markdown(report).encode("utf-8")).hexdigest()


def publish_report(directory: Path, report: ResearchReport, approval: ReportApproval) -> Path:
    if (
        approval["approved"] is not True
        or approval["report_id"] != report["report_id"]
        or approval["version"] != report_version(report)
    ):
        raise ValueError("审批未授权保存当前报告版本。")
    if not re.fullmatch(r"[0-9a-f]{32}", report["report_id"]):
        raise ValueError("报告 ID 无效。")
    content = render_markdown(report).encode("utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{report['report_id']}.md"
    pending = NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False)
    temporary = Path(pending.name)
    try:
        with pending:
            pending.write(content)
            pending.flush()
            os.fsync(pending.fileno())
        # Publish the complete file without replacing an existing file.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != content:
                raise ValueError("同名报告已经存在且内容不同，无法保存。") from None
    finally:
        temporary.unlink(missing_ok=True)
    return destination
