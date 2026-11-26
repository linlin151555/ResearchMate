import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Evidence:
    source_id: str
    kind: Literal["pdf", "web"]
    title: str
    content: str
    page: int | None = None
    url: str | None = None


CITATION_PATTERN = re.compile(r"\[((?:pdf|web)_[A-Za-z0-9_-]+)\]")


def validate_citations(
    answer: str,
    evidence: list[Evidence],
) -> tuple[list[Evidence], list[str]]:
    by_id: dict[str, Evidence] = {}
    for item in evidence:
        by_id.setdefault(item.source_id, item)

    cited: list[Evidence] = []
    unknown: list[str] = []
    citation_ids = CITATION_PATTERN.findall(answer)

    for source_id in dict.fromkeys(citation_ids):
        if source_id in by_id:
            cited.append(by_id[source_id])
        else:
            unknown.append(source_id)

    return cited, unknown


def mark_unknown_citations(answer: str, unknown: list[str]) -> str:
    if not unknown:
        return answer
    unknown_ids = set(unknown)
    return CITATION_PATTERN.sub(
        lambda match: "（引用未核实）" if match[1] in unknown_ids else match[0],
        answer,
    )


if __name__ == "__main__":
    pdf = Evidence(
        source_id="pdf_demo_p3_c1",
        kind="pdf",
        title="Agent_Intro.pdf",
        content="ReAct 通过交替进行推理和行动来完成任务。",
        page=3,
    )

    answer = "ReAct 交替进行推理和行动 [pdf_demo_p3_c1]。重复引用 [pdf_demo_p3_c1]，以及未知编号 [web_fake]。"

    cited, unknown = validate_citations(answer, [pdf])

    print(cited)  # 输出: [Evidence(source_id='pdf_demo_p3_c1', kind='pdf', title='Agent_Intro.pdf', content='ReAct 通过交替进行推理和行动来完成任务。', page=3, url=None)]
    print(unknown)  # 输出: ['web_fake']

    assert cited == [pdf]
    assert unknown == ["web_fake"]
    assert validate_citations("你好。", [pdf]) == ([], [])
    assert validate_citations("[pdf_demo_p3_c1]", []) == ([], ["pdf_demo_p3_c1"])
