import os

from langchain_openai import ChatOpenAI

from researchmate.config import load_settings
from researchmate.agent import ask, build_agent
from researchmate.retrieval import make_pdf_tool

settings = load_settings()  # 先加载项目的 .env

model = ChatOpenAI(
    model=settings.llm_model,
    base_url=os.environ["ZAI_BASE_URL"],
    api_key=os.environ["ZAI_API_KEY"],
    use_responses_api=False,
    timeout=30,
    max_retries=0,
)

agent = build_agent(model, tools=[make_pdf_tool(settings)])

answer, cited, unknown = ask(
    agent,
    "请先查我导入的 PDF，告诉我作者的主要结论，并引用原文来源。",
)

print(answer)

for item in cited:
    print(f"来源：{item.title}，第 {item.page} 页")

if unknown:
    print("未核实的引用编号：", ", ".join(unknown))
