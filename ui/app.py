import os
from urllib.parse import quote, urlsplit
from uuid import uuid4

import requests
import streamlit as st


API_URL = os.getenv("RESEARCHMATE_API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(RuntimeError):
    pass


def api(method: str, path: str, **kwargs):
    try:
        with requests.Session() as session:
            if urlsplit(API_URL).hostname in {"localhost", "127.0.0.1", "::1"}:
                session.trust_env = False
            response = session.request(method, API_URL + path, timeout=(4, 180), **kwargs)
    except requests.RequestException as error:
        raise ApiError("无法连接 ResearchMate API。请核对后端地址和启动状态。") from error
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        raise ApiError(detail if isinstance(detail, str) else f"后端请求失败（HTTP {response.status_code}）。")
    if response.status_code == 204:
        return None
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    return response.text


def show_pdf_library():
    st.markdown("### PDF 知识库")
    uploaded = st.file_uploader("选择一份 PDF（最多 25 MB）", type="pdf", max_upload_size=25)
    if st.button("导入索引", disabled=uploaded is None, width="stretch"):
        with st.spinner("正在切分 PDF 并写入索引…"):
            document = api("POST", "/api/documents", files={
                "file": (uploaded.name, uploaded.getvalue(), "application/pdf"),
            })
        st.success(f"{document['title']} · 新增 {document['added_chunks']} 个片段")
    documents = api("GET", "/api/documents")
    if not documents:
        st.caption("此处显示通过网页上传的 PDF。")
        return
    by_id = {document["id"]: document for document in documents}
    selected = st.selectbox("已上传的 PDF", list(by_id), format_func=lambda value: by_id[value]["title"])
    st.caption(f"当前向量模型已索引 {by_id[selected]['indexed_chunks']} 个片段")
    if st.button("删除所选 PDF 和索引", width="stretch"):
        api("DELETE", f"/api/documents/{selected}")
        st.session_state.notice = f"已删除 {by_id[selected]['title']}"
        st.rerun()


def show_sources(thread: dict):
    if not thread["sources"] and not thread["unknown_citations"]:
        return
    with st.expander("当前回答的参考来源", expanded=True):
        for source in thread["sources"]:
            st.text(f"{source['title']} · 第 {source['page']} 页" if source["kind"] == "pdf" else source["title"])
            if source["kind"] == "web" and urlsplit(source.get("url") or "").scheme in {"http", "https"}:
                st.link_button("打开网页", source["url"])
            st.caption(source["content"])
        if thread["unknown_citations"]:
            st.warning("未核实的引用编号：" + "、".join(thread["unknown_citations"]))


def show_conversation(thread_id: str):
    thread = api("GET", f"/api/threads/{quote(thread_id, safe='')}")
    for message in thread["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    show_sources(thread)

    if report := thread["pending_report"]:
        st.subheader("待审批报告")
        st.markdown(report["markdown"])
        approve, reject = st.columns(2)
        accepted = approve.button("批准并保存", type="primary", width="stretch")
        rejected = reject.button("拒绝保存", width="stretch")
        if accepted or rejected:
            api("POST", "/api/approvals", json={
                "thread_id": thread_id, "report_id": report["id"], "approved": accepted,
            })
            st.rerun()
        return

    if thread["status"] == "interrupted":
        st.warning("当前会话有未完成的任务。")
        if st.button("从检查点继续", type="primary"):
            with st.spinner("正在恢复工作流…"):
                api("POST", "/api/chat", json={"thread_id": thread_id, "mode": "resume"})
            st.rerun()
        return

    if not thread["messages"]:
        st.info("可以问本地论文、查阅公开网页，或比较两类资料。")
    choice = st.radio("任务", ("问答", "生成研究报告"), horizontal=True, label_visibility="collapsed")
    if question := st.chat_input("输入问题或报告主题…"):
        with st.spinner("正在处理当前问题…"):
            api("POST", "/api/chat", json={
                "thread_id": thread_id, "question": question,
                "mode": "answer" if choice == "问答" else "report",
            })
        st.rerun()


def show_reports():
    reports = api("GET", "/api/reports")
    if not reports:
        st.info("批准保存后的报告会出现在这里。")
        return
    titles = {report["id"]: report["title"] for report in reports}
    report_id = st.selectbox("报告", list(titles), format_func=titles.__getitem__)
    content = api("GET", f"/api/reports/{report_id}")
    st.download_button("下载 Markdown", content, file_name=f"{report_id}.md", mime="text/markdown")
    st.markdown(content)


st.set_page_config(page_title="ResearchMate · 研究工作台", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1050px; padding-top: 3.5rem; padding-bottom: 4rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.22); }
    [data-testid="stChatMessage"] { border-radius: .9rem; margin-bottom: .4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("ResearchMate")
st.caption("本地研究工作台")
if message := st.session_state.pop("notice", None):
    st.success(message)
if "thread" not in st.query_params:
    st.query_params["thread"] = uuid4().hex
thread_id = st.query_params["thread"]

with st.sidebar:
    st.markdown("### 会话")
    with st.form("open-thread"):
        requested = st.text_input("会话 ID", value=thread_id, key=f"thread-{thread_id}", max_chars=128)
        if st.form_submit_button("打开会话", width="stretch") and requested.strip():
            st.query_params["thread"] = requested.strip()
            st.rerun()
    if st.button("新建会话", width="stretch"):
        st.query_params["thread"] = uuid4().hex
        st.rerun()
    st.divider()
    try:
        show_pdf_library()
    except ApiError as error:
        st.error(str(error))

conversation, reports = st.tabs(("研究对话", "已保存报告"))
with conversation:
    try:
        show_conversation(thread_id)
    except ApiError as error:
        st.error(str(error))
        if st.button("重新读取会话"):
            st.rerun()
with reports:
    try:
        show_reports()
    except ApiError as error:
        st.error(str(error))
