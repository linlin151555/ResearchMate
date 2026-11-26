# ResearchMate

ResearchMate 是一个命令行研究助手。它可以导入本地 PDF、检索公开网页，并用带有页码或网页链接的回答比较两类资料。同一个聊天会话里可以继续追问。

## 安装和配置

需要 Python 3.11 或更新版本与 `uv`。问答需要支持工具调用的模型，当前配置示例使用 Z.AI GLM。

在项目根目录打开 PowerShell，安装锁定的依赖，并在首次运行时创建 `.env`。

```powershell
uv sync --locked
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
New-Item -ItemType Directory -Force -Path .\data\documents | Out-Null
```

在本地 `.env` 填写所需配置。API Key 留在 `.env` 中。

| 配置项 | 用途 |
| --- | --- |
| `LLM_MODEL` | `ask` 和 `chat` 使用的模型，示例为 `glm-5.3`。 |
| `ZAI_BASE_URL` | 与账户套餐匹配的 Z.AI 接口地址，模板填写的是 Coding Plan 地址。 |
| `ZAI_API_KEY` | Z.AI 密钥，启动 `ask` 或 `chat` 时需要。 |
| `TAVILY_API_KEY` | Tavily 密钥，用于联网问答和混合问答。 |
| `EMBEDDING_MODEL` | 本地向量模型，默认是 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`。 |
| `CHROMA_DIR` | 本地向量索引目录，默认是 `data/chroma/`。 |
| `PDF_MAX_DISTANCE` | PDF 检索距离上限，按默认模型和 Chroma 的平方 L2 距离校准为 `16.0`。值越小，筛选越严格。更换 Embedding 模型后请用自己的资料重新校准。 |
| `OPENAI_API_KEY` | 预留项。使用 Z.AI 和本地 FastEmbed 时可以留空。 |

## 导入并检索本地 PDF

把有可选中文字的 PDF 放到 `data/documents/`，将下面的文件名换成你的文件名。有空格的路径用引号包住。

```powershell
uv run python -m researchmate.cli ingest ".\data\documents\研究 资料.pdf"
uv run python -m researchmate.cli search "这份资料的主要结论是什么？" --top-k 3
```

`ingest` 显示新增和已存在的文本块数。同一份 PDF 再次导入时，已入库的文本块会被跳过。`search` 显示通过相关性筛选的文件名、页码和文本片段，并区分“索引为空”和“没有找到相关 PDF 片段”。页码从 1 开始，按 PDF 阅读器里的物理页序计算。扫描件需先做 OCR。

文本向量由 FastEmbed 在本机 CPU 上生成。模型缓存保存在 `data/models/`，缺少模型文件时会在首次使用时下载。Chroma 索引保存在本地，退出程序后仍可复用。更换 `EMBEDDING_MODEL` 后，需要重新导入要用该模型检索的 PDF。

## 本地、联网和混合问答

**本地 PDF 问答**可以用单轮命令 `ask`。它要求回答包含能匹配本轮检索的 PDF 引用。

```powershell
uv run python -m researchmate.cli ask "请根据我导入的 PDF 总结作者的主要结论，并给出 PDF 引用。"
```

**联网和混合问答**使用 `chat`。

```powershell
uv run python -m researchmate.cli chat
```

看到 `你>` 后，可以输入以下任一问题。

- **联网问答**：请联网查阅 Python 官方文档，说明 `Path.rename()` 的相对目标路径以哪个目录为准，并给出网页引用。
- **混合问答**：请先检索本地 PDF，找出这篇论文的研究主题，再用公开的论文标题或研究关键词联网找一篇相似论文。只比较研究目标，分别给出 PDF 和网页引用。每个工具最多调用一次，资料不足就说明缺了什么。

有效引用会出现在正文和末尾的来源列表里。PDF 来源显示文件名和页码，网页来源显示标题和本轮搜索返回的链接。混合问答跑通时，正文会同时出现 `[pdf_...]` 和 `[web_...]`。

问答由 LangGraph 工作流依次处理任务分类、取证、撰写和引用检查。普通问题直接撰写答案。资料类问题最多补查一轮，只补查缺失且可以重试的来源。混合对比如果仍只找到一类出处，会说明缺项并展示可核实的摘录。

`chat` 在内存中保留最近 10 轮问答。输入 `/exit` 或按 `Ctrl+C` 结束当前会话。`ask` 禁用网页搜索。在 `chat` 中可以说“只用本地 PDF 回答，不要联网”来禁用当轮的网页搜索。向量检索在本机完成，生成回答时模型会收到本轮检索到的 PDF 摘录。联网工具会把搜索关键词发送给 Tavily。

## 常见问题

- **索引为空**：先执行 `ingest`，并确认导入和查询使用相同的 `CHROMA_DIR` 和 `EMBEDDING_MODEL`。
- **Z.AI 超时**：模型请求会自动重试，算上首次请求最多尝试 3 次。聊天中一轮失败后仍可继续提问。
- **Tavily 代理连接失败**：经过代理的请求出现代理错误或超时时，程序会仅对 `api.tavily.com` 直连重试一次。终端会显示最终的联网错误。
- **超出工具或执行步数上限**：缩小这一轮的任务范围，例如只比较两篇论文的研究目标。

## 检索边界测试

```powershell
uv run python -m unittest discover -s tests -v
```

测试覆盖普通、PDF、网页和混合四条路径，以及禁网、单边失败、旧引用和检索边界。默认阈值的真实 PDF 标注和测量记录见 [检索校准样例](./tests/pdf_relevance_cases.json)。
