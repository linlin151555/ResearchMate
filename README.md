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
| `PDF_CHUNKING_STRATEGY` | 默认 `parent-child`。父块最多 800 字符、目标重叠 80，子块最多 200 字符、目标重叠 10。 |
| `PDF_RETRIEVAL_MODE` | 父子索引默认 `hybrid`，用 RRF 融合向量与 BM25 排名。也可设为 `vector` 或 `bm25` 进行对照。 |
| `PDF_RERANK_MODEL` | 可选 Cross-Encoder，例如 `BAAI/bge-reranker-v2-m3-int8`。启用后重排前 5 个父块，Agent 使用前 3 个。 |
| `PDF_MAX_DISTANCE` | PDF 检索距离上限，按默认模型和 Chroma 的平方 L2 距离校准为 `16.0`。值越小，筛选越严格。更换 Embedding 模型后请用自己的资料重新校准。 |
| `SESSION_DB` | `chat` 使用的本地 SQLite 会话库，默认是 `data/sessions/researchmate.sqlite3`。 |
| `REPORTS_DIR` | 已批准的 Markdown 报告目录，默认是 `data/reports/`。 |
| `UPLOADS_DIR` | 网页上传的 PDF 目录，默认是 `data/documents/uploads/`。 |
| `OPENAI_API_KEY` | 预留项。使用 Z.AI 和本地 FastEmbed 时可以留空。 |

## 导入并检索本地 PDF

把有可选中文字的 PDF 放到 `data/documents/`，将下面的文件名换成你的文件名。有空格的路径用引号包住。

```powershell
uv run python -m researchmate.cli ingest ".\data\documents\研究 资料.pdf"
uv run python -m researchmate.cli search "这份资料的主要结论是什么？" --top-k 3
```

`ingest` 显示新增和已存在的向量块数，父子策略下统计的是子块。同一份 PDF 再次导入时会跳过已入库的块。检索先查子块，再按最佳子块的排名去重并返回原始父块，`--top-k` 指返回的父块数。CLI 和 Agent 使用同一套检索逻辑，引用页码从 1 开始。扫描件需先做 OCR。

混合模式下，两路各自按父块去重后再通过 RRF 排序。BM25 使用本地 SQLite FTS5，每次从当前 Chroma 子块建立临时全文索引。Agent 可在生成本地检索词时同时提供英文关键词。直接运行 CLI 搜中文问题时，可用 `--keyword-query "fluid antenna scheduling delay"` 为英文 PDF 指定关键词。

文本向量由 FastEmbed 在本机 CPU 上生成。模型缓存保存在 `data/models/`，缺少模型文件时会在首次使用时下载。Chroma 按向量模型和切块策略使用各自的集合。切换 `EMBEDDING_MODEL` 或 `PDF_CHUNKING_STRATEGY` 后，要为新集合重新导入 PDF。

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

`ask` 禁用网页搜索。在 `chat` 中可以说“只用本地 PDF 回答，不要联网”来禁用当轮的网页搜索。向量检索在本机完成，生成回答时模型会收到本轮检索到的 PDF 摘录。联网工具会把搜索关键词发送给 Tavily。

### 保存与恢复会话

`chat` 启动时会打印会话 ID。输入 `/exit` 或按 `Ctrl+C` 退出后，用同一个 ID 和同一个数据库继续追问。

```powershell
uv run python -m researchmate.cli chat --thread paper-notes
```

首次使用 `paper-notes` 时会开启新会话，再次运行同一条命令会读取已保存的问答。省略 `--thread` 会生成新 ID。SQLite 保存完成的问答和工作流检查点，每次调用模型最多带上最近 10 轮历史。单次 `ask` 适合独立问题。

如果一轮问答在生成期间中断，重新进入同一会话后输入 `/resume`。程序从检查点继续，已经完成并保存的节点可以复用。一个会话 ID 同时由一个 CLI 进程使用。会话 SQLite 文件包含对话和本轮检索证据，默认目录已加入 Git 忽略列表。

### 预览和审批研究报告

在 `chat` 会话中输入 `/report 根据本地 PDF 总结流体天线系统的研究目标`。未指定来源的报告默认检索本地 PDF。也可以明确要求联网，或对比本地 PDF 与官方资料。

引用核验通过后，终端显示 Markdown 预览和报告 ID。此时草稿及审批状态保存在会话数据库中。按终端打印的命令输入 `/approve <报告ID>` 保存，或输入 `/reject <报告ID>` 拒绝。退出后用同一个 `chat --thread <ID>` 打开，可以重新查看预览并审批。

批准后终端会显示文件路径。引用无效或缺少所需来源时，程序会说明核验失败，报告不会进入待审批状态。

### 检索与生成评估

单独用 `researchmate.evaluation` 命令采集 PDF 检索、问答或报告预览，并在补齐人工标注后离线评分。指标定义、案例字段和执行示例见 [Agent 升级开发指南](./doc/Agent升级开发指南.md#检索与生成评估框架)。

父子策略使用 `pdf_unit: "parent"` 的案例，相关性标注使用父块 ID。Recall、Precision、MRR 和 nDCG 都基于去重后的父块排名。旧片段标注可用旧策略复跑。

PDF 直检案例可以填写 `keyword_query`，为 BM25 或混合分支提供固定关键词。对比不同检索模式时，对每种 `PDF_RETRIEVAL_MODE` 分别执行 `capture`，再使用同一批案例评分。

比较 Cross-Encoder 时，用空的 `PDF_RERANK_MODEL` 和开启重排的配置分别采集 `--top-k 5`，使用不同的采集文件，再分别以 `--k 3` 和 `--k 5` 评分。重排只调整同一组候选的顺序，前 5 的 Recall 和 Precision 相同；前 3 的指标用于衡量最相关的证据是否被提前。

### 工作流日志

```powershell
uv run python -m researchmate.cli --log-level INFO chat --thread paper-notes
```

日志写到标准错误，记录节点、耗时、累计工具调用数、证据数和错误类型。会话用简短的固定标记表示，轮次有独立 ID。审批暂停会显示 `waiting_for_approval`。

## Web 研究工作台

在项目根目录开两个 PowerShell 窗口。

窗口一启动 FastAPI：

```powershell
uv sync --locked
uv run uvicorn researchmate.api:app --host 127.0.0.1 --port 8000
```

窗口二启动 Streamlit：

```powershell
uv run streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501
```

打开 [研究工作台](http://127.0.0.1:8501)。左侧可以新建或按 ID 打开会话、上传 PDF 或删除网页上传的文件及其向量。主区域可以提问、查看 PDF 页码和网页链接、生成报告、批准或拒绝保存，以及下载已保存的 Markdown。接口说明见 [Swagger 文档](http://127.0.0.1:8000/docs)。

网页和 CLI 共用 `SESSION_DB`、Chroma 及 `REPORTS_DIR`。可在页面中按会话 ID 接着处理 CLI 留下的报告审批。网页文档列表管理网页上传的 PDF，CLI 已导入的 PDF 也可用于网页问答。索引按文件内容去重，删除网页上传的 PDF 时会清除该内容对应的向量，磁盘上单独保留的原文件仍可重新导入。默认启动方式用于本机单用户。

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
