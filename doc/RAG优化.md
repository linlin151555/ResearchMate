# ResearchMate RAG 优化记录

## V1.0.0 · 当前基线

这是 RAG 的评估基线版本。记录的是当前工作区代码和项目本地索引的实际配置。后续可以逐项修改策略，并用这份记录比较检索和生成结果。

### 1. 文档导入与切片

| 环节 | V1.0.0 策略 |
| --- | --- |
| 资料入口 | CLI 从指定路径导入 PDF，Web API 上传入口也使用同一套切片和向量索引逻辑。把 PDF 复制到资料目录后，需要执行导入才会入库。API 单文件上限为 25 MB。 |
| 文本提取 | 用 `pypdf.PdfReader` 逐页提取文字。每页去掉首尾空白，跳过空页。加密文件需要先解密，纯扫描件需要先在外部做 OCR。当前直接使用 PDF 提取出的文本，页眉、页脚、参考文献和版面换行可能进入索引。 |
| 切块 | LangChain `RecursiveCharacterTextSplitter`，每页独立切块，单块上限为 **120 字符**，相邻块的目标重叠为 **24 字符**。实际重叠随分隔位置变化。 |
| 分隔优先级 | 依次尝试空行、单个换行、中文句号、感叹号、问号、分号、逗号、空格，最后按字符切分。英文句号和英文段落结构没有专门处理。 |
| 证据标识 | 文档 ID 是 PDF 文件字节的 SHA-256。片段 ID 是 `pdf_{document_id}_p{page}_c{chunk_index}`。页码和页内片段序号都从 1 开始。 |
| 增量写入 | 同一文档的写操作使用文件锁。索引先按 64 条分批查找已有片段，只为缺失 ID 计算向量并写入。实际嵌入批量为 16。 |

实现见 [pdf.py](../src/researchmate/pdf.py)、[documents.py](../src/researchmate/documents.py) 和 [retrieval.py](../src/researchmate/retrieval.py)。

### 2. 嵌入模型、向量索引和本地检索

| 环节 | V1.0.0 策略 |
| --- | --- |
| 嵌入模型 | **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**，本地 FastEmbed 通过 ONNX Runtime 推理。当前库中的向量为 **384 维**，模型缓存位于 `data/models/`。文档片段和查询词使用同一个模型的 `embed()`。 |
| 向量索引 | 本地持久化 Chroma，当前路径是 `data/chroma/`。集合按模型名哈希区分，当前为 `researchmate_pdfs_39897b1e723b5411`。片段原文和标题、页码、片段序号、文档 ID 随向量入库。 |
| 距离和索引参数 | 当前集合的 HNSW 距离空间是 `l2`（平方 L2 距离，越小越近）。`ef_construction=100`、`ef_search=100`、`max_neighbors=16`。当前 `PDF_MAX_DISTANCE=16.0`，是距离上限。 |
| 本地候选排序 | 单查询做全库向量近邻检索。先取排序靠前的 K 条，再保留距离不超过阈值的候选。Agent 的 PDF 工具取 **5 条**，CLI 直检默认 5 条，可用 `--top-k` 修改。本次评估采集深度为 10。 |
| 召回与后处理 | 当前使用单路稠密向量召回，直接沿用 Chroma 的候选顺序。暂未加入 BM25、按文件过滤、相邻片段扩展、混合排序或独立的重排模型。 |

实现见 [config.py](../src/researchmate/config.py) 和 [retrieval.py](../src/researchmate/retrieval.py)。

### 3. 问题路由、查询改写和网页证据

| 环节 | V1.0.0 策略 |
| --- | --- |
| 工作流入口 | CLI 问答、会话和 Web API 共用显式 LangGraph 工作流。先初始化本轮状态，再判定来源、收集证据、生成答案、校验并收尾。报告模式在校验后加人工审批。 |
| 来源路由 | 通过正则匹配、入口参数和近期追问规则判定 `general`、`pdf`、`web` 或 `mixed`。普通问答直接生成。明确要求只用 PDF 或禁网时，本轮工具列表排除联网工具。未指定资料来源的报告默认使用 PDF。 |
| 查询改写 | 同一个 **`glm-5.3`** 为每个所需来源单独拟定一个查询。规划节点绑定该来源对应的工具，并传入最近对话窗口里的用户消息。PDF 查询词缺失时退回原问题，网页查询词缺失时跳过该次联网调用。 |
| 网页召回 | 用 **Tavily Search API**，`search_depth="basic"`，默认最多 **5 条**、超时 **15 秒**。取标题、URL 与摘录，关闭 Tavily 答案和原始网页全文。过滤无效 URL 或空摘录，去掉 URL 片段后按 URL 去重。Tavily 的后端模型由服务管理，本项目未配置专门的网页检索模型。 |
| 网页网络回退 | 仅对 `api.tavily.com`，在请求确实走代理且遇到代理异常或超时时，额外直连一次。错误原因可随工具结果进入工作流。 |
| 混合证据 | 按 PDF → 网页顺序查询。拟定网页关键词时，提示词要求只使用公开主题或公开论文标题，PDF 摘录可用于识别主题。两类结果按 `source_id` 去重并合并，保留各自的顺序，当前没有跨源统一排序或评分。 |
| 补检 | 校验后对本轮仍缺证据、且来源仍可用的分支最多补检 **1 轮**。改写时会带上前次关键词。已有该类证据但答案漏引时，当前逻辑不会为该类再搜。LangGraph 执行上限为 **20 步**。 |

实现见 [agent.py](../src/researchmate/agent.py)、[workflow.py](../src/researchmate/workflow.py) 和 [web_search.py](../src/researchmate/web_search.py)。

### 4. 答案生成、核验与持久化

| 环节 | V1.0.0 策略 |
| --- | --- |
| 生成模型 | **Z.AI `glm-5.3`**，通过 `langchain-openai.ChatOpenAI` 调用 Coding Plan 的 OpenAI 兼容 Chat Completions 接口。当前端点是 `https://api.z.ai/api/coding/paas/v4/`。每次模型请求的超时配置为 **30 秒**，SDK 最多重试 **2 次**。查询改写、问答和报告共用该模型。 |
| 上下文组装 | 向模型传入本轮问题、本轮要求的来源和收集到的全部证据，证据含 ID、标题和正文。答案生成还带上最近 **10 轮**对话。提示词要求资料类问题只以本轮证据支撑，并在相应句子后写 `[source_id]`。 |
| 引用核验 | 程序检查引用 ID 是否属于本轮证据，以及要求的每类来源是否有有效引用。未知 ID 标为「引用未核实」。如果缺少某类引用，返回缺项及可核实的部分证据。核验范围是引用存在和来源覆盖，事实与证据之间的语义支撑由生成评估单独判断。 |
| 报告 | 模型输出标题、摘要和分节正文的 JSON。草稿结构、引用和来源覆盖均通过后，工作流暂停等人工审批，通过后将 Markdown 存入 `data/reports/`。 |
| 会话与日志 | 持久化入口按 `thread_id` 使用 SQLite 保存 LangGraph 检查点，默认数据库为 `data/sessions/researchmate.sqlite3`。新一轮重置本轮证据和查询状态。节点可记录耗时、工具调用数、证据数和失败类型。 |

实现见 [cli.py](../src/researchmate/cli.py)、[workflow.py](../src/researchmate/workflow.py)、[evidence.py](../src/researchmate/evidence.py)、[sessions.py](../src/researchmate/sessions.py) 和 [reports.py](../src/researchmate/reports.py)。

### 5. 评估基线

#### 样本与评估范围

- 索引包含 **9 份 PDF、5,163 个片段**。实测最短 **11** 字符，中位数 **84** 字符，最长 **119** 字符，有 **3,359 个**片段短于 100 字符，占 **65.1%**。
- [案例文件](../data/evaluation/cases.json) 含 **12 个中文 PDF 问题**，其中 **2 道跨 PDF 比较题**，共 **25 条参考事实、94 个不同的已标注证据 ID**。等级 3 表示直接证据，等级 2 表示补充证据。
- 运行 `pdf-retrieval`，用案例原问题直接检索。每题取回 10 条。用同一份结果分别计算 K=5 和 K=10，复跑的记录与已有 [pdf-run.json](../data/evaluation/pdf-run.json) 完全一致。
- 这次评估只测本地向量直检。改写后的查询效果、网页与混合检索、工作流的路由准确率与引用有效率均待单独采集。忠实度、答案相关性、上下文相关性和上下文召回也需要采集实际答案及上下文后逐条标注，目前无分数。

#### 检索结果

| 指标 | K=5 | K=10 |
| --- | ---: | ---: |
| Recall@K | 0.0000 | 0.0185 |
| Precision@K | 0.0000 | 0.0167 |
| MRR | 0.0185 | 0.0185 |
| nDCG@K | 0.0000 | 0.0097 |
| 至少命中一个已标注证据的题数 | 0 / 12 | 2 / 12 |

前 10 条有两道题命中已标注证据，分别是 `pdf-fsi-acquisition-and-uses` 和 `pdf-geometry-aided-pilots`。两题首次命中都在第 9 位。当前 [评估实现](../src/researchmate/evaluation.py) 用整份采集排序计算 MRR，所以用同一份深度为 10 的结果评分时，K=5 与 K=10 的 MRR 相同。

人工查看前排候选时，多道题已经找到了目标论文，但返回的是页眉、论文标题、图题或背景说明。这个结果记录的是已标注片段的命中情况，未标注的候选在评分时按 0 处理。切块、英文内容和中文查询之间的匹配、查询措辞等因素需要分别验证。

独立运行现有回归测试，**29 项全部通过**。这是代码行为验证，检索效果见上表。

#### 复跑命令

在项目根目录运行。下面使用新的采集文件名，评估工具会拒绝覆盖已有文件。第二次复跑时可为 `pdf-v1.0.0-rerun.json` 换一个文件名。

~~~powershell
uv run python -m researchmate.evaluation capture data/evaluation/cases.json data/evaluation/pdf-v1.0.0-rerun.json --mode pdf-retrieval --top-k 10
uv run python -m researchmate.evaluation score data/evaluation/cases.json data/evaluation/pdf-v1.0.0-rerun.json --k 5
uv run python -m researchmate.evaluation score data/evaluation/cases.json data/evaluation/pdf-v1.0.0-rerun.json --k 10
uv run python -m unittest discover -s tests
~~~

| 环境与文件 | V1.0.0 实测值 |
| --- | --- |
| 运行环境 | Python 3.11.9，pypdf 7.1.1，langchain-text-splitters 1.1.3，FastEmbed 0.9.1，ONNX Runtime 1.32.0，Chroma 1.5.9 |
| 工作流依赖 | langchain-openai 1.8.3，LangGraph 1.2.23，tavily-python 0.8.5 |
| `cases.json` SHA-256 | `c717a4602c500b41517758a6cadb7c2d37f757c31e9306282f1187be071f7193` |
| `pdf-run.json` SHA-256 | `a225b3d293cc66ae9fb8c55c62ab548234181c0987c4efd14f90b51becb27dfc` |

评估数据与索引在本地 `data/`，相关路径已被 Git 忽略。跨机器对比时需要另外保留同一批原 PDF、案例文件、基线采集结果和对应的索引配置。

### 6. 后续如何逐项对比

1. 每次改一个环节，记录版本、改动参数、语料、模型、采集深度、评分 K 和输出文件路径。沿用 12 道题与 25 条参考事实，重复跑同样的深度和 K。
2. 如果改动清洗、切块或嵌入模型，使用独立的 `CHROMA_DIR` 为同一批 PDF 重建实验索引。片段 ID 只含文档哈希、页码和页内序号，改切块后同名 ID 可能对应不同文本，直接重导入还会跳过已有 ID。
3. 切块改变后，从原 PDF 的页码和参考事实重新确认新版证据 ID，另存标注文件。每题已标注片段总数可能变化，比较时同时记录片段级指标和逐题命中。需要比较检索能不能找齐答案材料时，按同一批参考事实逐条判断上下文覆盖。
4. 如果改的是查询规划、上下文组装或答案生成，另外用 `--mode answer` 采集端到端结果，再按本次 `trace_id` 补生成侧标注。查看单题证据、引用和答案后再判断优化是否有效。

| 版本 | 本次变更 | 评估数据和模式 | Recall@5 | Precision@5 | MRR（深度 10） | nDCG@5 | 备注 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| V1.0.0 | 当前实现 | 12 题，PDF 直检 | 0.0000 | 0.0000 | 0.0185 | 0.0000 | 前 5 条 0 题命中，前 10 条 2 题命中 |
