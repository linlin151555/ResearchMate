# ResearchMate Agent 升级开发指南

这份指南接续 [MVP 开发指南](./MVP开发指南.md)，对应 [《项目前准备》](./项目前准备.md)中里程碑 B 的工作流部分。先在现有 CLI 里完成可控的检索、持久化会话和报告保存审批，最后再接 FastAPI 和 Streamlit。按原路线，Web 界面完成后才算完整交付里程碑 B。

## 一、P0 完成了吗

**按原文列出的四组 P0 功能，代码均已实现，可以结束 MVP 功能开发并开始升级。** 本地、联网与混合问答都有跑通记录。原先的两个检索边界问题已在 B1 修复，验证命令见 [README 检索边界测试](../README.md#检索边界测试)。

| P0 需求 | 现状 |
| --- | --- |
| 对话、LLM 调用、Function Calling | CLI 可调用 Z.AI GLM，模型能通过 LangChain 调用检索工具。对应 `cli.py` 和 `agent.py`。 |
| PDF 解析、切分、向量检索、RAG | `pdf.py` 提取带页码的片段，`retrieval.py` 用 FastEmbed 和 Chroma 建索引。真实 PDF 已验证导入、重复导入和新进程检索。 |
| 在线搜索、Agent 自选工具 | `web_search.py` 接 Tavily，CLI 已支持在线和双来源问答。经过代理的请求失败时可以直连重试。 |
| 带引用回答、基础会话记忆 | `evidence.py` 验证本轮引用编号，CLI 展示 PDF 页码和网页链接。B3 已实现重启后恢复会话，模型使用最近 10 轮完成的问答。 |

B1 落实了 PDF 专用模式和本轮禁网限制，并让无关 PDF 查询能明确返回“没有相关资料”。后面的步骤以这两项回归测试作为迁移基线。

## 二、升级顺序

| 小阶段 | 主要文件 | 完成标志 |
| --- | --- | --- |
| B1. 补齐检索边界 | `agent.py`、`retrieval.py`、`tests/` | 禁网时 Tavily 调用数为 0。无关 PDF 查询不给证据，相关查询仍能找到正确页码。 |
| B2. 显式 LangGraph 工作流 | 新建 `workflow.py`，调整 `agent.py`、`cli.py` | 普通、PDF、在线、混合四条路径有明确的节点和退出条件。 |
| B3. 会话与执行状态持久化 | 新建 `sessions.py`，调整 `workflow.py`、`config.py`、`cli.py` | 相同会话 ID 可跨进程继续，不同会话互相隔离。 |
| B4. 报告与人工审批 | 新建 `reports.py`，调整 `workflow.py`、`cli.py` | CLI 能预览报告，重启后能批准或拒绝，只有批准才写报告。 |
| B5. 日志、回归测试和评估 | `evaluation.py`、评估案例和 `tests/test_*.py` | 核心逻辑可离线回归，检索和生成的质量指标可按案例评分。 |
| B6. API 与界面交付 | 新建 `api.py`、`ui/app.py` | 界面复用同一工作流，能问答、查看引用、预览和审批报告。 |

## 三、B1 · 先补现有检索的两个边界

### 1. `agent.py` · 把来源偏好落实为工具权限

1. 在接收用户问题后计算本轮允许调用的工具。CLI 的 `ask` 只允许 PDF 检索。明确说“不要联网”时禁用网页工具，普通问题仍可以直接回答。联网和混合问答使用相应工具。
2. 将权限传给工具执行路径。向模型提供本轮允许的工具，同时校验模型实际发出的每个调用。若它请求了被禁用的 `web_search`，在执行工具之前拒绝，并返回可读状态。收集证据时也按本轮权限检查来源类型。
3. 权限以当前用户指令和入口参数为依据。模型的分类结果可以推荐检索路径，网页、PDF 摘录和模型输出都属于待处理的数据。保留 `ask` 作为明确的 PDF 专用入口。
4. 用假模型故意发出网页工具调用，断言 Tavily 的查询函数根本没有被调用，最终回答也不包含网页引用。这里限制的是 Tavily 搜索。使用现有 GLM 生成答案时，Z.AI 仍会收到必要的本轮上下文。

### 2. `retrieval.py` · 拒绝明显无关的检索结果

1. 修改 `search_documents()`，让 Chroma 查询一并返回距离。将距离、正文和元数据按同一条记录读取，避免筛选后把页码配错。
2. 从 `icc2023.pdf` 标注几个有明确页码的问题，也加入与论文无关的问题。先观察两组召回结果的距离，再根据当前向量模型和集合的距离度量选择规则。把本次采用的模型、阈值和评估结果记在测试数据里。
3. 只有通过筛选的片段才交给 `make_pdf_tool()`，沿用 `Evidence`。有索引但无合格结果时，工具返回空证据并说明“没有找到相关 PDF 片段”。CLI 的 `search` 也要把这个情况和“索引为空”区分开。
4. 写 `tests/test_retrieval.py` 检查相关命中、无关查询和空索引。Chroma 的现有数据可以先继续使用。只有更改向量模型、切块规则或索引距离度量时，才按相应的迁移或重建方案处理。

**本阶段验收**　“只用本地 PDF，不要联网”使网页工具调用数为 0。中世纪陶器釉料的查询返回“没有相关资料”。明确出现在论文中的问题仍能命中正确页码。

## 四、B2 · 写出第一条显式工作流

先新建 `src/researchmate/workflow.py`，在文件中依次定义状态、节点、条件边和图的构造函数。第一版用假模型和固定证据验证流程，随后再用 CLI 调用真实工具。

1. **定义 `ResearchState`。** 用 `TypedDict` 描述字段。持续保留的字段为 `messages`，消息合并用 `add_messages`。每轮独立的字段包括 `question`、`task_type`、`allowed_tools`、`evidence`、`tool_errors`、`draft`、`final_answer`、`missing_sources`、`retrieval_retries`。在 `prepare_turn` 清理上一轮的证据、错误、草稿和计数器，保证上一轮引用不能混入这一轮。
2. **写 `classify_task` 和路由函数。** 分类为 `general`、`pdf`、`web`、`mixed`。用户明确指定的来源和 B1 的工具权限优先。普通问题直接生成回答，其余路径进入检索节点。
3. **写 `collect_evidence`。** 复用 `agent.py` 中的来源判定和已有的 PDF、网页工具。模型为每类获准来源拟定检索词，工作流执行对应工具并读取 `Evidence` 与错误。完整回答由独立的生成节点产生。
4. **写 `generate_answer` 和 `verify_answer`。** 生成节点读取本轮证据并生成草稿。验证节点复用 `validate_citations()`，检查引用编号、所需来源类型和实际来源是否匹配。PDF 页码和网页链接从工具证据填充。答案与证据是否语义一致，在评估阶段用人工标注样例核对。
5. **写失败分支。** 初始建议最多追加一次针对缺失来源的检索，已有证据可继续使用。重复失败、工具被禁用或明确缺少密钥时，结束本轮并说明缺项。混合任务只剩单边证据时，返回可引用的单边摘录。把检索补救次数、模型 HTTP 重试和图执行步数分开记录，方便定位阻塞点。
6. **用 `StateGraph` 编排并接入 CLI。** 建立 `build_workflow(...)`，把 `prepare_turn → classify_task → collect_evidence 或 generate_answer → verify_answer` 连起来。验证成功时结束，证据缺失且还有补救机会时回到检索节点。先给 `chat` 接新路径，确认行为一致后再接 `ask`。`ingest` 和 `search` 继续走原来的入口。

```mermaid
flowchart TD
    A[准备本轮状态] --> B[判定任务和工具权限]
    B -->|普通问答| D[生成草稿]
    B -->|PDF 或网页或混合| C[收集本轮证据]
    C --> D
    D --> E[检查引用和来源]
    E -->|缺证据且还有预算| C
    E -->|通过或预算用尽| F[返回回答或缺项提示]
```

**本阶段验收**　用固定工具输出检查四种任务路径。混合任务能显示两类出处，网页失败时仍能显示可用的 PDF 摘录，模拟重复检索时能按预算结束。当前项目已经间接安装了 LangGraph。开始在项目代码直接导入时，把它加入 `pyproject.toml` 并更新锁文件。 [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

## 五、B3 · 用 SQLite 恢复会话

1. **新建 `sessions.py`。** 封装本地检查点连接，让连接在编译和运行图期间保持打开。先用内存检查点写测试，再接 `langgraph-checkpoint-sqlite` 的 `SqliteSaver`。接入依赖时以项目当前锁定的 LangGraph 版本验证兼容性。
2. **修改 `config.py`、`.env.example` 和 `.gitignore`。** 增加会话数据库路径，例如 `data/sessions/researchmate.sqlite3`，忽略生成目录。SQLite 保存对话和流程检查点，现有 Chroma 继续保存 PDF 向量。密钥继续从本地配置读取。
3. **修改 `workflow.py`。** 用 `compile(checkpointer=...)` 编译图，根据调用方传来的 `thread_id` 读取对应状态。每次提问只提交新消息。截取一段近期消息给模型，保留当前 CLI 的最近 10 轮体验。
4. **修改 `cli.py`。** `chat` 会显示会话 ID，使用 `chat --thread <ID>` 可跨进程打开同一会话。遇到未完成的问答时，`/resume` 从检查点继续。会话历史统一由检查点读写。

**本阶段验收**　问“这篇论文在研究什么？”，退出后用同一个 ID 继续问“它的主要方法是什么？”。用新 ID 打开时应看不到前一会话历史。写 `tests/test_sessions.py`，用临时 SQLite 文件测试重启、隔离和重复消息。 [LangGraph 持久化文档](https://docs.langchain.com/oss/python/langgraph/persistence)

## 六、B4 · 生成报告并在保存前审批

1. **新建 `reports.py`。** 定义 `ResearchReport`、`ReportSection` 和 `ReportReference`。字段先用标题、摘要、章节、引用编号和来源即可。用 `render_markdown(report)` 生成预览，来源列表从经过验证的证据生成。若采用 Pydantic 并在项目里直接导入，将其声明为直接依赖。
2. **修改 `workflow.py`。** 验证通过后，普通问答直接结束。用户明确选择报告时，生成结构化草稿并再次校验引用，然后进入 `review_report`。预览时把报告 ID、版本和待审批状态放入检查点，并调用 `interrupt()` 暂停。此时报告目录里还没有该报告文件。
3. **修改 `cli.py`。** `/report <主题>` 生成预览，`/approve <报告ID>` 批准保存，`/reject <报告ID>` 拒绝保存。CLI 从当前会话读取待处理的审批，校验报告 ID 和版本，再用相同的 `thread_id` 调用 `Command(resume=...)`。系统只接受 CLI 提交的明确决定。
4. **写 `save_report` 节点。** 只允许批准分支进入写入节点，保存前再次核对批准记录对应的报告版本。文件名用程序生成的 ID，限制写入配置的报告目录。按原子发布和幂等的要求写入文件，重复恢复时同一份报告最多产生一个文件。拒绝分支记录处理结果并结束。

**本阶段验收**　同一报告能预览后拒绝，拒绝后文件不存在。另一份报告进入待审批状态后，重启并批准，只生成一个 Markdown 文件。错误会话、错误报告 ID、重复批准都要有可预期的结果。中断恢复可能从中断所在的节点开头重新执行，文件写入放在独立的保存节点。 [LangGraph 中断与审批](https://docs.langchain.com/oss/python/langgraph/interrupts)

## 七、B5 · 加日志、回归测试和评估

测试在每个小阶段同步写。本阶段把关键场景整理成一次能重复运行的验收。

| 文件 | 要写的内容和用途 |
| --- | --- |
| `workflow.py`、`cli.py` | 用标准库 `logging` 记录会话/本轮标识、节点名、耗时、工具调用次数、结果数和错误类别。默认日志省略密钥和完整资料正文。 |
| `tests/test_workflow.py` | 用假模型和固定工具输出验证路由、禁网、未知引用、失效工具和补救次数。 |
| `tests/test_retrieval.py`、`tests/test_sessions.py` | 验证检索边界、临时索引和会话数据库隔离，确保测试不改平时使用的数据。 |
| `tests/test_reports.py` | 测试未审批、拒绝、批准、恢复和重复批准，重点断言实际写入文件数。 |
| `tests/eval_cases.json` | 为每条样例标注问题、预期检索路径、预期源类型和关键事实。先从可逐条核对的一小批做起，再扩展到原方案的 30 条。 |
| `README.md` | 记录会话恢复、报告审批、测试命令和本地数据目录。 |

默认跑离线测试，真实 Z.AI 和 Tavily 的冒烟测试单独运行。评估还应关注路由正确率、引用有效率和未经审批的写入次数。最后一项的验收值是 0。引用编号核验和人工审批属于 B4 的流程约束。B5 的生成评估还需要核对证据是否支持答案事实。

用 `uv run python -m unittest discover -s tests -v` 运行现有回归套件。需要排查具体流程时，在 CLI 子命令前加 `--log-level INFO`，例如 `uv run python -m researchmate.cli --log-level INFO chat`。日志显示会话标记、轮次 ID、节点耗时、累计工具调用数、证据数及错误类型。SQLite 会话恢复会沿用上一轮的轮次 ID。审批暂停会显示为 `waiting_for_approval`。

### 检索与生成评估框架

`researchmate.evaluation` 提供 `capture` 和 `score`。先采集实际证据和答案，后补人工标注，评分时直接使用保存的 JSON。今后更换模型、关键词或检索阈值可保留各次采集，分别评分比较。

| 指标 | 项目评分口径 |
| --- | --- |
| Recall@K | 前 K 条命中的相关证据数除以所有已标注相关的证据数。 |
| Precision@K | 前 K 条命中的相关证据数除以 K。返回不足 K 条时，空缺位置按未命中处理。 |
| MRR | 每个案例取第一条相关证据的名次倒数，未命中计 0，再按来源对案例求均值。范围是该次采集的完整排名。 |
| NDCG@K | 前 K 条按相关等级和名次折扣累积分数，再除以同批标注可达到的理想排序分数。 |
| Faithfulness | 把答案拆成可核对的事实陈述。计算能由本轮上下文支持的陈述比例。 |
| Answer Relevancy | 人工按问题要求给答案打 0、0.5 或 1 分，分别表示偏题、部分回答、完整切题。 |
| Context Relevancy | 在已检索的证据中，计算对回答原问题有帮助的片段比例。 |
| Context Recall | 在参考关键信息点中，计算能由已检索上下文支持的比例，即使答案没有提到该信息也可算作覆盖。 |

检索等级用 `0–3` 表示从无关到关键，前三项把大于 0 的等级视为相关。未标注的结果按 0 处理，正式对比前需要尽可能补齐候选和相关证据标注。PDF 和网页各自按采集顺序评分，混合问答不合并成一个跨来源排名。生成侧采用上述人工判定口径，保留每项独立分数。 [TREC 排序评估](https://trec.nist.gov/pubs/trec28/papers/OVERVIEW.DL.pdf) · [Ragas 忠实度说明](https://docs.ragas.io/en/v0.2.9/concepts/metrics/available_metrics/faithfulness/) · [Ragas 上下文评估说明](https://docs.ragas.io/en/v0.3.8/concepts/metrics/available_metrics/nvidia_metrics/)

有新资料后，在 `data/evaluation/cases.json` 写入 JSON 数组。每个案例先提供唯一的 `id` 和非空的 `question`。然后任选采集方式。

```powershell
uv run python -m researchmate.evaluation capture data/evaluation/cases.json data/evaluation/pdf-run.json --mode pdf-retrieval --top-k 10
uv run python -m researchmate.evaluation capture data/evaluation/cases.json data/evaluation/answer-run.json --mode answer
uv run python -m researchmate.evaluation capture data/evaluation/cases.json data/evaluation/report-run.json --mode report
```

`pdf-retrieval` 直接查 Chroma，按采集深度保存 PDF 结果。新采集文件记录 `retrieval_depth`，评分时若 K 超过该深度会提示降低 K 或重新采集。`answer` 和 `report` 使用工作流实际交给模型的证据，保留选用工具自身的检索深度和补查逻辑。`report` 等到报告预览停在审批节点便结束采集，`report_ready` 表示本次是否通过核验。评估用报告草稿放在内存中，采集命令不会批准或写入正式报告。

采集后的 JSON 带有证据 ID、文本、页码或链接、最终答案以及工具失败原因。回到案例文件按需要补以下字段。下面只是结构示意，填入实际采集的 ID 和后续人工标注即可。

```json
[
  {
    "id": "case-id",
    "question": "要评估的问题",
    "expected_task_type": "pdf",
    "relevance": {"pdf": {"实际证据 ID": 2}},
    "reference_facts": ["标准答案需要覆盖的信息点"],
    "generation": {
      "trace_id": "复制当前采集记录的 trace_id",
      "claims": [{"text": "答案中的一条事实陈述", "supported": true}],
      "answer_relevancy": 0.5,
      "context_usefulness": {"实际证据 ID": true},
      "fact_coverage": [true]
    }
  }
]
```

`relevance` 可以分别提供 `pdf` 和 `web` 的标签。`generation` 内各指标字段可独立标注，`context_usefulness` 覆盖本次所有上下文，`fact_coverage` 与 `reference_facts` 按顺序对齐。只给检索评分时省略 `generation`。生成判断与 `trace_id` 绑定，重新采集的答案或上下文变化后应重新判定。

```powershell
uv run python -m researchmate.evaluation score data/evaluation/cases.json data/evaluation/pdf-run.json --k 5
```

把第二个文件换成对应的答案或报告采集 JSON 即可评分。输出包括逐案例分数、各指标的均值和有效样本数。缺少标注或分母为空的指标使用 `null`，不参与均值。生成侧由人工标注支撑，本阶段先实现采集与计分，正式案例标注留待资料补齐后进行。

答案和报告采集还记录实际任务路径及核验阶段发现的有效、未知引用编号数。填写 `expected_task_type` 可统计路由正确率，取值为 `general`、`pdf`、`web` 或 `mixed`。引用有效率按每例有效编号数除以该例的引用编号总数计算，再对有引用的案例求均值。审批写入规则由离线回归套件检查。

## 八、B6 · 在工作流稳定后接 FastAPI 和 Streamlit

1. 在 `src/researchmate/api.py` 写 `/health`、`/api/chat`、会话查询和报告审批接口。响应明确区分已完成、待审批和失败。API 调用同一套工作流与报告逻辑，前后端也沿用当前的来源、会话和审批规则。
2. 新建 `ui/app.py`，用 Streamlit 展示会话、问答、PDF 页码、网页链接和报告预览。批准、拒绝按钮走 API，使用该会话中待审批报告的 ID。
3. 问答和审批链路通过后，根据原方案补文档上传、列表、删除，以及报告列表和详情。删除文档时要同时处理上传文件、元数据和 Chroma 向量；重试时要能识别已经完成的部分。
4. 用测试客户端跑通 API 和现有 CLI 的同一组场景，再手工验收页面交互。从本机单用户使用起步；真正对外提供服务前，再实现访问控制和会话归属校验。

## 九、第一步写什么

B1 到 B5 的工作流和评估框架已接入。B6 通过 `api.py` 提供会话、问答、文档和报告接口，`ui/app.py` 提供本地 Streamlit 页面。启动命令见 [README 的 Web 工作台说明](../README.md#web-研究工作台)。正式质量评估从补齐资料并标注相关证据与关键事实开始。
