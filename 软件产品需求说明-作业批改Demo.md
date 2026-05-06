# 作业批改 Demo — 软件产品需求说明（基于当前实现反推）

**读者**：研发团队（与 `homework-grader` 源码对照做功能集成、二次开发）  
**范围**：当前 Demo 已落地能力，非二期规划  

---

## 1. 产品定位与价值

| 维度 | 说明 |
|------|------|
| **定位** | 端到端演示：多页试卷图 → 自动切题与批改 → 学情汇总，可独立部署演示或作为能力模块接入更大系统。 |
| **核心价值** | 降低教师逐题批改与汇总成本；学生可较早看到单题反馈；报告层输出薄弱知识点与可执行建议，支撑辅导决策。 |
| **边界** | 单租户本地 JSON 存储；无账号体系与多用户隔离；模型与成本路由为配置级，非运营级治理。 |

---

## 2. 功能特性说明

以下每条均包含：**价值**、**预期（验收口径）**、**对接线索**（便于在代码中定位）。

### 2.1 作业上传与任务创建

- **价值**：把线下试卷数字化为可处理的异步任务，支持多页长卷。
- **预期**：支持 1～5 张图，格式 JPG/PNG/WEBP，单张 ≤10MB；校验失败返回明确 HTTP 400；成功返回 `task_id`、`status=processing`、`source_image_count`；处理在后台线程异步执行，不阻塞上传响应。
- **对接线索**：`POST /upload`（`backend/main.py`）；任务骨架 `pipeline.create_task`。

### 2.2 版面检测与切题

- **价值**：将整页图像拆成「题目级」区域，作为后续 OCR/批改的输入单元。
- **预期**：每页产出题目候选框及裁剪图；可通过环境变量切换 `LAYOUT_BACKEND`（如 `paddle_cloud` 与整页多模态兜底 `multimodal`）；检测题目数过少时可触发降级策略（见 `MIN_QUESTIONS_EXPECTED`）；切题完成后任务内 `split_done=true`，`questions` 列表可用于展示骨架。
- **对接线索**：`modules/image_processor.py`、`modules/layout_paddle_cloud.py`；配置 `config.py`（版面阈值、合成裁图策略等）。

### 2.3 跨页题目合并

- **价值**：避免同一道题被切成两题，保证批改对象与真实题号一致。
- **预期**：在启用开关下（`ENABLE_CROSS_PAGE_MERGE`），对相邻页首尾题块做合并判断；合并成功的题带有跨页标记、合并原因与置信度等字段，图像上体现为拼接或统一 bbox。
- **对接线索**：`modules/question_merger.py`。

### 2.4 示意图 / 缺图补配（Figure 解析）

- **价值**：题干引用「如图」但当前题块未含图时，尽量从同页或邻近区域关联示意图，提升多模态理解与批改准确度。
- **预期**：在置信度达标时写入解析结果（如关联的候选框、页索引、理由）；未命中则不影响主流程，仅少增强信息。
- **对接线索**：`modules/figure_resolver.py`、`pipeline._process_question` 中的调用链。

### 2.5 文本提取与题目结构化（Markdown）

- **价值**：将图像题转化为可编辑、可检索、可喂给 LLM 的结构化文本（含公式友好格式约束）。
- **预期**：单题具备 `question_text`、`markdown` / `assembled_markdown` 等字段；与 OCR/多模态提取路径一致；输出需便于下游批改与前端展示（含 LaTeX 展示兼容性方面的工程约束）。
- **对接线索**：`modules/ocr_engine.py`、`grading_engine.to_markdown` 等。

### 2.6 参考答案解析

- **价值**：若题目或上游已带标准答案，批改应优先「对题比对」而非纯自由发挥。
- **预期**：从 `reference_answer` 或兼容字段（如 `correct_answer`、`standard_answer` 等）解析出规范化参考答案对象；若无则走模型预解与开放批改路径。
- **对接线索**：`modules/answer_provider.py`（未来可替换为题库/API）。

### 2.7 预解题 → 正式批改 → 错因与改进建议

- **价值**：先独立求解形成参考，再结合标准答案做判别，并对错题/部分对题给出可解释反馈。
- **预期**：每题经过 `solve_question`（预解）、`grade_with_reference`（批改）；错题可 `analyze_mistake`，部分正确可 `generate_improvement`；结果写入 `model_solution`、`grading`、`post_analysis`；学科/题型规则由 Prompt 与引擎约束（见 `grading_prompts.py`）。
- **对接线索**：`modules/grading_engine.py`、`modules/grading_prompts.py`；并发度 `QUESTION_CONCURRENCY`、`PRE_SOLVE_CONCURRENCY`、`GRADE_CONCURRENCY`。

### 2.8 知识点映射

- **价值**：将每道题关联到知识图谱上的点，为汇总层薄弱项统计提供结构化输入。
- **预期**：单题输出 `knowledge_mapping`（含主知识点等）；供报告模块做覆盖度与薄弱分析。
- **对接线索**：`modules/knowledge_mapper.py`。

### 2.9 汇总报告

- **价值**：从「逐题结果」上升到一次作业的整体画像：正确率结构、错误类型、薄弱知识点、个性化学习建议（含图谱可视化数据）。
- **预期**：全部单题完成后生成 `report`：`report_done=true`；包含本地统计 + LLM 摘要类字段；薄弱知识点统计、关系图节点边、映射覆盖率等以结构化字段落盘，前端或其他系统可直接消费。
- **对接线索**：`modules/report_engine.py`。

### 2.10 任务持久化（本地 JSON）

- **价值**：演示可重放、可对接简单运维（备份目录即备份数据）。
- **预期**：每个任务对应 `storage/tasks/{task_id}.json`；含状态、`questions`、 `report`、`source_images` 等；更新时间与流式推送一致。
- **对接线索**：`config.TASKS_DIR`、`pipeline._save_task` / `load_task`。

### 2.11 结果查询与 SSE 渐进推送

- **价值**：前端不必长轮询全量 JSON；先切题即可进详情页，单题完成即更新，报告完成即终态。
- **预期**：`GET /result/{task_id}` 返回摘要（默认不含大图 base64）；`GET /result/{task_id}/detail` 返回完整结构；`GET /result/{task_id}/stream` 使用 SSE：`snapshot` 后推送 `split_done`、`question_done`、`report_done`，失败时 `task_failed`；连接有心跳（`STREAM_HEARTBEAT_SECONDS`）。
- **对接线索**：`main.py`、`modules/task_events.py`、`pipeline.run_pipeline` 中 `publish`。

### 2.12 历史任务列表与删除

- **价值**：同机多次演示时可管理磁盘与列表噪音。
- **预期**：`GET /tasks` 返回任务摘要列表（按创建时间倒序）；`DELETE /tasks/{task_id}` 删除对应 JSON；不存在返回 404。
- **对接线索**：`main.py`、`pipeline.list_tasks`。

### 2.13 内置前端静态页

- **价值**：开箱演示上传、进度、报告与历史，无需单独前端工程即可验收闭环。
- **预期**：存在 `frontend/` 时挂载于 `/app/`，根路径可重定向至该静态站；与上述 API 联调。
- **对接线索**：`main.py` 中 `StaticFiles`、`frontend/*.html`。

### 2.14 运维与健康检查

- **价值**：部署探活、联调确认服务与关键配置是否就绪。
- **预期**：`GET /health` 返回基本状态与文档入口；启动日志输出关键环境项（布局后端、模型名、密钥是否配置等）。
- **对接线索**：`main.py`、`.env` / `config.py`。

---

## 3. 非目标（当前实现不包含）

- 多用户权限、租户隔离  
- 班级/教务管理端  
- 题库或外部标准答案服务（已在 `answer_provider` 预留扩展点）  
- 跨多次作业的长期学情画像与成本治理平台  

---

## 4. 与源码目录的对应关系（速查）

| 能力 | 主要目录/文件 |
|------|----------------|
| API 与静态资源 | `homework-grader/backend/main.py` |
| 编排与并发 | `homework-grader/backend/pipeline.py` |
| 配置 | `homework-grader/backend/config.py` |
| 切题/版面/OCR/合并/图表/批改/报告 | `homework-grader/backend/modules/*.py` |

更细的流程级说明可参考同目录下《作业试卷批改MVP需求.md》；本文侧重**产品价值**与**可验收预期**，供集成与对齐使用。
