# 📝 AI 作业批改 Demo

> 端到端试卷批改系统：拍照上传 → 自动拆题 → OCR识别 → LLM批改 → 汇总报告

---

## 功能演示

```
📸 上传试卷图片
    ↓
☁️ PaddleOCR-VL-1.5 云端版面分析（失败自动降级）
    ↓
🤖 多模态模型识别题干 + 学生答案
    ↓
📝 结构化为 Markdown 格式
    ↓
✍️  GPT-4o 逐题批改（正确/错误/部分正确 + 解析）
    ↓
📊 汇总分析（正确率 + 薄弱点 + 学习建议）
    ↓
🌐 网页展示（报告页 + 逐题详情）
```

---

## 目录结构

```
homework-grader/
├── backend/
│   ├── main.py                 # FastAPI 应用入口
│   ├── config.py               # 配置（API Key、路径等）
│   ├── pipeline.py             # 主处理流程编排
│   ├── modules/
│   │   ├── image_processor.py  # 题目检测与裁剪（OpenCV）
│   │   ├── ocr_engine.py       # OCR识别（GPT-4o Vision）
│   │   ├── grading_engine.py   # 单题批改（GPT-4o）
│   │   └── report_engine.py    # 汇总报告（GPT-4o）
│   ├── storage/
│   │   ├── tasks/              # 任务JSON存储
│   │   └── images/             # 上传图像（备用）
│   └── requirements.txt
├── frontend/
│   ├── index.html              # 上传页面
│   ├── report.html             # 报告 + 逐题详情页面
│   ├── history.html            # 历史记录页面
│   └── style.css               # 公共样式
├── .env.example                # 环境变量示例
└── README.md
```

---

## 快速开始

### 1. 环境准备

- Python 3.10+
- 有效的 OpenAI API Key（需要 GPT-4o 权限）

### 2. 安装依赖

```powershell
cd backend
pip install -r requirements.txt
```

### 3. 配置环境变量

在 `backend/` 目录下新建 `.env` 文件：

```env
OPENAI_API_KEY=sk-your-api-key-here
LAYOUT_BACKEND=paddle_cloud
PADDLE_CLOUD_API_URL=https://kcvaq3k2x0wcmfk4.aistudio-app.com/layout-parsing
PADDLE_CLOUD_TOKEN=你的Paddle云端Token

# 如果使用国内代理（如通义千问兼容接口）：
# OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# OPENAI_MODEL_VISION=qwen-vl-max
# OPENAI_MODEL_TEXT=qwen-max
```

### 4. 启动后端

```powershell
cd backend
uvicorn main:app --reload --port 8000
```

后端启动后可访问：
- 前端页面：http://localhost:8000/（自动跳转到 `/app/`）或 http://localhost:8000/app/
- API 文档：http://localhost:8000/docs
- 健康检查（JSON）：http://localhost:8000/health

### 4.1 Paddle 云端开通说明

- 开通飞桨 AI Studio / 应用托管服务
- 使用 `PaddleOCR-VL-1.5` 对应的 `layout-parsing` 接口
- 你需要准备一个访问 `TOKEN`
- 当前接入方式是 `Authorization: token <TOKEN>`
- 图片上传字段为 base64 字符串，`fileType=1`

### 5. 打开前端

推荐在浏览器打开 **http://localhost:8000/**（会进入挂载在 `/app/` 的静态页）。也可本地直接打开 `frontend/index.html`，或使用 VS Code Live Server（需把接口地址指到本机 8000 端口）。

> ⚠️ 注意：上传与轮询接口在 8000 端口，需先启动后端。

---

## API 文档

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/upload` | 上传试卷图片，触发批改流程 |
| GET  | `/result/{task_id}` | 查询任务状态与批改结果 |
| GET  | `/result/{task_id}/detail` | 获取含图像的完整详情 |
| GET  | `/tasks` | 获取历史任务列表 |
| DELETE | `/tasks/{task_id}` | 删除任务 |

---

## 技术架构

### 题目检测（云端版面分析 + 多模态兜底）

```
原始图像
  → PaddleOCR-VL-1.5 `layout-parsing`
  → 返回 `parsing_res_list` 等版面块
  → 块清洗（页脚/重叠/噪声过滤）
  → 文本阅读顺序重排（优先 text/title，再补 visual）
  → 仅按大题题号建立 page-level 候选（`17.`/`第17题` 保留，`(1)`/`①` 不拆碎）
  → 图/表/公式/题注按候选挂接，页首正文可标成续页候选
  → 为页面上的 image/table 等视觉块建立 `visual_candidates`（单独切图 + 前后文证据）
  → 合成单题图后，Pipeline 先调用视觉模型提取题干/选项/手写作答
  → 若题干提到“如图/如表”但当前题图缺图，则触发候选预筛 + LLM 补配图，并拼接增强题图后重跑 OCR
  → 若云端不可用则降级到多模态整页拆题
```

若云端返回结果质量不足或鉴权失败，自动降级为多模态整页拆题；再失败时才使用均分保底。

当前版本借鉴了 MinerU 的“清洗 → 阅读序 → 成组”思路：`layout_paddle_cloud` 负责大题级 bbox 与 `layout_blocks`，并额外沉淀页面级 `visual_candidates`；**题干与学生作答以送入 LLM 的单题图上的视觉提取为准**，不再使用整页 Paddle markdown 去回填 `question_text`（避免文不对图）。单题图由 `assemble_question_image` 生成：仅当各 `layout_blocks` 面积和能较好铺满大题 bbox（`LAYOUT_SYNTHESIS_MIN_COVERAGE`，默认 0.72）且不命中多栏水平缝隙启发式时，才做竖向块拼接；否则会直接使用**大题 bbox 整框裁图**，以免未分块区域（如两栏中缝题干、块外笔迹）在合成图里丢失。对于“题干与示意图分离较远”的场景，Pipeline 会在做题/批改前先尝试补配图，再统一用增强后的题图走后续链路。

> **多题合并拆分**：Paddle API 有时将多道选择题的文字塞进一个 `block_content`，但版面检测框（bbox）仍然是正确地逐题分开的——后续 block 有准确 bbox 但 `text` 为空。清洗阶段优先调用 `_redistribute_merged_text`：按题号锚点（如 `\n2.`、`\n3.`）将文本拆分后**回填到已有的空 bbox 块**，复用 Paddle 原始 bbox 而不人为切割。仅当找不到足够的空块时才 fallback 到 `_split_multi_anchor_text_block`（按行比例估算子 bbox）。`_normalize_questions` 阶段对拥有 `strong` 锚点的候选会跳过面积下限过滤（`MIN_QUESTION_AREA_RATIO`），确保不误丢有效题目。

### OCR 识别

使用 GPT-4o Vision 对每道题的裁剪图像进行识别，同时识别：
- 题干文字（印刷体）
- 学生答案（手写体）

相比传统本地 OCR 管线，优势是：
- 无需额外下载本地大模型
- 原生支持手写体
- 直接理解数学公式语义

### LLM 批改

严格使用 `response_format={"type": "json_object"}` 确保 JSON 输出稳定性，内置 3 次重试机制。

---

## 验收标准

- [x] 能上传一张试卷图片
- [x] 能识别出 ≥2 道题（轮廓检测，降级为等分切割）
- [x] 每道题都有批改结果（JSON 格式稳定）
- [x] 能生成整体报告（正确率 + 薄弱点 + 建议）
- [x] 前端展示：报告页 + 逐题详情 + 历史记录

---

## 注意事项

1. **图片质量**：建议上传清晰的试卷照片，避免过度倾斜或模糊
2. **题目数量**：MVP 版本针对单张试卷（不超过 10 题）优化
3. **API 费用**：每次批改约调用 GPT-4o 5-10 次，请注意 API 用量
4. **Windows 说明**：所有命令使用 PowerShell，不支持 `&&` 操作符

---

## 常见问题

**Q: 检测到的题目区域不准确？**  
A: 可以优先检查 `backend/storage/layout_debug/` 下的 `02_raw_blocks`、`02a_clean_blocks`、`02b_ordered_text_blocks`、`03_anchor_candidates_*`、`page_visual_candidates.json` 与 `question_figure_resolution.json`。若**合成题图正确但题干/作答文字不对**，请检查是否配置了可用的视觉模型密钥；文本应由对单题图的 `extract_text` 产生，而非整页 markdown。若是“题干提到如图但批改不可信”，重点看 `question_figure_resolution.json` 里是否触发了补配图及命中哪个候选。

**Q: OCR 识别不准确？**  
A: 确保图片足够清晰（建议 1000px 以上宽度），GPT-4o 对清晰图片识别准确率较高。

**Q: 如何使用通义千问？**  
A: 在 `.env` 中设置：
```
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_MODEL_VISION=qwen-vl-max
OPENAI_MODEL_TEXT=qwen-max
```
