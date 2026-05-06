# MinerU Pipeline：布局检测（BBox）到 Markdown 的技术说明

> **文档用途**：供其他项目中的 coding agent 阅读，理解 MinerU **Pipeline 后端** 从页面图像/版式框到结构化中间表示、再到 Markdown 的完整逻辑，便于对照实现或优化基于 **PaddleOCR**（或同类 det/rec）的文档解析流水线。  
> **范围**：以仓库内默认的 `pipeline` 路径为主；文末简述 `vlm` 后端差异。  
> **仓库根路径**：下文路径均相对于 MinerU 项目根目录。

---

## 1. 核心结论（给 Agent 的摘要）

1. **布局 BBox 来源**：页面渲染图 → **DocLayout YOLO**（`doclayout_yolo` / YOLOv10）输出 `category_id`、`score`、**`poly`（8 点，由 xyxy 展开）**，不是直接输出 Markdown。
2. **区域分工**：`get_res_list_from_layout_res` 按 `category_id` 把布局框拆成 **OCR 区域**、**表格区域**、**公式检测区域** 等，后续在裁剪图上跑 OCR / 表格结构 / 公式识别。
3. **坐标统一**：`MagicModel` 将 `poly` 按渲染 **scale** 转回 PDF 页面坐标系的 **`bbox` [x0,y0,x1,y1]**，并做置信度过滤、高 IoU 去重、图/表重叠修正等。
4. **文本与框对齐**：`fill_spans_in_blocks` 等把 **span**（含 `bbox`、`content`、`type`）填入 **block**；阅读顺序由 **`sort_blocks_by_bbox`** 基于行/块几何关系计算 **`index`**。
5. **Markdown 生成**：**不**从 bbox 直接「渲染」md；而是对排好序的 **`para_blocks`** 遍历，按 `BlockType` 调用 **`merge_para_with_text`** 拼接字符串；表格优先用 span 内 **`html`**，图片用 **`![](path)`**。

---

## 2. 端到端数据流（Pipeline）

```
PDF 页 → 渲染图像(scale) + 可选 PDF 文字层 spans
    → DocLayout YOLO → layout_res（poly, category_id, score）
    → [可选] 公式 MFD/MFR 结果合并进 layout_res
    → get_res_list_from_layout_res → OCR 区 / 表区 / 公式 bbox
    → 各子模型在 crop 上识别 → 与 MagicModel 布局对齐
    → page_model_info_to_page_info：
         prepare_block_bboxes → span 过滤/填充 → fill_spans_in_blocks
         → sort_blocks_by_bbox → make_page_info_dict
    → result_to_middle_json：para_split、跨页表合并、可选 LLM 标题等
    → union_make(pdf_info, mode, img_dir)
         → make_blocks_to_markdown → 最终 .md 字符串
```

---

## 3. 布局检测与 BBox：模块与职责

### 3.1 DocLayout YOLO（版面元素检测）

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/model/layout/doclayoutyolo.py` |
| **类** | `DocLayoutYOLOModel` |
| **输出结构** | 列表元素含 `category_id`、`score`、`poly`（8 个整数坐标） |
| **关键方法** | `_parse_prediction`：从 `prediction.boxes.xyxy/conf/cls` 构造上述字典；`predict` / `batch_predict` 调 YOLO |

**调用位置**：`mineru/backend/pipeline/batch_analyze.py` 中 `BatchAnalyze.__call__` 对每页 PIL 图执行 `self.model.layout_model.batch_predict(...)`。

### 3.2 布局结果拆分（OCR / 表 / 公式）

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/utils/model_utils.py` |
| **函数** | `get_res_list_from_layout_res(layout_res, ...)` |
| **作用** | 按 `category_id` 分类：公式区(13,14)→`single_page_mfdetrec_res`；OCR 相关(0,2,4,6,7,3 等)→`ocr_res_list`；表(5)→`table_res_list`；并对表格做 IoU 合并、嵌套过滤、重叠块删除，同时从 `layout_res` 中剔除被丢掉的框 |

Agent 若用自研布局模型，需保持 **同样的语义拆分**（哪些 id 走全文 OCR、哪些走表结构、哪些走公式）。

### 3.3 Poly → BBox 与布局后处理

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/backend/pipeline/pipeline_magic_model.py` |
| **类** | `MagicModel` |
| **初始化顺序** | `__fix_axis`（poly/scale→bbox）→ 低分过滤 → 高 IoU 低分删除 → footnote 修正 → 图/表 body 重叠合并等 |
| **坐标** | `bbox = [int(x0/s), int(y0/s), int(x1/s), int(y1/s)]`，与 PDF 页尺寸一致 |

### 3.4 PDF 文字层（非 OCR 模式下的 span/bbox）

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/utils/pdf_text_tool.py` |
| **函数** | `get_page(page, ...)` |
| **流程** | `get_chars` → `get_spans` → `get_lines` → `assign_scripts` → `get_blocks`，得到带 bbox 的文本块 |

与布局框的融合、过滤在 `model_json_to_middle_json.page_model_info_to_page_info` 中与 OCR spans 同一套逻辑处理（如 `remove_outside_spans`、`txt_spans_extract` 等）。

### 3.5 阅读顺序（BBox 排序）

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/utils/block_sort.py` |
| **函数** | `sort_blocks_by_bbox(blocks, page_w, page_h, footnote_blocks)` |
| **要点** | 估算行高 → `sort_lines_by_model` → `cal_block_index` 赋 `index` → `revert_group_blocks` → 按 `index` 排序；图/表组内子块再按 `index` 排序 |

Markdown 段落顺序 **依赖** 此排序结果，而非检测框的原始列表顺序。

### 3.6 单页结构化入口

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/backend/pipeline/model_json_to_middle_json.py` |
| **函数** | `page_model_info_to_page_info(...)` |
| **关键步骤** | 构造 `MagicModel` → 取各类 blocks → `prepare_block_bboxes` → span 裁剪/去重叠 → `fill_spans_in_blocks` → `fix_block_spans` → **`sort_blocks_by_bbox`** → `make_page_info_dict` |

全文档级：`result_to_middle_json` 中 **`para_split`**、**`cross_page_table_merge`**、可选 **`llm_aided_title`**，再输出给 Markdown 层使用的 `pdf_info`（含每页 `para_blocks`）。

### 3.7 可视化（非核心逻辑）

| 文件 | 说明 |
|------|------|
| `mineru/utils/draw_bbox.py` | `draw_layout_bbox` 等：把已有结构画到 PDF，便于调试，不参与识别与 md 生成 |

---

## 4. Markdown 生成逻辑

### 4.1 写出入口

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/cli/common.py` |
| **函数** | `_process_output` |
| **行为** | `f_dump_md` 为真时：`pipeline_union_make`（pipeline）或 `vlm_union_make`（vlm），传入 `pdf_info`、`MakeMode`、`image_dir`，写入 `{name}.md` |

### 4.2 内容与拼接

| 项目 | 说明 |
|------|------|
| **文件** | `mineru/backend/pipeline/pipeline_middle_json_mkcontent.py` |
| **函数** | `union_make` → 逐页 `make_blocks_to_markdown(para_blocks, ...)` → `'\n\n'.join` |
| **make_blocks_to_markdown** | 按 `BlockType` 分支：`TEXT`/`LIST`/`INDEX` → `merge_para_with_text`；`TITLE` → `#` 级标题 + 文本；`INTERLINE_EQUATION` → LaTeX 或公式图；`IMAGE`/`TABLE` → 按子块类型拼 caption/body/footnote，表体优先 `span['html']`，否则 `![](...)` |
| **merge_para_with_text** | 遍历 `lines` → `spans`，按 `ContentType` 处理：`TEXT`（转义 md）、`INLINE_EQUATION`、`INTERLINE_EQUATION`（可配置 `$$`/`$` 分隔符），并结合 `detect_lang` 做 CJK 与西文空格/连字符规则 |

**依赖的数据形状**：`para_block` 必须已有 **`lines[].spans[]`** 及 **`type`/`content`/可选 `html`/`image_path`**；BBox 在此阶段主要用于 **已完成** 的排序与切块，**不再**参与像素级计算。

---

## 5. VLM 后端差异（简述）

| 项目 | 说明 |
|------|------|
| **Markdown** | `mineru/backend/vlm/vlm_middle_json_mkcontent.py`：`mk_blocks_to_markdown`、`union_make`，结构与 pipeline 版类似 |
| **中间 JSON** | `mineru/backend/vlm/model_output_to_middle_json.py` 等：块来源为大模型解析，而非 DocLayout YOLO + 上述 OCR 流水线 |

若目标项目是「PaddleOCR + 自研布局」，应对齐 **Pipeline** 路径而非 VLM 路径。

---

## 6. 关键文件索引表

| 环节 | 路径 |
|------|------|
| 布局 YOLO | `mineru/model/layout/doclayoutyolo.py` |
| 批推理编排（布局+公式+表 OCR 等） | `mineru/backend/pipeline/batch_analyze.py` |
| 布局框按类别拆分 | `mineru/utils/model_utils.py` → `get_res_list_from_layout_res` |
| 布局后处理与 bbox | `mineru/backend/pipeline/pipeline_magic_model.py` |
| 单页 → page_info | `mineru/backend/pipeline/model_json_to_middle_json.py` |
| 阅读顺序 | `mineru/utils/block_sort.py` |
| PDF 文字层 | `mineru/utils/pdf_text_tool.py` |
| Markdown 生成 | `mineru/backend/pipeline/pipeline_middle_json_mkcontent.py` |
| CLI 写 md | `mineru/cli/common.py` → `_process_output` |
| 画框调试 | `mineru/utils/draw_bbox.py` |

---

## 7. 对「PaddleOCR 应用优化」的映射建议（给实现 Agent）

以下将 MinerU 概念映射到常见 **PaddleOCR det/rec** 流水线，便于对照实现或优化。

1. **布局阶段**  
   - MinerU：DocLayout YOLO 出 **类别 + poly**。  
   - 对照：可用 PP-Structure、自训检测头、或 PaddleOCR 版面模型；输出需能映射到 **「全文 OCR 区 / 表格区 / 公式区」** 三类（或更细），与 `get_res_list_from_layout_res` 的拆分思想一致。

2. **OCR 阶段**  
   - MinerU：在布局框内或表格 crop 上跑 DB 类检测 + CRNN 识别（见 `batch_analyze` 表相关与 `AtomicModel.OCR`）。  
   - 对照：PaddleOCR `det`+`rec` 的 **box 应对齐到与 PDF/页面同一坐标系**（注意 scale）；表格可先 det 单元格再 rec，或走独立表格结构模型（MinerU 用 Wireless/Wired 表模型 + OCR）。

3. **结构化中间层**  
   - 建议实现与 MinerU 类似的 **block → lines → spans** 树，每个 span 含 **`bbox`、`type`、`content`**，表格 span 额外 **`html`**。  
   - **阅读顺序**不要沿用检测框原始顺序，应实现类似 **`sort_blocks_by_bbox`** 的几何排序，再生成 Markdown。

4. **Markdown 阶段**  
   - 直接参考 `make_blocks_to_markdown` / `merge_para_with_text` 的 **类型分支与字符串规则**（标题 `#`、公式分隔符、图片链接、表格 HTML 嵌入），可减少重复造轮子。

5. **与 MinerU 的差异边界**  
   - 类别 ID、具体模型文件名、环境变量等与仓库强相关；迁移时以 **数据结构与处理阶段** 为准，不必复刻同一组 `category_id` 数字。

---

## 8. 版本与维护

- 本文描述基于当前 MinerU 仓库源码结构梳理；若上游重构文件路径或函数名，请以代码为准。  
- 建议在引用项目中注明：「逻辑参考 MinerU `docs/zh/reference/mineru_pipeline_layout_to_markdown.md` 及对应源码路径」。

---

## 9. 当前项目中的落地映射（PaddleOCR API 版）

当前项目 `homework-grader` 已按 MinerU 的后处理思路对 `PaddleOCR-VL` 结果做了一轮落地改造，重点不在替换模型，而在补齐“块清洗 -> 阅读顺序 -> 候选组装 -> 文本对齐”这条链路。

### 9.1 模块对应关系

| MinerU 思路 | 当前项目落点 |
|------|------|
| `prepare_block_bboxes`：先清洗 block | `homework-grader/backend/modules/layout_paddle_cloud.py` 中 `_clean_blocks()`：过滤页脚、过小噪声块、高 IoU/高重叠重复块 |
| `sort_blocks_by_bbox`：先建立阅读顺序 | `layout_paddle_cloud.py` 中 `_assign_text_reading_order()`：先对 text/title/vertical_text 建阅读序，再让 visual 后挂 |
| `fill_spans_in_blocks`：统一 block 与内容归属 | 当前项目用“page-level 大题候选 + layout_blocks”代替，候选由 `_build_major_question_candidates()` 构造 |
| `revert_group_blocks`：图、caption、footnote 成组 | `layout_paddle_cloud.py` 中 `_attach_visual_blocks()` + `_reassign_captioned_visuals()` |
| `para_split`：段落层再输出 markdown | 业务上不再用整页 markdown 拆题；单题正文由合成题图视觉提取（见 `pipeline._process_question`） |

### 9.2 当前项目新的 Paddle pipeline

```mermaid
flowchart TD
    paddleApi[PaddleLayoutParsingAPI] --> rawBlocks[RawBlocks]
    rawBlocks --> cleanBlocks[CleanBlocks]
    cleanBlocks --> textOrder[AssignTextReadingOrder]
    textOrder --> questionCandidates[BuildMajorQuestionCandidates]
    questionCandidates --> visualAttach[AttachVisualBlocks]
    visualAttach --> captionFix[CaptionBasedReassign]
    captionFix --> normalizeQuestions[NormalizeQuestions]
    normalizeQuestions --> imageAssemble[AssembleQuestionImage]
    imageAssemble --> visionExtract[VisionExtractPerQuestion]
```

### 9.3 与旧实现相比的关键变化

1. 旧实现主要依赖“题号正则 + `_merge_adjacent()` 几何兜底”，现在先把文本阅读流和视觉块拆开，并且只按大题题号切 page-level 候选，避免把 `(1)(2)(3)` 误拆成独立题。
2. 布局阶段题号仍可用 `question_numbering.py`；题干文本不再依赖整页 markdown 分段。
3. 旧的 `assemble_question_image()` 更偏向碎片纵向拼接；现在优先保留题级 bbox 裁图，在覆盖率不足时再退回多块拼接。
4. 新调试链路新增 `02a_clean_blocks.*` 与 `02b_ordered_text_blocks.*`，可直接观察问题是出在清洗、阅读顺序还是大题候选组装。
5. 配图尽量在 `layout_paddle_cloud` 阶段通过几何挂接到大题候选；题干与手写答案以单题图视觉提取为准。

### 9.4 仍保留的边界

- 当前实现借鉴了 MinerU 的“分层后处理”思想，但尚未引入类似 LayoutReader 的学习式阅读顺序模型，阅读顺序仍是几何启发式版本。
- 当前项目仍以“题目候选”作为核心中间层，没有完全复制 MinerU 的 `block -> lines -> spans` 树；这样更适合现有试卷拆题业务，但多栏复杂文档的泛化能力会弱于完整 MinerU pipeline。
