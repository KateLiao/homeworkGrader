# 知识网络产物使用指南（数学）

本文档说明 `output/math` 下各类产物文件的定位、用途和推荐用法，作为后续开发与运营的统一参考。

## 一、核心文件（优先使用）

### 1) `output/math/knowledge_network_full.json`

- **定位**：知识网络主入口（完整图）。
- **内容**：
  - `nodes`：节点（`NODE` / `KNOWLEDGE_POINT` / `TESTING_POINT`）。
  - `edges`：关系边（`CONTAINS` / `ORDER` / `PREREQ`）。
- **适用场景**：
  - 图谱可视化展示；
  - 节点关系查询（上下游、邻接）；
  - 学习路径、依赖推理；
  - 推荐系统的图结构输入。

> 若只能接入一个文件，优先接入该文件。

### 2) `output/math/graph.json`

- **定位**：基础结构图（不含先修边）。
- **内容**：`nodes + CONTAINS + ORDER`。
- **适用场景**：
  - 仅做目录树/层级浏览；
  - 不需要先修推理的轻量场景；
  - 前端初始化结构展示。

### 3) `output/math/mappings/chapter_to_nodes.json`

- **定位**：章节到节点的映射主表。
- **关键字段**：
  - `main_kp_ids`
  - `related_kp_ids`
  - `testing_point_ids`
  - `all_node_ids`
- **适用场景**：
  - 教材章节页联动知识点；
  - 章节覆盖分析；
  - 章节学习清单构建。

### 4) `output/math/mappings/keypoint_to_chapter.json`

- **定位**：知识点到章节的反向映射主表。
- **适用场景**：
  - 知识点反查教材位置；
  - 从知识点跳转到章节；
  - 复习章节推荐。

### 5) `output/math/prereq/prereq_edges_final.json`

- **定位**：最终可用先修边。
- **适用场景**：
  - 学习顺序规划；
  - 前置知识检测；
  - 薄弱点补链路推荐。

## 二、辅助与质检文件

### `output/math/mappings/flattened_sections.json`

- 章节维度字典（`chapter_id -> 标题/年级/册别`）。
- 常用于服务端 join 映射结果、补齐元信息。

### `output/math/mappings/overrides.json`

- 人工修正规则文件（覆盖自动映射）。
- 用于长期维护映射精度与补齐边缘知识点。

### `output/math/prereq/prereq_edges_review_needed.csv`

- 先修关系待复核清单（教研审核用）。
- 不是运行时主数据。

### `output/math/reports/coverage_report.json`

- 构建质量报告（覆盖率、未映射数、来源分布等）。
- 用于回归检查与版本验收。

### `output/math/reports/granularity_policy.json`

- 前端展示粒度策略说明（例如 `TESTING_POINT` 展示策略）。
- 用于 UI 行为解释与配置对齐。

## 三、按业务场景选型

### 场景 A：知识图谱前端

- 必选：`knowledge_network_full.json`
- 可选：`keypoint_to_chapter.json`、`chapter_to_nodes.json`

### 场景 B：教材章节学习页

- 必选：`chapter_to_nodes.json`、`flattened_sections.json`
- 可选：`prereq_edges_final.json`

### 场景 C：知识点详情页

- 必选：`knowledge_network_full.json`、`keypoint_to_chapter.json`
- 可选：`prereq_edges_final.json`

### 场景 D：学习路径 / 推荐系统

- 建议组合：
  - `knowledge_network_full.json`
  - `prereq_edges_final.json`
  - `keypoint_to_chapter.json`
  - `chapter_to_nodes.json`

## 四、推荐的数据流（从查询到展示）

1. 输入 `kp_id`（或 `chapter_id`）。
2. 从映射表取目标集合：
   - 章节入口：`chapter_to_nodes.json`
   - 知识点入口：`keypoint_to_chapter.json`
3. 从 `knowledge_network_full.json` 拉取关联节点与关系。
4. 从 `prereq_edges_final.json` 叠加先修路径。
5. 用 `flattened_sections.json` 补齐章节标题与元信息。

## 五、维护建议

- 每次重建后先看 `coverage_report.json`，确认覆盖率与未映射数量。
- 映射误差优先通过 `overrides.json` 修正，再考虑调整规则或模型参数。
- 线上服务建议固定读取同一批次产物，避免跨批次混读。

