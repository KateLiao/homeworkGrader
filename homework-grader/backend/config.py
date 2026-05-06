import os
from pathlib import Path
from dotenv import load_dotenv

# 路径（先于 load_dotenv，便于向上层目录加载 .env）
BASE_DIR = Path(__file__).resolve().parent
# 先加载 homework-grader/.env，再加载 backend/.env（后者覆盖同名键）
load_dotenv(BASE_DIR.parent / ".env")
load_dotenv(BASE_DIR / ".env", override=True)

# ── 路径 ────────────────────────────────────────────────────────────────────
STORAGE_DIR = BASE_DIR / "storage"
TASKS_DIR = STORAGE_DIR / "tasks"
IMAGES_DIR = STORAGE_DIR / "images"
LAYOUT_DEBUG_DIR = STORAGE_DIR / "layout_debug"
MARKDOWN_ASSETS_DIR = STORAGE_DIR / "markdown_assets"

TASKS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LAYOUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
MARKDOWN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# ── OpenAI / DashScope ──────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
OPENAI_MODEL_VISION = os.getenv("OPENAI_MODEL_VISION", "qwen-vl-max")
OPENAI_MODEL_TEXT = os.getenv("OPENAI_MODEL_TEXT", "qwen-max")

# ── PaddleOCR-VL Cloud ──────────────────────────────────────────────────────
PADDLE_CLOUD_API_URL = os.getenv(
    "PADDLE_CLOUD_API_URL",
    "https://kcvaq3k2x0wcmfk4.aistudio-app.com/layout-parsing",
)
PADDLE_CLOUD_TOKEN = os.getenv("PADDLE_CLOUD_TOKEN", "")

# ── 图像处理参数 ──────────────────────────────────────────────────────────────
MIN_QUESTION_AREA_RATIO = 0.002    # 最小题目区域占图像面积的比例
MAX_QUESTION_AREA_RATIO = 0.80    # 最大题目区域占图像面积的比例
MIN_ASPECT_RATIO = 0.1            # 最小宽高比
MAX_ASPECT_RATIO = 30.0           # 最大宽高比
MERGE_DISTANCE = 30               # 相近区域合并距离（像素）

# ── LLM 参数 ─────────────────────────────────────────────────────────────────
LLM_MAX_RETRIES = 3
LLM_TIMEOUT = 60
QUESTION_CONCURRENCY = int(os.getenv("QUESTION_CONCURRENCY", "3"))
PRE_SOLVE_CONCURRENCY = int(os.getenv("PRE_SOLVE_CONCURRENCY", "2"))
GRADE_CONCURRENCY = int(os.getenv("GRADE_CONCURRENCY", "2"))
STREAM_HEARTBEAT_SECONDS = int(os.getenv("STREAM_HEARTBEAT_SECONDS", "10"))

# ── 版面检测策略路由 ──────────────────────────────────────────────────────────
# 可选值：
#   "paddle_cloud" PaddleOCR-VL-1.5 云端版面分析，失败后降级至多模态
#   "multimodal"   直接调用多模态大模型整页拆题（推荐的兜底路径）
LAYOUT_BACKEND = os.getenv("LAYOUT_BACKEND", "paddle_cloud")

# 版面分析置信度阈值，低于此值的候选框丢弃
LAYOUT_SCORE_THRESHOLD = float(os.getenv("LAYOUT_SCORE_THRESHOLD", "0.5"))
LAYOUT_BLOCK_HIGH_IOU = float(os.getenv("LAYOUT_BLOCK_HIGH_IOU", "0.75"))
LAYOUT_BLOCK_OVERLAP_RATIO = float(os.getenv("LAYOUT_BLOCK_OVERLAP_RATIO", "0.72"))
LAYOUT_FOOTER_MIN_Y_RATIO = float(os.getenv("LAYOUT_FOOTER_MIN_Y_RATIO", "0.72"))
LAYOUT_CANDIDATE_GAP_LINES = float(os.getenv("LAYOUT_CANDIDATE_GAP_LINES", "2.4"))
# 已废弃：仅保留读环境变量以免旧部署报错；合成题图逻辑改为 LAYOUT_SYNTHESIS_*。
LAYOUT_PRIMARY_BBOX_COVERAGE = float(os.getenv("LAYOUT_PRIMARY_BBOX_COVERAGE", "0.58"))
# layout_blocks 面积之和占大题 bbox 的比例低于此值时，竖向拼接会漏掉未分块区域，改用整题 bbox 裁图。
LAYOUT_SYNTHESIS_MIN_COVERAGE = float(os.getenv("LAYOUT_SYNTHESIS_MIN_COVERAGE", "0.72"))
# 块面积之和相对 bbox 超过此值视为块之间大量重叠，竖拼易重复/错位，改用 bbox。
LAYOUT_SYNTHESIS_MAX_SUM_COVERAGE = float(os.getenv("LAYOUT_SYNTHESIS_MAX_SUM_COVERAGE", "1.12"))

# 期望最少题目数，低于此值触发降级策略
MIN_QUESTIONS_EXPECTED = int(os.getenv("MIN_QUESTIONS_EXPECTED", "2"))

# 非题目内容过滤（章节标题、练习分类标题等）
ENABLE_NON_QUESTION_FILTER = os.getenv("ENABLE_NON_QUESTION_FILTER", "true").lower() in {
    "1", "true", "yes", "on"
}

# 多模态整页拆题最大 token 数（越大越准，越贵）
MM_RECOVER_MAX_TOKENS = int(os.getenv("MM_RECOVER_MAX_TOKENS", "4000"))

# ── 跨页题归并 ────────────────────────────────────────────────────────────────
ENABLE_CROSS_PAGE_MERGE = os.getenv("ENABLE_CROSS_PAGE_MERGE", "true").lower() in {
    "1", "true", "yes", "on"
}
CROSS_PAGE_BOTTOM_RATIO = float(os.getenv("CROSS_PAGE_BOTTOM_RATIO", "0.88"))
CROSS_PAGE_TOP_RATIO = float(os.getenv("CROSS_PAGE_TOP_RATIO", "0.12"))
CROSS_PAGE_X_OVERLAP_RATIO = float(os.getenv("CROSS_PAGE_X_OVERLAP_RATIO", "0.55"))
CROSS_PAGE_STITCH_GAP_PX = int(os.getenv("CROSS_PAGE_STITCH_GAP_PX", "18"))
CROSS_PAGE_MERGE_MAX_TOKENS = int(os.getenv("CROSS_PAGE_MERGE_MAX_TOKENS", "500"))
CROSS_PAGE_MIN_CONFIDENCE = float(os.getenv("CROSS_PAGE_MIN_CONFIDENCE", "0.60"))

# ── 缺图题示意图补配 ────────────────────────────────────────────────────────────
FIGURE_CONTEXT_WINDOW = int(os.getenv("FIGURE_CONTEXT_WINDOW", "3"))
FIGURE_RESOLUTION_MAX_CANDIDATES = int(os.getenv("FIGURE_RESOLUTION_MAX_CANDIDATES", "4"))
FIGURE_RESOLUTION_MAX_TOKENS = int(os.getenv("FIGURE_RESOLUTION_MAX_TOKENS", "700"))
FIGURE_RESOLUTION_MIN_CONFIDENCE = float(os.getenv("FIGURE_RESOLUTION_MIN_CONFIDENCE", "0.62"))

