"""
FastAPI 主入口
提供文件上传、任务查询等 REST API
"""
import json
import logging
import threading
import uuid
from pathlib import Path
from queue import Empty

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import config
import pipeline
from modules.task_events import subscribe, unsubscribe

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# 降低第三方库的日志噪声，只看业务日志
for _noisy in ("uvicorn", "uvicorn.error", "uvicorn.access",
               "fastapi", "watchfiles", "httpx",
               "ppocr", "paddle", "PIL"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="作业批改 Demo API",
    description="端到端试卷批改系统：图片上传 → 题目检测 → OCR → LLM批改 → 报告",
    version="1.0.0",
)


@app.on_event("startup")
async def _startup_log():
    logger.info("=" * 60)
    logger.info("作业批改 API 启动")
    logger.info(f"  LAYOUT_BACKEND       = {config.LAYOUT_BACKEND}")
    logger.info(f"  MIN_QUESTIONS_EXPECTED = {config.MIN_QUESTIONS_EXPECTED}")
    logger.info(f"  MM_RECOVER_MAX_TOKENS= {config.MM_RECOVER_MAX_TOKENS}")
    logger.info(f"  PADDLE_CLOUD_API_URL = {config.PADDLE_CLOUD_API_URL}")
    logger.info(f"  PADDLE_CLOUD_TOKEN   = {bool(config.PADDLE_CLOUD_TOKEN)}")
    logger.info(f"  OPENAI_MODEL_VISION  = {config.OPENAI_MODEL_VISION}")
    logger.info(f"  OPENAI_MODEL_TEXT    = {config.OPENAI_MODEL_TEXT}")
    logger.info(f"  API_KEY 已设置        = {bool(config.OPENAI_API_KEY)}")
    logger.info("=" * 60)

# ── CORS（允许前端跨域访问）───────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 静态文件（前端页面）──────────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

# ── 允许的图片格式 ────────────────────────────────────────────────────────────
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


@app.get("/health", summary="健康检查（JSON）")
async def health():
    return {
        "message": "作业批改 Demo API 正常运行",
        "docs": "/docs",
        "frontend": "/app/" if FRONTEND_DIR.exists() else None,
    }


@app.get("/", summary="首页：有前端时跳转至 /app/")
async def root():
    if FRONTEND_DIR.exists():
        return RedirectResponse(url="/app/", status_code=302)
    return await health()


@app.post("/upload", summary="上传试卷图片，触发批改流程")
async def upload_image(files: list[UploadFile] = File(...)):
    """
    上传试卷图片，异步触发处理 Pipeline

    - 支持格式：JPG / PNG / WEBP
    - 最多 5 张图片，每张最大 10MB
    - 返回 task_id，用于后续查看 /result/{task_id}
    """
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传 1 张图片")
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="一次最多上传 5 张图片")

    image_payloads = []
    for file in files:
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件格式：{file.content_type}，请上传 JPG/PNG/WEBP 图片"
            )
        image_bytes = await file.read()
        if len(image_bytes) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail=f"文件 {file.filename} 过大，单张最大支持 10MB")
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail=f"文件 {file.filename} 为空")
        image_payloads.append({
            "bytes": image_bytes,
            "file_name": file.filename or "uploaded-image",
            "content_type": file.content_type,
        })

    # 创建任务
    task_id = str(uuid.uuid4())
    pipeline.create_task(task_id)
    logger.info(f"创建任务 {task_id}，图片数量：{len(image_payloads)}")

    # 后台线程异步处理（MVP阶段）
    def run():
        try:
            pipeline.run_pipeline(task_id, image_payloads)
        except Exception as e:
            logger.error(f"任务 {task_id} 处理失败: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()

    return JSONResponse({
        "task_id": task_id,
        "status": "processing",
        "message": f"任务已提交，请查看 /result/{task_id} 或 /result/{task_id}/stream",
        "source_image_count": len(image_payloads),
    })


@app.get("/result/{task_id}", summary="查询任务状态与结果")
async def get_result(task_id: str):
    """
    查询任务处理状态

    - status=processing：正在处理中
    - status=done：处理完成，返回完整结果
    - status=failed：处理失败
    """
    task = pipeline.load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")

    if task["status"] == "processing":
        return JSONResponse(pipeline.build_task_response(task, include_images=False))

    if task["status"] == "failed":
        return JSONResponse({
            "task_id": task_id,
            "status": "failed",
            "message": task.get("progress_msg", "处理失败"),
        }, status_code=500)

    return JSONResponse(pipeline.build_task_response(task, include_images=False))


@app.get("/result/{task_id}/detail", summary="获取含图像的完整任务详情")
async def get_detail(task_id: str):
    """
    获取含原图 base64 的完整任务详情（用于逐题展示）
    """
    task = pipeline.load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")

    return JSONResponse(pipeline.build_task_response(task, include_images=True))


@app.get("/result/{task_id}/stream", summary="SSE 流式获取任务进度与增量结果")
async def stream_result(task_id: str):
    task = pipeline.load_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")

    def encode_event(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def event_stream():
        subscriber = subscribe(task_id)
        try:
            current = pipeline.load_task(task_id)
            if current is not None:
                yield encode_event("snapshot", pipeline.build_task_response(current, include_images=True))

            while True:
                try:
                    message = subscriber.get(timeout=config.STREAM_HEARTBEAT_SECONDS)
                    yield encode_event(message["event"], message["data"])
                    if message["event"] in {"report_done", "task_failed"}:
                        break
                except Empty:
                    yield ": heartbeat\n\n"
        finally:
            unsubscribe(task_id, subscriber)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/tasks", summary="获取所有历史任务列表")
async def list_tasks():
    """获取所有历史任务列表"""
    tasks = pipeline.list_tasks()
    return JSONResponse({"tasks": tasks, "total": len(tasks)})


@app.delete("/tasks/{task_id}", summary="删除任务")
async def delete_task(task_id: str):
    """删除指定任务"""
    path = config.TASKS_DIR / f"{task_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="任务不存在")
    path.unlink()
    return {"message": "已删除"}
