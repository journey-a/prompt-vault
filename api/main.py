"""FastAPI 服务：提示词库的 CRUD + 语义检索 + 智能增强。

安全模型：
- 配置 API_TOKEN 时，所有 /api/* 接口要求 Authorization: Bearer <token>
- 未配置 token 时仅允许本机回环访问（127.0.0.1 / localhost），防止误部署裸奔
- CORS 默认只放行本机 Streamlit，可通过 CORS_ORIGINS 覆盖
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.bm25_index import BM25Index
from core.config import CHROMA_DIR, DB_PATH, DATA_DIR
from core.embeddings import HybridEmbedder
from core.factory import build_vector_store
from core.hybrid_search import _config as rrf_config, rrf_fuse
from core.intelligence import Intelligence
from core.models import (
    AdoptionEvent,
    PromptCreate,
    PromptEntry,
    PromptUpdate,
    SearchHit,
    Task,
)
from core.store import PromptStore

DATA_DIR.mkdir(parents=True, exist_ok=True)
store = PromptStore(DB_PATH)
embedder = HybridEmbedder()
vectors = build_vector_store(CHROMA_DIR, embedder)
bm25 = BM25Index()
intelligence = Intelligence()
entries_at_start = store.list()
vectors.sync_all(entries_at_start)
bm25.sync_all(entries_at_start)

API_TOKEN = os.getenv("API_TOKEN", "").strip()
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8501,http://localhost:8501").split(",")
    if o.strip()
]
BACKEND_NAME = type(vectors).__name__
RRF_K, RRF_W_DENSE, RRF_W_BM25 = rrf_config()
logger = logging.getLogger("prompt_vault.api")


def sync_indexes(response: Response) -> None:
    """从 SQLite 校准派生索引；失败时降级，不推翻已提交的数据库写入。

    全量指纹同步也能补偿此前失败的条目；后续写操作或服务重启都会重试。
    """
    try:
        entries = store.list()
        vectors.sync_all(entries)
        bm25.sync_all(entries)
    except Exception:
        logger.exception("提示词已写入 SQLite，但索引同步失败，将标记降级并等待后续补偿")
        response.headers["X-Index-Status"] = "degraded"

# 配了 token 就关掉 /docs 与 /openapi.json：它们不在 /api 前缀下，中间件管不到，
# 留着等于把全部接口结构匿名公开。
docs_kwargs = (
    {"docs_url": None, "redoc_url": None, "openapi_url": None} if API_TOKEN else {}
)
app = FastAPI(title="提示词库 API", version="1.1.0", **docs_kwargs)

# 静态前端挂到 /app：与 API 同源，不用为它单独放开 CORS
WEB_DIR = ROOT / "web"
if WEB_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


@app.middleware("http")
async def guard(request: Request, call_next):
    """鉴权 + 本机白名单：token 优先，无 token 时限制来源 IP。"""
    path = request.url.path
    if path.startswith("/api"):
        if API_TOKEN:
            auth = request.headers.get("Authorization", "")
            if auth != f"Bearer {API_TOKEN}":
                return Response(
                    content='{"detail":"需要 Bearer token"}',
                    status_code=401,
                    media_type="application/json",
                )
        else:
            host = request.client.host if request.client else ""
            if host not in {"127.0.0.1", "::1", "localhost"}:
                return Response(
                    content='{"detail":"未配置 API_TOKEN，仅允许本机访问"}',
                    status_code=403,
                    media_type="application/json",
                )
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=50)


class SuggestRequest(BaseModel):
    name: str = ""
    content: str = Field("", max_length=8000)
    scenario: str = ""
    tags: List[str] = []
    variables: List[str] = []


class ImportRequest(BaseModel):
    items: List[dict] = Field(..., min_length=1, max_length=1000)


class UseRequest(BaseModel):
    """采用一条提示词。

    query 是当时用于检索的原始输入——它是"什么场景下选了哪个变体"的上下文，
    只累加计数会丢掉这条信息，也就丢掉了后续调整排序权重的依据。
    """

    query: str = ""


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "vector_backend": BACKEND_NAME,
        "auth": "token" if API_TOKEN else "localhost-only",
        "embedding": embedder.describe(),
        "intelligence": intelligence.describe(),
        "retrieval": {
            "fusion": "rrf" if bm25.enabled else "dense-only",
            "bm25_enabled": bm25.enabled,
            "bm25_docs": bm25.count,
            "rrf_k": RRF_K,
            "weights": {"dense": RRF_W_DENSE, "bm25": RRF_W_BM25},
        },
        "count": store.count(),
        "tasks": len(store.list_tasks()),
    }


@app.get("/api/tasks", response_model=List[Task])
def list_tasks():
    """任务列表：组标题和变体数都从这里来。"""
    return store.list_tasks()


@app.get("/api/tasks/{task_id}/prompts", response_model=List[PromptEntry])
def prompts_of_task(task_id: str):
    if store.get_task(task_id) is None:
        raise HTTPException(404, "任务不存在")
    return store.by_task(task_id)


@app.get("/api/events", response_model=List[AdoptionEvent])
def list_events(limit: int = 50):
    """采用事件流：usage_count 的原始记录，可按 entry 追溯上下文。"""
    return store.list_events(limit=max(1, min(limit, 500)))


@app.get("/api/prompts", response_model=List[PromptEntry])
def list_prompts():
    return store.list()


@app.get("/api/prompts/{entry_id}", response_model=PromptEntry)
def get_prompt(entry_id: str):
    entry = store.get(entry_id)
    if not entry:
        raise HTTPException(404, "提示词不存在")
    return entry


@app.post("/api/prompts", response_model=PromptEntry, status_code=201)
def create_prompt(data: PromptCreate, response: Response):
    try:
        entry = store.create(data)
    except ValueError as exc:
        # 同一任务下变体名重复：这是业务冲突，返回 409 而不是 500
        raise HTTPException(409, str(exc)) from exc
    sync_indexes(response)
    return entry


@app.put("/api/prompts/{entry_id}", response_model=PromptEntry)
def update_prompt(entry_id: str, patch: PromptUpdate, response: Response):
    try:
        entry = store.update(entry_id, patch)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not entry:
        raise HTTPException(404, "提示词不存在")
    sync_indexes(response)
    return entry


@app.delete("/api/prompts/{entry_id}", status_code=204)
def delete_prompt(entry_id: str):
    if not store.delete(entry_id):
        raise HTTPException(404, "提示词不存在")
    response = Response(status_code=204)
    sync_indexes(response)
    return response


@app.post("/api/prompts/{entry_id}/use")
def use_prompt(entry_id: str, req: UseRequest | None = None):
    """采用一条提示词，记一条事件而不是简单 +1。"""
    entry = store.get(entry_id)
    if entry is None:
        raise HTTPException(404, "提示词不存在")
    event = store.record_event(entry_id, query=(req.query if req else ""), action="adopt")
    return {
        "ok": True,
        "entry_id": entry_id,
        "task_id": entry.task_id,
        "variant": entry.variant,
        "usage_count": store.get(entry_id).usage_count,
        "event_id": event.id,
    }


@app.post("/api/search", response_model=List[SearchHit])
def search(req: SearchRequest):
    """双路召回 + RRF 融合。

    dense 路抓语义相近，bm25 路抓字面精确命中；两路各取 recall_k 条候选，
    再按名次融合。BM25 关闭时退化为单路 dense，排序不变。
    """
    query = req.query.strip()
    if not query:
        return []
    # 多取一些候选再融合：RRF 的名次只在候选集内有效，取太少会丢失重排空间
    recall_k = max(req.top_k * 3, 10)
    dense_hits = vectors.search(query, recall_k)
    bm25_hits = bm25.search(query, recall_k)
    active = ("dense", "bm25") if bm25.enabled else ("dense",)
    fused = rrf_fuse(dense_hits, bm25_hits, req.top_k, active_routes=active)

    # 只按 id 批量取命中条目，不做全表扫描
    entries = store.get_many([hit.id for hit in fused])
    index = {e.id: e for e in entries}
    return [
        SearchHit(
            id=hit.id,
            name=index[hit.id].name,
            scenario=index[hit.id].scenario,
            score=hit.display_score,
            entry=index[hit.id],
            sources=hit.sources,
            dense_rank=hit.dense_rank,
            bm25_rank=hit.bm25_rank,
        )
        for hit in fused
        if hit.id in index
    ]


@app.post("/api/suggest")
def suggest(req: SuggestRequest):
    return intelligence.suggest(req.model_dump())


@app.post("/api/import")
def import_prompts(req: ImportRequest, response: Response):
    created, errors = store.import_many(req.items)
    sync_indexes(response)
    return {"created": created, "skipped": len(req.items) - created - len(errors), "errors": errors}


@app.get("/api/tags")
def list_tags():
    """返回所有标签及其出现次数，供录入页做「选已有标签」用。"""
    entries = store.list()
    counts: dict[str, int] = {}
    for e in entries:
        for t in e.tags:
            counts[t] = counts.get(t, 0) + 1
    # 按出现次数降序，同类标签（如五个 category）排前面方便选
    return [
        {"tag": t, "count": n}
        for t, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    ]


@app.get("/api/stats")
def stats():
    return store.stats()


@app.get("/api/export")
def export_markdown():
    content = store.export_markdown()
    return Response(
        content=content.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="prompts.md"'},
    )
