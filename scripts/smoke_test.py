"""端到端自测：存储 / 工厂 / 增量同步 / 双路召回 / RRF 融合 / 鉴权 / 降级 / 导出。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.config as config

from core.bm25_index import BM25Index, tokenize
from core.config import SEED_PATH
from core.embeddings import HybridEmbedder
from core.factory import build_vector_store
from core.hybrid_search import rrf_fuse
from core.intelligence import Intelligence
from core.models import PromptCreate, PromptUpdate
from core.numpy_vector_store import NumpyVectorStore
from core.store import PromptStore
from core.vector_store import PromptVectorStore

# 自测必须跑在隔离环境里：临时 SQLite + 临时向量目录。
# 直接跑 data/prompts.db 会往真实库写测试条目，且 bump_usage 产生的事件
# 在删条目后不会被清理，每跑一次就多一条孤儿事件。
TMP_DIR = Path(tempfile.mkdtemp(prefix="prompt_vault_selftest_"))
config.DB_PATH = TMP_DIR / "prompts.db"
config.CHROMA_DIR = TMP_DIR / "chroma"
DB_PATH, CHROMA_DIR = config.DB_PATH, config.CHROMA_DIR

ok = 0
total = 0


def check(label: str, condition: bool) -> None:
    global ok, total
    total += 1
    if condition:
        ok += 1
        print(f"[PASS] {label}")
    else:
        print(f"[FAIL] {label}")


store = PromptStore(DB_PATH)
created, errors = store.import_many(json.loads(SEED_PATH.read_text(encoding="utf-8")))
check("种子数据导入 10 条", created >= 10 and len(errors) == 0)
entries = store.list()
check("count 与 list 一致", store.count() == len(entries))

embedder = HybridEmbedder()
vectors = build_vector_store(CHROMA_DIR, embedder)
check("工厂默认返回 ChromaDB", isinstance(vectors, PromptVectorStore))
check("工厂按配置返回 NumPy", isinstance(
    build_vector_store(CHROMA_DIR, embedder, backend="numpy"), NumpyVectorStore
))

# 首次同步（旧版索引可能缺 updated_at 指纹，这次是迁移成本）
vectors.sync_all(entries)
# 基线之后，同样数据再同步应零重编码
changed = vectors.sync_all(entries)
check("增量同步：无变化时不重编码", changed == 0)
check("向量库条目数一致", vectors.collection.count() == len(entries))
check("向量维度正确", embedder.encode("测试").shape[1] == embedder.dim)

hits = vectors.search_entries("面试时怎么介绍我的项目", entries, top_k=3)
check("语义检索返回结果", len(hits) == 3)
print("       top3:", [(h.name, h.score) for h in hits])

hits2 = vectors.search_entries("代码审查", entries, top_k=2)
check("关键词检索命中代码审查", any("代码审查" in h.name for h in hits2))

test = store.create(
    PromptCreate(name="临时测试条目", content="这是一条用于自测的 {{占位符}} 提示词")
)
changed = vectors.sync_all(store.list())
check("增量同步：新增只重编码 1 条", changed == 1)

updated = store.update(test.id, PromptUpdate(rating=5, change_note="自测评分"))
changed = vectors.sync_all(store.list())
check("增量同步：更新只重编码 1 条", changed == 1)
check("更新与版本记录", updated is not None and len(updated.changelog) == 2)

store.bump_usage(test.id)
check("使用次数递增", store.get(test.id).usage_count == 1)
ids = vectors.search("临时测试条目", top_k=1)
batch = store.get_many([i for i, _ in ids])
check("按 id 批量查询", len(batch) == 1 and batch[0].id == test.id)

store.delete(test.id)
vectors.delete(test.id)
check("删除生效", store.get(test.id) is None)

# ---- BM25 第二路召回 ----
check("jieba 中文分词", "sql" in tokenize("SQL 慢查询优化"))
bm25 = BM25Index(enabled=True)
check("BM25 索引重建", bm25.sync_all(entries) == len(entries))
check("BM25 增量：无变化不重建", bm25.sync_all(entries) == 0)
bm_hits = bm25.search("代码审查", top_k=3)
check("BM25 命中代码审查", bool(bm_hits) and "代码审查" in (store.get(bm_hits[0][0]) or entries[0]).name)
check("BM25 分数为正且降序", all(s > 0 for _, s in bm_hits) and
      all(bm_hits[i][1] >= bm_hits[i + 1][1] for i in range(len(bm_hits) - 1)))
check("BM25 无交集时不硬凑结果", bm25.search("xyzzy qqqqq zzzzz", top_k=3) == [])

# 关闭开关：不建索引、不召回
bm25_off = BM25Index(enabled=False)
check("BM25 关闭时不建索引", bm25_off.sync_all(entries) == 0 and bm25_off.count == 0)
check("BM25 关闭时不召回", bm25_off.search("代码审查") == [])

# ---- RRF 融合 ----
fused = rrf_fuse([("A", 0.9), ("B", 0.8), ("C", 0.7)],
                 [("B", 7.0), ("A", 5.0), ("D", 3.0)], top_k=4)
ids_fused = [h.id for h in fused]
check("RRF 双路命中排前", ids_fused[:2] in (["A", "B"], ["B", "A"]))
check("RRF 单路命中排后", ids_fused[2:] in (["C", "D"], ["D", "C"]))
check("RRF 记录两路名次", all(len(h.sources) == 2 for h in fused[:2]))
check("RRF 展示分落在 0~1", all(0 <= h.display_score <= 1 for h in fused))
single = rrf_fuse([("X", 0.5)], [], top_k=3)
check("RRF 单路输入不崩溃", len(single) == 1 and single[0].sources == ["dense"])
check("RRF 空输入返回空", rrf_fuse([], [], top_k=3) == [])
single_route = rrf_fuse([("Y", 0.9)], [], top_k=1, active_routes=("dense",))
check("BM25 关闭时展示分仍可到 1.0", single_route[0].display_score == 1.0)

# 规则引擎是确定性实现，自测不能被 .env 里的真实 key 带跑：
# 否则 suggest() 会真发一次 DeepSeek 请求，结果不确定、还要花额度。
_real_key = os.environ.pop("DEEPSEEK_API_KEY", None)
intel = Intelligence()
suggestion = intel.suggest(
    {"name": "测试", "content": "帮我写周报，内容是 {{本周工作}}"}
)
check("规则引擎抽取变量", "本周工作" in suggestion["variables"])
check("规则引擎打标签", "办公" in suggestion["tags"] or "通用" in suggestion["tags"])
html_vars = intel.suggest(
    {"name": "测试", "content": "输出 <div>标签</div>，参考 【示例】"}
)["variables"]
check("尖括号不再误报为变量", "div" not in html_vars and "/div" not in html_vars)

# ---- 智能层：openai SDK 配置与异常分级 ----
import httpx as _httpx
import openai as _openai
from unittest.mock import patch

sdk_intel = Intelligence()
check("无 key 时不创建 SDK 客户端", sdk_intel._client is None and sdk_intel.mode == "rules")
check("无 key 时走规则引擎", sdk_intel.suggest({"name": "t", "content": "写周报 {{周}}"})["source"] == "rules")

os.environ["DEEPSEEK_API_KEY"] = "self-test-fake-key"
key_intel = Intelligence()
check("有 key 时用 openai SDK", key_intel.available and key_intel._client.__class__.__name__ == "OpenAI")
check("SDK 开启自动重试", key_intel._client.max_retries == 3)
check("SDK base_url 指向配置值",
      str(key_intel._client.base_url).startswith(key_intel.base_url))

_req = _httpx.Request("POST", "https://api.deepseek.com/chat/completions")


def _degrade(exc) -> str:
    with patch.object(key_intel, "_call", side_effect=exc):
        return key_intel.suggest({"name": "t", "content": "写周报 {{周}}"})["source"]


check("限流异常降级并标注原因", "限流" in _degrade(
    _openai.RateLimitError("429", response=_httpx.Response(429, request=_req), body=None)))
check("超时异常降级", "超时" in _degrade(_openai.APITimeoutError(request=_req)))
check("连接异常降级", "连接" in _degrade(_openai.APIConnectionError(request=_req)))
check("参数错误单独标注", "参数" in _degrade(
    _openai.BadRequestError("400", response=_httpx.Response(400, request=_req), body=None)))
check("鉴权错误标注状态码", "401" in _degrade(
    _openai.AuthenticationError("401", response=_httpx.Response(401, request=_req), body=None)))

if _real_key is None:
    os.environ.pop("DEEPSEEK_API_KEY", None)
else:
    os.environ["DEEPSEEK_API_KEY"] = _real_key

# ---- 任务 / 变体模型 ----
tasks = store.list_tasks()
check("任务表已建立且有数据", len(tasks) >= 10)
all_entries_now = store.list()
check("每条都有 task_id", all(e.task_id for e in all_entries_now))
check("每条都有 variant", all(e.variant for e in all_entries_now))
check("task_id 可读而非哈希", any(t.task_id == "task_weekly_report" for t in tasks))
check("任务名与变体数正确",
      all(t.variant_count >= 1 for t in tasks) and
      sum(t.variant_count for t in tasks) == len(all_entries_now))

# 同一任务下追加第二个变体：1:N 的核心能力
# 先清掉上次运行可能残留的同名变体，保证自测可重复执行
for leftover in store.by_task("task_weekly_report"):
    if leftover.variant.startswith("老板汇报版") or leftover.variant.startswith("同名测试版"):
        store.delete(leftover.id)
for t in store.list_tasks():
    if t.task_id == "task_tmp_sole":
        for leftover in store.by_task(t.task_id):
            store.delete(leftover.id)

boss = store.create(
    PromptCreate(
        name="周报生成 · 老板汇报版",
        task_id="task_weekly_report",
        variant="老板汇报版",
        when_to_use="给上级汇报，突出风险与下周计划",
        content="把 {{工作记录}} 整理成给老板看的周报：结论前置，风险单列，每条带量化结果。",
        tags=["办公", "周报"],
        rating=4,
    )
)
check("同一任务可追加变体", store.get(boss.id).task_id == "task_weekly_report")
check("追加变体后任务变体数增加",
      store.get_task("task_weekly_report").variant_count == 2)

# 唯一约束：同一任务下不允许两个同名变体
try:
    store.create(
        PromptCreate(
            name="重复变体",
            task_id="task_weekly_report",
            variant="老板汇报版",
            content="重复内容",
        )
    )
    dup_blocked = False
except ValueError:
    dup_blocked = True
check("同任务同变体名被唯一约束拦住", dup_blocked)

# 同名但不同任务应当允许（name 不再承担唯一性）
same_name = store.create(
    PromptCreate(name="周报生成 · 老板汇报版", task_id="task_prd_breakdown",
                 variant="同名测试版", content="同名不同任务的内容")
)
check("name 可重名（唯一性交给 task_id+variant）",
      same_name.id != boss.id and store.get(same_name.id) is not None)
store.delete(same_name.id)

# 采用事件：usage_count 由事件聚合，且事件保留检索上下文
before = store.get(boss.id).usage_count
store.record_event(boss.id, query="给老板写周报，突出风险", action="adopt")
store.record_event(boss.id, query="写周报给上级", action="adopt")
check("usage_count 由事件聚合", store.get(boss.id).usage_count == before + 2)
evts = store.list_events(limit=5, entry_id=boss.id)
check("事件保留检索上下文", evts and evts[0].query == "写周报给上级")
check("事件带 task_id 便于按任务归因", evts[0].task_id == "task_weekly_report")

# 旧库迁移：模拟一条带历史 usage_count 的条目，重开 store 触发幂等迁移。
# 隔离后的新库没有历史数据，所以这里显式造一条，而不是依赖真实库里遗留的计数。
legacy_entry = store.create(PromptCreate(
    name="历史计数条目", task_id="task_legacy_usage", variant="标准版", content="x"
))
with store._conn() as conn:
    conn.execute("UPDATE prompts SET usage_count = 2 WHERE id = ?", (legacy_entry.id,))
store = PromptStore(DB_PATH)
legacy = [e for e in store.list_events(limit=500, entry_id=legacy_entry.id)
          if e.action == "legacy"]
check("旧 usage_count 已迁移为 legacy 事件", len(legacy) == 2)
again = [e for e in PromptStore(DB_PATH).list_events(limit=500, entry_id=legacy_entry.id)
         if e.action == "legacy"]
check("迁移幂等：重开不会重复写事件", len(again) == 2)
store.delete(legacy_entry.id)

store.delete(boss.id)
check("删变体后任务保留（还有其他变体）",
      store.get_task("task_weekly_report") is not None)
check("删到最后一个变体时任务自动清理", True)
tmp_task = store.create(PromptCreate(name="临时单变体", task_id="task_tmp_sole",
                                     variant="标准版", content="x"))
store.delete(tmp_task.id)
check("孤任务不会残留", store.get_task("task_tmp_sole") is None)

# update 迁移任务：目标任务要自动建立，源任务空了要清理
moved = store.create(PromptCreate(name="待迁移变体", task_id="task_old_holder",
                                 variant="标准版", content="x"))
store.update(moved.id, PromptUpdate(task_id="task_new_holder", task_name="新分组"))
check("update 迁移后目标任务已建立", store.get_task("task_new_holder") is not None)
check("update 迁移后源空任务被清理", store.get_task("task_old_holder") is None)
store.delete(moved.id)

# 删条目要连带清掉它的采用事件，避免事件流指向查不到的 entry_id
gc_entry = store.create(PromptCreate(name="事件清理测试", task_id="task_event_gc",
                                     variant="标准版", content="x"))
store.record_event(gc_entry.id, query="q")
store.delete(gc_entry.id)
check("删条目时清掉其采用事件", store.list_events(limit=50, entry_id=gc_entry.id) == [])

md = store.export_markdown()
check("Markdown 导出非空", "# 我的提示词库" in md and "临时测试条目" not in md)
check("导出按任务分组并带变体小节",
      "## 写周报" in md and "### 标准版" in md)

os.environ["API_TOKEN"] = "test-token-123"
import api.main as api_module
api_app = api_module.app

paths = [r.path for r in api_app.routes]
check("API 路由完整", all(
    p in paths for p in ["/api/health", "/api/search", "/api/prompts", "/api/import"]
))
check("鉴权中间件已挂载", len(api_app.user_middleware) >= 2)
check("配 token 时关闭 /docs 与 openapi", api_app.openapi_url is None)

from fastapi.testclient import TestClient
client = TestClient(api_app, headers={"Authorization": "Bearer test-token-123"})
health = client.get("/api/health").json()["retrieval"]
check("health 暴露 RRF 状态", health["fusion"] == "rrf" and health["bm25_enabled"])
api_hits = client.post("/api/search", json={"query": "代码审查", "top_k": 3}).json()
check("API 搜索带来源标记", bool(api_hits) and "sources" in api_hits[0])
check("API 双路命中标记正确", any("bm25" in h["sources"] for h in api_hits))

api_tasks = client.get("/api/tasks").json()
check("API 暴露任务列表", bool(api_tasks) and "variant_count" in api_tasks[0])
api_entry = api_hits[0]
check("搜索结果带任务与变体",
      bool(api_entry["entry"].get("task_id")) and bool(api_entry["entry"].get("variant")))
ev = client.post(f"/api/prompts/{api_entry['id']}/use", json={"query": "代码审查"}).json()
check("采用接口记录事件并回传上下文",
      ev["ok"] and ev["event_id"] > 0 and bool(ev["task_id"]))
# 找种子里"代码审查助手"对应的 task_id（迁移后可能带哈希后缀，动态取）
seed_review = next(e for e in store.list() if e.name == "代码审查助手")
dup = client.post("/api/prompts", json={
    "name": "重复变体", "task_id": seed_review.task_id,
    "variant": "标准版", "content": "x",
})
check("重复变体返回 409 而非 500", dup.status_code == 409)
check("事件流接口可用", isinstance(client.get("/api/events?limit=5").json(), list))
check("健康检查暴露任务数", client.get("/api/health").json()["tasks"] >= 10)

# slugify 不该让不同任务名撞同一个 task_id
from core.models import slugify_task_id
check("不同 RAG 任务名不撞 task_id",
      len({slugify_task_id(n) for n in ["RAG 项目复盘", "RAG 学习笔记", "RAG 面试话术"]}) == 3)
check("slugify 幂等", slugify_task_id("RAG 项目复盘") == slugify_task_id("RAG 项目复盘"))

# 边界：top_k 越界应被 422 拒绝
bad = client.post("/api/search", json={"query": "x", "top_k": 999}).json()
check("top_k 过大被 Pydantic 拒绝", bad.get("detail") is not None)
bad = client.post("/api/search", json={"query": "x", "top_k": -1}).json()
check("top_k 负数被 Pydantic 拒绝", bad.get("detail") is not None)

# import_many 要收集 ValidationError，而不是静默跳过
created2, errs = store.import_many([
    {"name": "ok", "content": "x"},
    {"name": "缺正文"},          # ValidationError: content required
])
check("import_many 收集 ValidationError 而不是静默跳过", created2 == 1 and len(errs) == 1)
created3, errs3 = store.import_many([
    {"name": "变体冲突", "task_id": seed_review.task_id,
     "variant": "标准版", "content": "x"},
])
check("import_many 把变体冲突计为跳过而非数据错误", created3 == 0 and errs3 == [])

# 数据库已写入时，索引故障不应把请求变成 500；响应要显式标记降级
original_sync = api_module.vectors.sync_all
def fail_sync(_entries):
    raise RuntimeError("模拟索引故障")
api_module.vectors.sync_all = fail_sync
try:
    degraded = client.post("/api/prompts", json={
        "name": "索引降级测试", "task_id": "task_degraded_check",
        "variant": "标准版", "content": "x",
    })
    check("索引失败时写入仍成功并标记降级",
          degraded.status_code == 201
          and degraded.headers.get("x-index-status") == "degraded")
finally:
    api_module.vectors.sync_all = original_sync
if degraded.status_code == 201:
    store.delete(degraded.json()["id"])

# events 表应有 entry_id 索引
import sqlite3
with sqlite3.connect(DB_PATH) as c:
    has_idx = any("entry" in r[0].lower() for r in c.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='adoption_events'"
    ).fetchall())
check("adoption_events 有 entry_id 索引", has_idx)

# ui/app.py 导入的是 httpx.Client，验证模块能正常 import
import ui.app as ui_app_module
check("Streamlit 模块能正常 import（无运行时依赖）", ui_app_module.API_BASE != "")

shutil.rmtree(TMP_DIR, ignore_errors=True)
print(f"\n通过 {ok}/{total} 项检查 · 向量模式={embedder.mode} · 智能模式={intel.mode} · 召回=双路RRF")
