"""导入 10 条示例提示词（幂等，重复运行不会重复插入）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import CHROMA_DIR, DB_PATH, SEED_PATH
from core.embeddings import HybridEmbedder
from core.store import PromptStore
from core.factory import build_vector_store

store = PromptStore(DB_PATH)
items = json.loads(SEED_PATH.read_text(encoding="utf-8"))
created, errors = store.import_many(items)

vectors = build_vector_store(CHROMA_DIR, HybridEmbedder())
vectors.sync_all(store.list())

skipped = len(items) - created - len(errors)
print(f"新增 {created} 条，跳过 {skipped} 条已存在的")
if errors:
    print(f"数据问题 {len(errors)} 条：")
    for e in errors:
        print(f"  - {e}")
print(f"库内总计 {len(store.list())} 条")
