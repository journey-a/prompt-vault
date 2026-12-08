"""基于 NumPy 的向量索引（备选后端）。

适用场景：
- 个人提示词库通常几百条以内，暴力余弦相似度 O(n·d)，实测毫秒级；
- 若 ChromaDB 原生库在目标机器不兼容，可零成本切到本实现；
- 纯 Python + NumPy，数据是两个明文文件，可直接 git 版本管理。

接口与 PromptVectorStore 一致，通过 VECTOR_BACKEND=numpy 启用。
默认后端是 ChromaDB，由 core/factory.py 统一选择。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .embeddings import HybridEmbedder
from .models import PromptEntry, SearchHit


class NumpyVectorStore:
    def __init__(self, persist_dir: str | Path, embedder: HybridEmbedder):
        self.dir = Path(persist_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.dir / "vectors.npy"
        self.ids_path = self.dir / "ids.json"
        self.stamps_path = self.dir / "stamps.json"
        self.embedder = embedder
        self.ids: list[str] = []
        self.stamps: dict[str, str] = {}
        self.matrix: np.ndarray = np.zeros((0, embedder.dim), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self.ids_path.exists():
            self.ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
        if self.stamps_path.exists():
            self.stamps = json.loads(self.stamps_path.read_text(encoding="utf-8"))
        if self.vectors_path.exists():
            loaded = np.load(self.vectors_path)
            if loaded.shape == (len(self.ids), self.embedder.dim):
                self.matrix = loaded
            else:
                self.ids = []
                self.stamps = {}
                self.matrix = np.zeros((0, self.embedder.dim), dtype=np.float32)

    def _save(self) -> None:
        np.save(self.vectors_path, self.matrix)
        self.ids_path.write_text(
            json.dumps(self.ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.stamps_path.write_text(
            json.dumps(self.stamps, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def count(self) -> int:
        return len(self.ids)

    def _upsert(self, entries: List[PromptEntry]) -> None:
        if not entries:
            return
        vectors = self.embedder.encode([e.search_text() for e in entries])
        index = {entry_id: i for i, entry_id in enumerate(self.ids)}
        for entry, vector in zip(entries, vectors):
            if entry.id in index:
                self.matrix[index[entry.id]] = vector
            else:
                index[entry.id] = len(self.ids)
                self.ids.append(entry.id)
                self.matrix = np.vstack([self.matrix, vector])
            self.stamps[entry.id] = entry.updated_at
        self._save()

    def upsert_many(self, entries: List[PromptEntry]) -> None:
        self._upsert(entries)

    def upsert(self, entry: PromptEntry) -> None:
        self._upsert([entry])

    def sync_all(self, entries: List[PromptEntry]) -> int:
        """增量对齐：只重编码新增或 updated_at 变化的条目，返回重编码条数。"""
        wanted = {e.id for e in entries}
        keep = [(i, entry_id) for i, entry_id in enumerate(self.ids) if entry_id in wanted]
        self.ids = [entry_id for _, entry_id in keep]
        self.matrix = (
            self.matrix[[i for i, _ in keep]] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32)
        )
        self.stamps = {i: self.stamps.get(i, "") for i in self.ids}

        stale = [e for e in entries if self.stamps.get(e.id) != e.updated_at]
        self._upsert(stale)
        return len(stale)

    def delete(self, entry_id: str) -> None:
        if entry_id not in self.ids:
            return
        idx = self.ids.index(entry_id)
        self.ids.pop(idx)
        self.stamps.pop(entry_id, None)
        self.matrix = np.delete(self.matrix, idx, axis=0)
        self._save()

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self.ids:
            return []
        vector = self.embedder.encode(query, is_query=True)[0]
        scores = self.matrix @ vector
        k = min(top_k, len(self.ids))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], round(float(scores[i]), 4)) for i in top]

    def search_entries(
        self, query: str, entries: List[PromptEntry], top_k: int = 5
    ) -> List[SearchHit]:
        index = {e.id: e for e in entries}
        hits = []
        for entry_id, score in self.search(query, top_k):
            entry = index.get(entry_id)
            if entry:
                hits.append(
                    SearchHit(
                        id=entry.id,
                        name=entry.name,
                        scenario=entry.scenario,
                        score=score,
                        entry=entry,
                    )
                )
        return hits

    def describe(self) -> dict:
        return {"backend": "numpy", "count": self.count()}
