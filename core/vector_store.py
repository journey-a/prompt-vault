"""ChromaDB 向量索引封装。

SQLite 管"准确的结构化数据"，ChromaDB 管"模糊的语义召回"。
每次写操作后同步单条，启动时全量对齐，避免两个存储不一致。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import chromadb

from .embeddings import HybridEmbedder
from .models import PromptEntry, SearchHit

logger = logging.getLogger("prompt_vault.vector_store")


class PromptVectorStore:
    def __init__(self, persist_dir: str | Path, embedder: HybridEmbedder):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name="prompt_vault",
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = embedder
        self._drop_if_dim_changed()

    def _drop_if_dim_changed(self) -> None:
        """索引维度与当前 embedder 不一致时丢弃并重建。

        向量只是从 SQLite 重建出来的派生物，不是事实来源，直接丢弃是安全的。
        不做这一步会出现：模型加载失败降级为 hash-only（1536 -> 512 维）后，
        sync_all 因 updated_at 未变而跳过全部条目，直到检索时才因维度不匹配报错。
        """
        sample = self.collection.get(limit=1, include=["embeddings"])
        vectors = sample.get("embeddings")
        if vectors is None or len(vectors) == 0:
            return
        stored_dim = len(vectors[0])
        if stored_dim == self.embedder.dim:
            return
        logger.warning(
            "[PromptVault] 向量索引维度 %s 与当前模型 %s 维不一致，已丢弃旧索引（将从 SQLite 重建）",
            stored_dim,
            self.embedder.dim,
        )
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name="prompt_vault",
            metadata={"hnsw:space": "cosine"},
        )

    def _metadata(self, entry: PromptEntry) -> dict:
        return {
            "name": entry.name,
            "scenario": entry.scenario[:200],
            "rating": int(entry.rating),
            "tags": ", ".join(entry.tags),
            "updated_at": entry.updated_at,
        }

    def sync_all(self, entries: List[PromptEntry]) -> int:
        """增量对齐：删除已不存在的 id，只重编码 updated_at 变化的条目。"""
        raw = self.collection.get(include=["metadatas"])
        existing = dict(zip(raw["ids"], raw["metadatas"]))
        wanted = {e.id for e in entries}
        stale_ids = set(existing) - wanted
        if stale_ids:
            self.collection.delete(ids=list(stale_ids))

        changed = [
            e for e in entries
            if e.id not in existing
            or (existing[e.id] or {}).get("updated_at") != e.updated_at
        ]
        self.upsert_many(changed)
        return len(changed)

    def upsert_many(self, entries: List[PromptEntry]) -> None:
        if not entries:
            return
        vectors = self.embedder.encode([e.search_text() for e in entries])
        self.collection.upsert(
            ids=[e.id for e in entries],
            embeddings=vectors.tolist(),
            documents=[e.search_text() for e in entries],
            metadatas=[self._metadata(e) for e in entries],
        )

    def upsert(self, entry: PromptEntry) -> None:
        self.upsert_many([entry])

    def delete(self, entry_id: str) -> None:
        try:
            self.collection.delete(ids=[entry_id])
        except Exception:
            pass

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """返回 [(id, 相似度)]，cosine 距离转成 0~1 的相似度。"""
        if self.collection.count() == 0:
            return []
        k = min(top_k, self.collection.count())
        vector = self.embedder.encode(query, is_query=True)[0]
        raw = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=k,
            include=["distances"],
        )
        ids = raw["ids"][0]
        distances = raw["distances"][0]
        return [(i, round(1.0 - float(d), 4)) for i, d in zip(ids, distances)]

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
