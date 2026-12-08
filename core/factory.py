"""后端工厂：按配置选择向量索引实现。

面向接口编程的体现：调用方只依赖 VectorStoreProtocol 的四个方法
（sync_all / upsert / delete / search），不关心底层是 ChromaDB 还是 NumPy。
切换只需改 VECTOR_BACKEND 环境变量，业务代码零改动。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, List, Tuple

from .embeddings import HybridEmbedder
from .models import PromptEntry, SearchHit
from .numpy_vector_store import NumpyVectorStore
from .vector_store import PromptVectorStore


class VectorStoreProtocol(Protocol):
    """两个后端共同遵守的契约。"""

    def sync_all(self, entries: List[PromptEntry]) -> int: ...

    def upsert(self, entry: PromptEntry) -> None: ...

    def delete(self, entry_id: str) -> None: ...

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]: ...

    def search_entries(
        self, query: str, entries: List[PromptEntry], top_k: int = 5
    ) -> List[SearchHit]: ...


def build_vector_store(
    persist_dir: str | Path, embedder: HybridEmbedder, backend: str | None = None
) -> VectorStoreProtocol:
    """根据 VECTOR_BACKEND 创建向量索引实例。

    backend: "chromadb"（默认）| "numpy"
    """
    choice = (backend or os.getenv("VECTOR_BACKEND", "chromadb")).strip().lower()
    root = Path(persist_dir)
    if choice == "numpy":
        return NumpyVectorStore(root.parent / "numpy", embedder)
    if choice == "chromadb":
        return PromptVectorStore(root, embedder)
    raise ValueError(
        f"未知 VECTOR_BACKEND={choice!r}，可选值：chromadb / numpy"
    )
