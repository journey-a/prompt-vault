"""混合向量化：BGE 中文语义向量 + 中文字符 bigram 哈希特征。

稠密部分默认用本地 BAAI/bge-large-zh-v1.5（1024 维，中文语义强）；
查询按官方要求加指令前缀，文档不加。
哈希 bigram 部分保留，用于专有名词、函数名、行业术语的精确召回。

模型路径可用 EMBEDDING_MODEL 环境变量覆盖；模型不可用时自动退化为纯哈希。
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import List

import numpy as np

CJK = re.compile(r"[\u4e00-\u9fff]+")
WORD = re.compile(r"[a-zA-Z0-9_]{2,}")

logger = logging.getLogger("prompt_vault.embeddings")

# 中性默认值：本地已缓存同名模型时可自动加载；否则用 EMBEDDING_MODEL 指定绝对路径
DEFAULT_MODEL = "BAAI/bge-large-zh-v1.5"
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class HybridEmbedder:
    def __init__(self, backend: str | None = None, hash_dim: int = 512):
        self.backend = backend or os.getenv("EMBEDDING_BACKEND", "local")
        self.hash_dim = hash_dim
        self.dense_model = None
        self.dense_dim = 0
        self.model_name = ""
        self.use_query_instruction = False
        self.load_error = ""

        if self.backend == "local":
            model_path = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
            try:
                from sentence_transformers import SentenceTransformer

                # 本地绝对路径直接加载；只有 HF 模型名（如 BAAI/bge-large-zh-v1.5）
                # 才用 local_files_only=True 禁止联网。二者混用会导致把本地路径
                # 当成 HF 模型名去 hub 解析，加载失败并降级。
                is_local_dir = Path(model_path).is_dir()
                kwargs = {"local_files_only": True} if not is_local_dir else {}
                self.dense_model = SentenceTransformer(model_path, **kwargs)
                self.dense_dim = self.dense_model.get_sentence_embedding_dimension()
                self.model_name = Path(model_path).name
                self.use_query_instruction = "bge" in self.model_name.lower()
            except Exception as exc:
                self.load_error = str(exc)[:200]
                self.dense_model = None
                logger.warning(
                    "\n" + "=" * 68 + "\n"
                    f"[PromptVault] 语义模型加载失败，已降级为纯 hash 模式！\n"
                    f"  模型路径: {model_path}\n"
                    f"  原因: {self.load_error}\n"
                    f"  修复: 在 .env 中设置 EMBEDDING_MODEL 为本地模型绝对路径\n"
                    + "=" * 68
                )

    @property
    def dim(self) -> int:
        return self.dense_dim + self.hash_dim

    @property
    def mode(self) -> str:
        return "dense+hash" if self.dense_model else "hash-only"

    def _hash_vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.hash_dim, dtype=np.float32)
        tokens: list[str] = []

        for run in CJK.findall(text):
            tokens.extend(list(run))
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        tokens.extend(w.lower() for w in WORD.findall(text))

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            num = int.from_bytes(digest, "big")
            idx = num % self.hash_dim
            sign = 1.0 if num & 1 else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts: str | List[str], is_query: bool = False) -> np.ndarray:
        """is_query=True 时给 BGE 加检索指令；入库文档不加。"""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)

        hash_part = np.vstack([self._hash_vector(t) for t in items])

        if self.dense_model is None:
            result = hash_part
        else:
            if is_query and self.use_query_instruction:
                items = [QUERY_INSTRUCTION + t for t in items]
            dense_part = self.dense_model.encode(
                items,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=8,
            )
            dense_part = np.asarray(dense_part, dtype=np.float32)
            result = np.hstack([dense_part * 1.0, hash_part * 0.5])

        norm = np.linalg.norm(result, axis=1, keepdims=True)
        result = result / np.where(norm == 0, 1.0, norm)
        return result.astype(np.float32)

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "dim": self.dim,
            "hash_dim": self.hash_dim,
            "dense_model": self.model_name or None,
            "query_instruction": QUERY_INSTRUCTION if self.use_query_instruction else None,
            "load_error": self.load_error,
        }
