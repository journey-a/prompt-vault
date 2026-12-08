"""BM25 关键词召回通道（jieba 中文分词 + rank_bm25）。

为什么要有第二路召回：
- 稠密向量擅长"意思相近但对不上字"，对专有名词、函数名、行业缩写这类
  字面精确匹配不敏感；bigram 哈希缓解了一部分，但没有词级权重。
- BM25 是词频-逆文档频率的经典实现，对字面召回稳定、可解释、零模型依赖。
- 两路互补，用 RRF 融合而不是把分数相加——两者尺度不可比。

BM25_ENABLED=false 时整个通道不建索引、不参与召回，退化为单路向量检索。
索引是纯内存对象：规模只有几十到几百条，每次启动重建是毫秒级，
不做磁盘持久化，避免引入一份需要维护的缓存文件。
"""
from __future__ import annotations

import os
import re
from typing import List, Tuple

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from .config import load_env
from .models import PromptEntry

load_env()

# 分词噪声：纯标点/空白
_NOISE = re.compile(r"^[\s\W_]+$", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """jieba 分词 + 轻量清洗，供索引与查询共用同一套切词规则。

    切词规则必须两侧一致，否则 BM25 的词项对不上。英文统一小写，
    丢弃纯标点与空白，空结果用一个哨兵词占位（rank_bm25 不接受空文档）。
    """
    tokens: List[str] = []
    for tok in jieba.lcut(text or ""):
        t = tok.strip().lower()
        if not t or _NOISE.match(t):
            continue
        tokens.append(t)
    return tokens or ["_"]


class BM25Index:
    """BM25 召回器，接口与向量库对齐：sync_all / search / count。"""

    def __init__(self, enabled: bool | None = None):
        if enabled is None:
            enabled = os.getenv("BM25_ENABLED", "true").strip().lower() not in {
                "false", "0", "no", "off"
            }
        self.enabled = enabled
        # 单一不可变快照：(检索器, ids, 指纹)。重建时先算好再整体替换，
        # 查询只取一次快照，避免并发下出现“新 ids 配旧分数数组”。
        self._state: tuple[BM25Okapi | None, List[str], tuple | None] = (None, [], None)

    @property
    def count(self) -> int:
        return len(self._state[1])

    def sync_all(self, entries: List[PromptEntry]) -> int:
        """指纹对齐：条目集合或内容没变就不重建索引。

        返回本次重建的文档数（0 表示命中缓存）。
        """
        if not self.enabled:
            return 0
        fingerprint = tuple(sorted((e.id, e.updated_at) for e in entries))
        if fingerprint == self._state[2]:
            return 0

        ids = [e.id for e in entries]
        corpus = [tokenize(e.search_text()) for e in entries]
        bm25 = BM25Okapi(corpus) if corpus else None
        self._state = (bm25, ids, fingerprint)
        return len(entries)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """返回 [(id, BM25 原始分数)]，按分数降序；分数为 0 的视为不命中。"""
        bm25, ids, _ = self._state
        if not self.enabled or bm25 is None or not query.strip():
            return []
        tokens = tokenize(query)
        scores = np.asarray(bm25.get_scores(tokens))
        # 分数全为 0 说明查询词与库里没有任何词项交集，不该污染融合结果
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        positive = positive[np.argsort(-scores[positive])][:top_k]
        return [(ids[int(i)], float(scores[int(i)])) for i in positive]
