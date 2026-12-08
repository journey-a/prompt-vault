"""RRF（Reciprocal Rank Fusion）融合两路召回。

为什么不直接相加分数：
- 向量余弦相似度落在 0~1，BM25 原始分数没有上界（实测 0~7），
  直接加权会被量纲大的那一路支配，且换个语料就要重新调权重。
- RRF 只用「名次」不用「分数」：

      RRF(d) = Σ  权重_i / (k + rank_i(d))

  名次天然同量纲，无需归一化；k 通常取 60，用来压低头部名次的
  过度优势，让"两路都排第 3"能战胜"一路排第 1、另一路没命中"。
- 一路没命中就不贡献分数，而不是当 0 分处理——这是 RRF 的关键。

可配置项（.env）：
- BM25_ENABLED：是否启用第二路，false 则退化为单路向量
- RRF_K：平滑常数，默认 60
- RRF_W_DENSE / RRF_W_BM25：两路权重，默认各 1.0
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .config import load_env

load_env()


@dataclass
class FusedHit:
    id: str
    rrf_score: float          # 原始 RRF 分，用于排序与解释
    display_score: float      # 归一化到 0~1，供前端展示"匹配度"
    sources: List[str] = field(default_factory=list)  # 命中了哪几路
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None


def _config() -> Tuple[int, float, float]:
    def num(key: str, default: float) -> float:
        try:
            return float(os.getenv(key, str(default)))
        except ValueError:
            return default

    k = int(num("RRF_K", 60))
    return max(1, k), max(0.0, num("RRF_W_DENSE", 1.0)), max(0.0, num("RRF_W_BM25", 1.0))


def rrf_fuse(
    dense_hits: List[Tuple[str, float]],
    bm25_hits: List[Tuple[str, float]],
    top_k: int = 5,
    active_routes: Tuple[str, ...] = ("dense", "bm25"),
) -> List[FusedHit]:
    """把两路 [(id, 分数)] 融合成按 RRF 降序的 top_k 结果。

    两路输入各自已按分数降序排列；函数只取名次，忽略分数绝对值。
    active_routes 用来告诉融合层"哪几路真的开着"：BM25 全局关闭时只算 dense 的
    权重，否则单路命中的展示分永远到不了 1.0（最高只有一半）。
    """
    k, w_dense, w_bm25 = _config()
    w_dense = w_dense if "dense" in active_routes else 0.0
    w_bm25 = w_bm25 if "bm25" in active_routes else 0.0

    dense_rank = {entry_id: i + 1 for i, (entry_id, _) in enumerate(dense_hits)}
    dense_score = {entry_id: score for entry_id, score in dense_hits}
    bm25_rank = {entry_id: i + 1 for i, (entry_id, _) in enumerate(bm25_hits)}
    bm25_score = {entry_id: score for entry_id, score in bm25_hits}

    all_ids = set(dense_rank) | set(bm25_rank)
    if not all_ids:
        return []

    fused: List[FusedHit] = []
    for entry_id in all_ids:
        dr = dense_rank.get(entry_id)
        br = bm25_rank.get(entry_id)
        score = 0.0
        if dr is not None:
            score += w_dense / (k + dr)
        if br is not None:
            score += w_bm25 / (k + br)

        sources = []
        if dr is not None:
            sources.append("dense")
        if br is not None:
            sources.append("bm25")

        fused.append(
            FusedHit(
                id=entry_id,
                rrf_score=round(score, 6),
                display_score=0.0,
                sources=sources,
                dense_rank=dr,
                bm25_rank=br,
                dense_score=dense_score.get(entry_id),
                bm25_score=bm25_score.get(entry_id),
            )
        )

    fused.sort(key=lambda h: (-h.rrf_score, h.id))
    fused = fused[:top_k]

    # 展示分 = RRF 分 / 当前开启的路都能排第 1 时的上限。
    # 双路命中接近 1.0，单路命中约 0.5，能直观区分"两路都认"与"一路独认"；
    # BM25 全局关闭时上限只按 dense 算，避免完美命中却显示 50%。
    ceiling = (w_dense + w_bm25) / (k + 1) if (w_dense + w_bm25) > 0 else 1.0
    for hit in fused:
        hit.display_score = round(min(1.0, hit.rrf_score / ceiling), 4)

    return fused
