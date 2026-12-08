"""数据模型：任务 / 变体 / 事件三层结构。

为什么引入任务层：
1:N 结构下，"写周报"是一个任务，底下可以有老板汇报版、团队同步版等多个变体。
只有一条提示词的库不需要这一层；一旦要表达"同一个任务的不同约束变体"，
就必须有一个稳定的分组键。用自由文本的 scenario 分组不可靠——
用户这次写"周五下班前整理周报"、下次写"周末补周报"，系统无法判断是同一个任务。

所以：task_id 是稳定的分组键（可读 slug），variant 是任务内的变体身份，
(task_id, variant) 唯一 —— 防止同一任务下堆出语义重复的变体。
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import List

from pydantic import BaseModel, Field

DEFAULT_VARIANT = "标准版"


def utcnow() -> str:
    # 毫秒精度：避免同一秒内的连续更新被判定为"无变化"
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def slugify_task_id(text: str) -> str:
    """把任务名转成稳定的 task_id。

    英文/数字直接转 slug，再拼一段内容哈希后缀解决"中英混合只留英文片段"的撞 id：
    'RAG 项目复盘' 与 'RAG 学习笔记' 原本都落 task_rag，现在尾巴不同。
    纯中文 ascii_slug 为空时直接走哈希，不加 task_ 前缀重复。
    """
    base = text.strip().lower()
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:6]
    ascii_slug = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    if not ascii_slug:
        return f"task_{digest}"
    return f"task_{ascii_slug[:34]}_{digest}"


class ChangeLogEntry(BaseModel):
    version: str = "v1"
    note: str = ""
    date: str = Field(default_factory=utcnow)


class Task(BaseModel):
    """任务：一个意图/场景，下挂多个变体。"""

    task_id: str
    name: str
    summary: str = ""
    created_at: str = Field(default_factory=utcnow)
    variant_count: int = 0


class PromptEntry(BaseModel):
    """一条提示词 = 某个任务下的一个变体。

    字段分三层：
    - 任务层（task_id 指向 Task，scenario 是任务级场景描述）
    - 变体层（variant 身份、when_to_use 适用条件、content 正文）
    - 元数据（评分、版本链、使用统计）
    """

    id: str
    name: str
    task_id: str = ""
    variant: str = DEFAULT_VARIANT
    when_to_use: str = ""
    scenario: str = ""
    content: str
    variables: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    example_output: str = ""
    rating: int = Field(default=3, ge=1, le=5)
    changelog: List[ChangeLogEntry] = Field(default_factory=list)

    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)
    usage_count: int = 0

    def search_text(self) -> str:
        """检索用文本。

        变体名和适用条件必须进检索文本：用户说"给老板看的周报"时，
        "老板汇报版"这个变体名和它的 when_to_use 比正文更能命中意图。
        """
        parts = [
            self.name,
            self.variant,
            self.when_to_use,
            self.scenario,
            self.content,
            " ".join(self.tags),
            " ".join(self.variables),
        ]
        return "\n".join(p for p in parts if p)


class PromptCreate(BaseModel):
    name: str
    task_id: str = ""
    task_name: str = ""
    variant: str = DEFAULT_VARIANT
    when_to_use: str = ""
    scenario: str = ""
    content: str
    variables: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    example_output: str = ""
    rating: int = Field(default=3, ge=1, le=5)


class PromptUpdate(BaseModel):
    name: str | None = None
    task_id: str | None = None
    task_name: str | None = None
    variant: str | None = None
    when_to_use: str | None = None
    scenario: str | None = None
    content: str | None = None
    variables: List[str] | None = None
    tags: List[str] | None = None
    example_output: str | None = None
    rating: int | None = Field(default=None, ge=1, le=5)
    change_note: str = ""


class AdoptionEvent(BaseModel):
    """采用事件：一次明确的"我用了这条"。

    为什么单独记事件而不是只累加 usage_count：
    usage_count 只能回答"用了多少次"，回答不了"什么 query 下选了哪个变体"。
    后者才是调整排序权重的依据。
    """

    id: int = 0
    entry_id: str
    task_id: str = ""
    query: str = ""
    action: str = "adopt"
    name: str = ""
    created_at: str = Field(default_factory=utcnow)


class SearchHit(BaseModel):
    id: str
    name: str
    scenario: str
    score: float
    entry: PromptEntry
    sources: List[str] = Field(default_factory=list)  # 命中了 dense / bm25 哪几路
    bm25_rank: int | None = None
    dense_rank: int | None = None
