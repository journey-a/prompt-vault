"""SQLite 持久化层。

选 SQLite 而不是纯 JSON 文件的原因：
1. 多进程（FastAPI + 脚本）并发读写安全；
2. 支持事务，评分/使用次数这类更新不会互相覆盖；
3. 零额外依赖，Python 自带。

表结构演进到三层：
- tasks            任务（一个意图，下挂多个变体）
- prompts          变体条目（旧的 prompts 表加列扩展而来）
- adoption_events  采用事件（一次"我用了这条"的完整上下文）

usage_count 不再是唯一事实来源：它由 adoption_events 聚合得出。
原因见 AdoptionEvent 的 docstring —— 汇总数字无法回答"什么 query 下选了哪个变体"。
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Dict, List

from .models import (
    DEFAULT_VARIANT,
    AdoptionEvent,
    ChangeLogEntry,
    PromptCreate,
    PromptEntry,
    PromptUpdate,
    Task,
    slugify_task_id,
    utcnow,
)


class VariantConflictError(ValueError):
    """同一任务下变体重名；批量导入应跳过，而不是当作脏数据报错。"""


SCHEMA_TASKS = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id    TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    summary    TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""

SCHEMA_PROMPTS = """
CREATE TABLE IF NOT EXISTS prompts (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    task_id       TEXT NOT NULL DEFAULT '',
    variant       TEXT NOT NULL DEFAULT '标准版',
    when_to_use   TEXT NOT NULL DEFAULT '',
    scenario      TEXT NOT NULL DEFAULT '',
    content       TEXT NOT NULL,
    variables     TEXT NOT NULL DEFAULT '[]',
    tags          TEXT NOT NULL DEFAULT '[]',
    example_output TEXT NOT NULL DEFAULT '',
    rating        INTEGER NOT NULL DEFAULT 3,
    changelog     TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    usage_count   INTEGER NOT NULL DEFAULT 0
);
"""

SCHEMA_EVENTS = """
CREATE TABLE IF NOT EXISTS adoption_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id   TEXT NOT NULL,
    task_id    TEXT NOT NULL DEFAULT '',
    query      TEXT NOT NULL DEFAULT '',
    action     TEXT NOT NULL DEFAULT 'adopt',
    created_at TEXT NOT NULL
);
"""

# 使用次数的唯一事实来源是事件表；usage_count 列保留但只作历史迁移用
USAGE_SUBQUERY = (
    "(SELECT COUNT(*) FROM adoption_events ae WHERE ae.entry_id = p.id) AS usage_calc"
)

# 兼容旧库需要补的列：(列名, 定义)
ADDED_COLUMNS = [
    ("task_id", "TEXT NOT NULL DEFAULT ''"),
    ("variant", f"TEXT NOT NULL DEFAULT '{DEFAULT_VARIANT}'"),
    ("when_to_use", "TEXT NOT NULL DEFAULT ''"),
]


class PromptStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute(SCHEMA_TASKS)
            conn.execute(SCHEMA_PROMPTS)
            conn.execute(SCHEMA_EVENTS)
            conn.execute("PRAGMA journal_mode=WAL")
            self._migrate(conn)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------ 迁移
    def _migrate(self, conn: sqlite3.Connection) -> None:
        """幂等迁移：补列 → 回填任务 → 迁移旧 task_id 格式 → 迁移旧计数 → 建索引。

        每一步都可以重复执行，旧库和新库都能收敛到同一状态。
        """
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(prompts)")}
        for col, ddl in ADDED_COLUMNS:
            if col not in existing:
                conn.execute(f"ALTER TABLE prompts ADD COLUMN {col} {ddl}")

        self._backfill_tasks(conn)
        self._migrate_task_id_format(conn)
        self._migrate_legacy_usage(conn)

        # (task_id, variant) 唯一：同一任务下不允许两个同名变体。
        # 用部分索引是因为历史数据可能还没 task_id，不该被这条约束挡住。
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_prompt_task_variant "
            "ON prompts(task_id, variant) WHERE task_id <> ''"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_prompt_task ON prompts(task_id)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_entry ON adoption_events(entry_id)"
        )

        # 历史遗留：条目早就删了，但采用事件还留着（旧版 delete 不清理事件）
        conn.execute(
            "DELETE FROM adoption_events WHERE entry_id NOT IN (SELECT id FROM prompts)"
        )

    def _backfill_tasks(self, conn: sqlite3.Connection) -> None:
        """把还没有 task_id 的条目升级为「一个任务一个变体」。"""
        rows = conn.execute(
            "SELECT id, name, scenario FROM prompts WHERE task_id = '' OR task_id IS NULL"
        ).fetchall()
        if not rows:
            return
        for row in rows:
            task_id = slugify_task_id(row["name"])
            conn.execute(
                "INSERT OR IGNORE INTO tasks (task_id, name, summary, created_at) VALUES (?,?,?,?)",
                (task_id, row["name"], row["scenario"] or "", utcnow()),
            )
            # 万一该任务下已有同名变体，追加序号避免撞唯一索引
            variant = DEFAULT_VARIANT
            n = 2
            while conn.execute(
                "SELECT 1 FROM prompts WHERE task_id = ? AND variant = ?", (task_id, variant)
            ).fetchone():
                variant = f"{DEFAULT_VARIANT} {n}"
                n += 1
            conn.execute(
                "UPDATE prompts SET task_id = ?, variant = ? WHERE id = ?",
                (task_id, variant, row["id"]),
            )

    def _migrate_task_id_format(self, conn: sqlite3.Connection) -> None:
        """把旧格式 task_id 升级为新格式（带哈希后缀防撞 id）。

        只处理 old_id 本来就是从 name 自动生成的条目——显式指定过 task_id 的
        （比如迁移测试里故意造的 task_legacy_usage）不应该被覆盖。
        幂等：已经是新格式的条目 old == new，直接跳过。
        """
        import hashlib, re

        def _old_slug(text: str) -> str:
            base = text.strip().lower()
            ascii_slug = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
            if ascii_slug:
                return f"task_{ascii_slug[:40]}"
            return f"task_{hashlib.sha1(base.encode('utf-8')).hexdigest()[:8]}"

        for row in conn.execute("SELECT id, name, task_id FROM prompts").fetchall():
            if not row["task_id"]:
                continue
            new_id = slugify_task_id(row["name"])
            if new_id == row["task_id"]:
                continue
            # old_id 必须是旧 slugify 格式，否则说明是用户/测试显式指定的，不动
            if row["task_id"] != _old_slug(row["name"]):
                continue
            old_id = row["task_id"]
            conn.execute(
                "INSERT OR IGNORE INTO tasks (task_id, name, summary, created_at) "
                "SELECT ?, name, summary, ? FROM tasks WHERE task_id = ?",
                (new_id, utcnow(), old_id),
            )
            conn.execute("UPDATE prompts SET task_id = ? WHERE id = ?", (new_id, row["id"]))
            conn.execute(
                "UPDATE adoption_events SET task_id = ? WHERE entry_id = ?",
                (new_id, row["id"]),
            )
            left = conn.execute(
                "SELECT COUNT(*) FROM prompts WHERE task_id = ?", (old_id,)
            ).fetchone()[0]
            if left == 0:
                conn.execute("DELETE FROM tasks WHERE task_id = ?", (old_id,))

    def _migrate_legacy_usage(self, conn: sqlite3.Connection) -> None:
        """把旧的 usage_count 数字转成等价数量的历史事件，保住既有统计。"""
        if conn.execute(
            "SELECT 1 FROM adoption_events WHERE action = 'legacy' LIMIT 1"
        ).fetchone():
            return
        for row in conn.execute(
            "SELECT id, task_id, usage_count FROM prompts WHERE usage_count > 0"
        ).fetchall():
            conn.executemany(
                "INSERT INTO adoption_events (entry_id, task_id, query, action, created_at) "
                "VALUES (?,?,?,?,?)",
                [
                    (row["id"], row["task_id"], "", "legacy", utcnow())
                    for _ in range(row["usage_count"])
                ],
            )

    # ------------------------------------------------------------ 行转换
    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> PromptEntry:
        keys = row.keys()
        usage = row["usage_calc"] if "usage_calc" in keys else row["usage_count"]
        return PromptEntry(
            id=row["id"],
            name=row["name"],
            task_id=row["task_id"] if "task_id" in keys else "",
            variant=row["variant"] if "variant" in keys else DEFAULT_VARIANT,
            when_to_use=row["when_to_use"] if "when_to_use" in keys else "",
            scenario=row["scenario"],
            content=row["content"],
            variables=json.loads(row["variables"]),
            tags=json.loads(row["tags"]),
            example_output=row["example_output"],
            rating=row["rating"],
            changelog=[ChangeLogEntry(**c) for c in json.loads(row["changelog"])],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            usage_count=usage,
        )

    # ------------------------------------------------------------ 任务
    def ensure_task(self, task_id: str, name: str, summary: str = "") -> str:
        """任务不存在就建，已存在只补空字段，不覆盖用户改过的名字。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT name, summary FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO tasks (task_id, name, summary, created_at) VALUES (?,?,?,?)",
                    (task_id, name or task_id, summary, utcnow()),
                )
            elif not row["name"] and name:
                conn.execute("UPDATE tasks SET name = ? WHERE task_id = ?", (name, task_id))
        return task_id

    def get_task(self, task_id: str) -> Task | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT task_id, name, summary, created_at FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            count = conn.execute(
                "SELECT COUNT(*) FROM prompts WHERE task_id = ?", (task_id,)
            ).fetchone()[0]
        return Task(
            task_id=row["task_id"],
            name=row["name"],
            summary=row["summary"],
            created_at=row["created_at"],
            variant_count=count,
        )

    def task_map(self) -> Dict[str, Task]:
        return {t.task_id: t for t in self.list_tasks()}

    def list_tasks(self) -> List[Task]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT t.task_id, t.name, t.summary, t.created_at,
                          (SELECT COUNT(*) FROM prompts p WHERE p.task_id = t.task_id) AS variant_count
                   FROM tasks t
                   ORDER BY t.created_at DESC"""
            ).fetchall()
        return [
            Task(
                task_id=r["task_id"],
                name=r["name"],
                summary=r["summary"],
                created_at=r["created_at"],
                variant_count=r["variant_count"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------ 条目读
    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0]

    def list(self) -> List[PromptEntry]:
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT p.*, {USAGE_SUBQUERY} FROM prompts p ORDER BY p.task_id, p.updated_at DESC"
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def get_many(self, ids: List[str]) -> List[PromptEntry]:
        """按 id 批量取，避免搜索时全表扫描。"""
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT p.*, {USAGE_SUBQUERY} FROM prompts p WHERE p.id IN ({placeholders})",
                ids,
            ).fetchall()
        found = {r["id"]: self._row_to_entry(r) for r in rows}
        return [found[i] for i in ids if i in found]

    def get(self, entry_id: str) -> PromptEntry | None:
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT p.*, {USAGE_SUBQUERY} FROM prompts p WHERE p.id = ?", (entry_id,)
            ).fetchone()
        return self._row_to_entry(row) if row else None

    def by_task(self, task_id: str) -> List[PromptEntry]:
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT p.*, {USAGE_SUBQUERY} FROM prompts p "
                "WHERE p.task_id = ? ORDER BY p.updated_at DESC",
                (task_id,),
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    # ------------------------------------------------------------ 条目写
    def _resolve_task(self, data: PromptCreate) -> str:
        """确定这条属于哪个任务。

        优先用显式 task_id；否则用 task_name 生成稳定 slug；
        都没有就退化为用条目名——保证任何入口都拿得到任务归属，不产生孤儿条目。
        """
        if data.task_id.strip():
            task_id = data.task_id.strip()
            name = data.task_name.strip() or task_id
        else:
            name = data.task_name.strip() or data.name.strip()
            task_id = slugify_task_id(name)
        self.ensure_task(task_id, name, data.scenario)
        return task_id

    def create(self, data: PromptCreate, entry_id: str | None = None) -> PromptEntry:
        task_id = self._resolve_task(data)
        variant = data.variant.strip() or DEFAULT_VARIANT
        entry_id = entry_id or f"p_{uuid.uuid4().hex[:12]}"
        now = utcnow()
        entry = PromptEntry(
            id=entry_id,
            **data.model_dump(exclude={"task_name", "task_id", "variant"}),
            task_id=task_id,
            variant=variant,
            changelog=[ChangeLogEntry(version="v1", note="初始创建", date=now)],
            created_at=now,
            updated_at=now,
        )
        with self._conn() as conn:
            try:
                conn.execute(
                    """INSERT INTO prompts
                       (id, name, task_id, variant, when_to_use, scenario, content,
                        variables, tags, example_output, rating, changelog,
                        created_at, updated_at, usage_count)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        entry.id,
                        entry.name,
                        entry.task_id,
                        entry.variant,
                        entry.when_to_use,
                        entry.scenario,
                        entry.content,
                        json.dumps(entry.variables, ensure_ascii=False),
                        json.dumps(entry.tags, ensure_ascii=False),
                        entry.example_output,
                        entry.rating,
                        json.dumps([c.model_dump() for c in entry.changelog], ensure_ascii=False),
                        entry.created_at,
                        entry.updated_at,
                        entry.usage_count,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise VariantConflictError(
                    f"任务「{task_id}」下已存在变体「{variant}」，请换一个变体名"
                ) from exc
        return self.get(entry.id) or entry

    def update(self, entry_id: str, patch: PromptUpdate) -> PromptEntry | None:
        current = self.get(entry_id)
        if current is None:
            return None

        now = utcnow()
        data = patch.model_dump(exclude_unset=True)
        note = data.pop("change_note", "") or "内容更新"
        task_name = (data.pop("task_name", None) or "").strip()
        old_task_id = current.task_id
        for field, value in data.items():
            setattr(current, field, value)
        if not current.task_id:
            current.task_id = slugify_task_id(current.name)
        if not (current.variant or "").strip():
            current.variant = DEFAULT_VARIANT
        # 迁移到新任务时先建任务行。否则条目会挂在一个 tasks 表里不存在的分组上：
        # /api/tasks 列不出来，by_task 查不到，等于静默变成孤儿。
        if current.task_id != old_task_id:
            self.ensure_task(current.task_id, task_name or current.name)

        version = f"v{len(current.changelog) + 1}"
        current.changelog.append(
            ChangeLogEntry(version=version, note=note, date=now)
        )
        current.updated_at = now

        with self._conn() as conn:
            try:
                conn.execute(
                    """UPDATE prompts SET
                       name=?, task_id=?, variant=?, when_to_use=?, scenario=?,
                       content=?, variables=?, tags=?, example_output=?, rating=?,
                       changelog=?, updated_at=?
                       WHERE id=?""",
                    (
                        current.name,
                        current.task_id,
                        current.variant,
                        current.when_to_use,
                        current.scenario,
                        current.content,
                        json.dumps(current.variables, ensure_ascii=False),
                        json.dumps(current.tags, ensure_ascii=False),
                        current.example_output,
                        current.rating,
                        json.dumps([c.model_dump() for c in current.changelog], ensure_ascii=False),
                        current.updated_at,
                        entry_id,
                    ),
                )
                # 条目换任务归属了，它的历史采用事件也一起跟着走，
                # 否则事件会永久挂在旧 task_id 下，按任务统计时算错地方。
                if old_task_id and old_task_id != current.task_id:
                    conn.execute(
                        "UPDATE adoption_events SET task_id = ? WHERE entry_id = ?",
                        (current.task_id, entry_id),
                    )
                    # 迁移走最后一个变体后，源任务不该留成空壳
                    left = conn.execute(
                        "SELECT COUNT(*) FROM prompts WHERE task_id = ?", (old_task_id,)
                    ).fetchone()[0]
                    if left == 0:
                        conn.execute("DELETE FROM tasks WHERE task_id = ?", (old_task_id,))
            except sqlite3.IntegrityError as exc:
                raise VariantConflictError(
                    f"任务「{current.task_id}」下已存在变体「{current.variant}」"
                ) from exc
        return current

    def delete(self, entry_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT task_id FROM prompts WHERE id = ?", (entry_id,)
            ).fetchone()
            cur = conn.execute("DELETE FROM prompts WHERE id = ?", (entry_id,))
            # 条目没了，它的采用事件也不该留在事件流里指向一个查不到的 id
            conn.execute("DELETE FROM adoption_events WHERE entry_id = ?", (entry_id,))
            # 删掉任务的最后一个变体后，任务本身也不该留着变空壳
            if row and row["task_id"]:
                left = conn.execute(
                    "SELECT COUNT(*) FROM prompts WHERE task_id = ?", (row["task_id"],)
                ).fetchone()[0]
                if left == 0:
                    conn.execute("DELETE FROM tasks WHERE task_id = ?", (row["task_id"],))
            deleted = cur.rowcount
        return deleted > 0

    # ------------------------------------------------------------ 事件
    def record_event(
        self, entry_id: str, query: str = "", action: str = "adopt"
    ) -> AdoptionEvent:
        entry = self.get(entry_id)
        if entry is None:
            raise ValueError(f"条目不存在：{entry_id}")
        event = AdoptionEvent(
            entry_id=entry_id, task_id=entry.task_id, query=query.strip(), action=action
        )
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO adoption_events (entry_id, task_id, query, action, created_at) "
                "VALUES (?,?,?,?,?)",
                (event.entry_id, event.task_id, event.query, event.action, event.created_at),
            )
            event.id = cur.lastrowid or 0
        return event

    def bump_usage(self, entry_id: str, query: str = "") -> None:
        """保留旧接口名：语义已从"计数 +1"变为"记一条采用事件"。"""
        self.record_event(entry_id, query=query, action="adopt")

    def count_events(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM adoption_events").fetchone()[0]

    def list_events(self, limit: int = 50, entry_id: str | None = None) -> List[AdoptionEvent]:
        sql = (
            "SELECT ae.*, p.name AS name "
            "FROM adoption_events ae "
            "LEFT JOIN prompts p ON p.id = ae.entry_id"
        )
        params: list = []
        if entry_id:
            sql += " WHERE ae.entry_id = ?"
            params.append(entry_id)
        sql += " ORDER BY ae.id DESC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            AdoptionEvent(
                id=r["id"],
                entry_id=r["entry_id"],
                task_id=r["task_id"],
                query=r["query"],
                action=r["action"],
                name=r["name"] or "",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------ 导入导出
    def import_many(self, items: List[dict]) -> tuple[int, List[str]]:
        """批量导入：幂等跳过已有 id，返回 (created, errors)。

        变体冲突计入 skipped；其他 ValueError（ValidationError 等）收集错误
        信息返回，不再把两种失败混为一谈。
        """
        created = 0
        errors: List[str] = []
        for idx, item in enumerate(items):
            entry_id = item.get("id")
            if entry_id and self.get(entry_id) is not None:
                continue
            payload = {k: item[k] for k in PromptCreate.model_fields if k in item}
            try:
                self.create(PromptCreate(**payload), entry_id=entry_id)
            except VariantConflictError:
                # create/update 会把数据库唯一约束转换成这个业务异常
                continue
            except ValueError as exc:
                errors.append(f"第 {idx} 条 ({item.get('name', '?')}): {exc}")
                continue
            created += 1
        return created, errors

    def export_markdown(self) -> str:
        """按任务分组导出：变体作小节。

        之前用 ## {name} 做标题，同任务多个变体会变成几个无法区分的同名段落，
        分组导出后标题结构本身就能说明从属关系。
        """
        entries = self.list()
        tasks = self.task_map()
        lines = [
            "# 我的提示词库",
            "",
            f"> 共 {len(entries)} 条 · {len(tasks)} 个任务 · 导出于 {utcnow()}",
            "",
        ]
        grouped: Dict[str, List[PromptEntry]] = {}
        for e in entries:
            grouped.setdefault(e.task_id or "task_untitled", []).append(e)

        for task_id, items in grouped.items():
            task = tasks.get(task_id)
            title = task.name if task else task_id
            lines.extend([f"## {title}", ""])
            if task and task.summary:
                lines.extend([f"> {task.summary}", ""])
            for e in items:
                lines.extend(
                    [
                        f"### {e.variant}",
                        "",
                        f"- **适用**：{e.when_to_use or e.scenario or '—'}",
                        f"- **标签**：{', '.join(e.tags) or '—'}",
                        f"- **变量**：{', '.join(e.variables) or '—'}",
                        f"- **评分**：{'★' * e.rating}{'☆' * (5 - e.rating)} · 使用 {e.usage_count} 次",
                        "",
                        "```text",
                        e.content,
                        "```",
                        "",
                    ]
                )
                if e.example_output:
                    lines.extend(["**输出示例**", "", "```text", e.example_output, "```", ""])
            lines.extend(["---", ""])
        return "\n".join(lines)

    def stats(self) -> Dict[str, object]:
        entries = self.list()
        tasks = self.list_tasks()
        all_tags: Dict[str, int] = {}
        for e in entries:
            for t in e.tags:
                all_tags[t] = all_tags.get(t, 0) + 1
        multi = [t for t in tasks if t.variant_count > 1]
        return {
            "total": len(entries),
            "tasks": len(tasks),
            "tasks_with_variants": len(multi),
            "avg_variants_per_task": round(len(entries) / len(tasks), 2) if tasks else 0,
            "avg_rating": round(sum(e.rating for e in entries) / len(entries), 2) if entries else 0,
            "total_usage": sum(e.usage_count for e in entries),
            "events": self.count_events(),
            "top_tags": sorted(all_tags.items(), key=lambda x: -x[1])[:10],
        }
