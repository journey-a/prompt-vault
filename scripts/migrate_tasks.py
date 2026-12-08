"""一次性迁移：把已有条目接到可读的 task_id 上。

为什么需要单独一步：
store 初始化时的自动回填只能从名称推导 task_id，中文名推不出英文 slug，
会退化成哈希（task_3f2a1b9c）。而 seed 里已经定义了 task_weekly_report
这类可读 id，调试、导出、评估集都要靠它。

幂等：重复执行不会产生新变更，也不会重复写 changelog。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import DB_PATH, SEED_PATH
from core.models import PromptUpdate
from core.store import PromptStore


def main() -> None:
    store = PromptStore(DB_PATH)
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))

    applied = 0
    for item in seed:
        entry = store.get(item["id"])
        if entry is None:
            continue
        task_id = item["task_id"]
        store.ensure_task(task_id, item.get("task_name") or item["name"], item.get("scenario", ""))
        needs = (
            entry.task_id != task_id
            or entry.variant != item["variant"]
            or entry.when_to_use != item.get("when_to_use", "")
        )
        if needs:
            store.update(
                item["id"],
                PromptUpdate(
                    task_id=task_id,
                    variant=item["variant"],
                    when_to_use=item.get("when_to_use", ""),
                    change_note="迁移到任务/变体模型",
                ),
            )
            applied += 1

    # 清掉自动回填时产生的孤任务（没有变体挂载的任务行）
    with store._conn() as conn:
        orphan_rows = conn.execute(
            "SELECT task_id FROM tasks WHERE task_id NOT IN "
            "(SELECT DISTINCT task_id FROM prompts WHERE task_id <> '')"
        ).fetchall()
        for row in orphan_rows:
            conn.execute("DELETE FROM tasks WHERE task_id = ?", (row["task_id"],))

    tasks = store.list_tasks()
    print(f"迁移完成：更新 {applied} 条 · 任务 {len(tasks)} 个 · 清理孤任务 {len(orphan_rows)} 个")
    for t in tasks:
        print(f"  {t.task_id:<26} {t.name}（{t.variant_count} 个变体）")


if __name__ == "__main__":
    main()
