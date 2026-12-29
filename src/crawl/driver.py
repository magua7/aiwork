"""通用采集流程：逐任务分页抓取，逐页写检查点，最后统一产出 jsonl 与 manifest。

各站点爬虫只需提供：
  tasks      —— 采集任务列表，每个任务至少含 key（唯一标识）；
  fetch_page —— (client, task, page) -> (items, total_page) | None；
  minimize   —— (item, task) -> 研究所需字段组成的 dict | None。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .common import PoliteClient, atomic_write_text, utc_now


def run_tasks(
    client: PoliteClient,
    tasks: list[dict],
    fetch_page,
    minimize,
    out_dir: Path,
    source_name: str,
    max_pages: int,
    manifest_extra: dict | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f".{source_name}_checkpoint.json"
    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
    else:
        state = {"records": {}, "found_by": {}, "done_tasks": [], "task_stats": [], "failures": []}
        # 没有检查点但已有结果文件（例如换了关键词再采一轮）：在其基础上增量合并
        existing = out_dir / f"{source_name}_records.jsonl"
        if existing.exists():
            state["records"] = {
                rec["source_id"]: rec for rec in map(json.loads, existing.read_text(encoding="utf-8").splitlines()) if rec
            }
    records = state["records"]

    def save_checkpoint() -> None:
        atomic_write_text(ckpt_path, json.dumps(state, ensure_ascii=False))

    started = utc_now()
    log_start = len(client.request_log)
    for task in tasks:
        if task["key"] in state["done_tasks"]:
            continue
        page, pages, fetched, total_page = 1, 0, 0, None
        while total_page is None or page <= min(total_page, max_pages):
            result = fetch_page(client, task, page)
            if result is None:
                state["failures"].append({"task": task["key"], "page": page, "time": utc_now()})
                break
            pages += 1
            items, total_page = result
            if not items:
                break
            fetched += len(items)
            for item in items:
                rec = minimize(item, task)
                if rec is None:
                    continue
                sid = rec["source_id"]
                records.setdefault(sid, rec)
                found = state["found_by"].setdefault(sid, [])
                if task["key"] not in found:
                    found.append(task["key"])
            save_checkpoint()
            page += 1
        state["done_tasks"].append(task["key"])
        state["task_stats"].append(
            {"task": task["key"], "pages": pages, "items_fetched": fetched, "total_page_reported": total_page}
        )
        save_checkpoint()

    new_log = client.request_log[log_start:]
    manifest = {
        "source": source_name,
        "user_agent": client.user_agent,
        "robots_txt": client.robots_snapshot(),
        "crawl_window_utc": {"start": started, "end": utc_now()},
        "requests_sent": len(new_log),
        "http_status_counts": dict(Counter(str(e["status"]) for e in new_log)),
        "unique_jobs_total": len(records),
        "unique_jobs_this_run": sum(1 for sid, hits in state["found_by"].items() if any(h in state["done_tasks"] for h in hits)),
        "task_stats": state["task_stats"],
        "failures": state["failures"],
        **(manifest_extra or {}),
    }
    atomic_write_text(
        out_dir / f"{source_name}_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    lines = "".join(json.dumps(records[k], ensure_ascii=False) + "\n" for k in sorted(records))
    atomic_write_text(out_dir / f"{source_name}_records.jsonl", lines)
    ckpt_path.unlink(missing_ok=True)
    return manifest
