"""采集入口：python -m src.crawl.run_crawl --source nowcoder|tencent"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import nowcoder, tencent

ROOT = Path(__file__).resolve().parents[2]
CRAWLERS = {"nowcoder": nowcoder.crawl, "tencent": tencent.crawl}


def main() -> None:
    parser = argparse.ArgumentParser(description="采集公开招聘 JD（遵守 robots.txt，限速，可断点续跑）")
    parser.add_argument("--source", choices=sorted(CRAWLERS), required=True)
    parser.add_argument("--config", default=str(ROOT / "config" / "crawl_sources.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "raw"))
    args = parser.parse_args()

    all_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    manifest = CRAWLERS[args.source](all_cfg[args.source], Path(args.out), source_name=args.source)
    summary = {k: manifest.get(k) for k in ("source", "unique_jobs_total", "unique_jobs_this_run", "requests_sent", "http_status_counts")}
    summary["failed_requests"] = len(manifest["failures"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
