"""腾讯招聘官网（careers.tencent.com）社招职位采集。

数据来源是官网公开接口，无需登录，站点没有 robots.txt（返回 404 页面，按 RFC 9309 视为无限制）：
    GET /tencentcareer/api/post/Query     职位搜索（返回岗位职责 Responsibility）
    GET /tencentcareer/api/post/ByPostId  职位详情（返回任职要求 Requirement）
每个职位的详情各需一次请求，所以先用标题做粗筛，只为可能相关的职位请求详情，减少请求量。
腾讯招聘代表的是单一雇主，在数据集中用 source 列标记，分析时可按来源分层。
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime

from src.lexicon import relevance, title_suggests_scope

from .common import PoliteClient, company_alias
from .driver import run_tasks

QUERY_ENDPOINT = "https://careers.tencent.com/tencentcareer/api/post/Query"
DETAIL_ENDPOINT = "https://careers.tencent.com/tencentcareer/api/post/ByPostId"
PAGE_SIZE = 20
HEADERS = {"Referer": "https://careers.tencent.com/"}
DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def _squash(text: str | None) -> str:
    return re.sub(r"[ \t\u3000\xa0]+", " ", text or "").strip()


def _date(text: str | None) -> str | None:
    m = DATE_RE.search(text or "")
    return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else None


def _get_json(client: PoliteClient, url: str, params: dict) -> dict | None:
    params = {"timestamp": int(time.time() * 1000), "language": "zh-cn", **params}
    resp = client.request("GET", url, params=params, headers=HEADERS)
    if resp is None or resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None
    return payload if payload.get("Code") == 200 else None


def may_be_relevant(post: dict) -> bool:
    """用清洗阶段的同一套规则先看标题和职责；标题本身像网工/网安岗位的也保留，留待清洗阶段再判。"""
    title = post.get("RecruitPostName") or ""
    text = title + "\n" + (post.get("Responsibility") or "")
    return bool(relevance(title, text)[0]) or title_suggests_scope(title)


def _fetch_page(client: PoliteClient, task: dict, page: int):
    data = _get_json(
        client, QUERY_ENDPOINT,
        {"keyword": task["query"], "pageIndex": page, "pageSize": PAGE_SIZE, "area": "cn"},
    )
    if not data:
        return None
    posts = [p for p in (data.get("Data") or {}).get("Posts") or [] if p.get("PostId")]
    for post in posts:
        if not may_be_relevant(post):
            continue
        detail = _get_json(client, DETAIL_ENDPOINT, {"postId": post["PostId"]})
        post["Detail"] = (detail or {}).get("Data") or {}
    total_pages = math.ceil(int((data.get("Data") or {}).get("Count") or 0) / PAGE_SIZE)
    return posts, total_pages


def minimize(post: dict, task: dict) -> dict | None:
    if not post.get("Detail"):
        return None
    detail = post["Detail"]
    return {
        "source": "tencent",
        "source_id": str(post["PostId"]),
        "url": post.get("PostURL"),
        "title": _squash(post.get("RecruitPostName")),
        "recruit_type": "社招",
        "category_id": None,
        "category_name": post.get("CategoryName"),
        "description": _squash(detail.get("Responsibility")),
        "requirements": _squash(detail.get("Requirement")),
        "city": post.get("LocationName"),
        "city_list": re.split(r"[/、,，\s]+", post.get("LocationName") or ""),
        "edu_level": "未标注",
        "salary_text": "未标注",
        "salary_min": None,
        "salary_max": None,
        "salary_month": None,
        "work_year_text": post.get("RequireWorkYearsName"),
        "graduation_year": None,
        "site_skill_tags": [],
        "company_alias": company_alias("腾讯"),
        "company_industry": [],
        "company_scale": None,
        "company_size": None,
        "published_at": _date(detail.get("LastUpdateTime")),
        "updated_at": _date(detail.get("LastUpdateTime")),
    }


def build_tasks(cfg: dict) -> list[dict]:
    return [{"key": f"kw:{kw}", "label": kw, "query": kw} for kw in cfg["keywords"]]


def crawl(cfg: dict, out_dir, source_name: str = "tencent") -> dict:
    client = PoliteClient(delay_range=tuple(cfg["delay_seconds"]))
    return run_tasks(
        client,
        build_tasks(cfg),
        _fetch_page,
        minimize,
        out_dir,
        source_name,
        cfg["max_pages_per_task"],
        manifest_extra={"endpoints": [QUERY_ENDPOINT, DETAIL_ENDPOINT], "config": cfg},
    )
