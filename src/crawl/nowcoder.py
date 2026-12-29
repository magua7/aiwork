"""牛客网（nowcoder.com）职位采集。

数据来源是职位广场页面自身调用的公开接口：
    POST https://nowpick.nowcoder.com/u/job/square-search
该接口无需登录，robots.txt 未禁止该路径；列表返回里已含职位描述正文，因此不再请求详情页。

数据最小化：接口原始返回中带有招聘者的昵称、账号 ID、活跃时间等个人信息，
这些字段在 minimize() 中被直接丢弃，不写入磁盘。公司名称在此处替换为稳定代号，
后续的脱敏与去重在 src/clean.py 中完成。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .common import PoliteClient, company_alias
from .driver import run_tasks

ENDPOINT = "https://nowpick.nowcoder.com/u/job/square-search"
DETAIL_URL = "https://www.nowcoder.com/jobs/detail/{job_id}"
PAGE_SIZE = 20

RECRUIT_TYPES = {1: "校招", 2: "实习", 3: "社招"}

# 取自职位广场前端脚本（main.entry.js）中的学历代码表
EDU_LEVEL = {
    0: "学历不限", 1000: "小学", 2000: "初中", 3000: "高中", 4000: "专科",
    5000: "本科", 5500: "双学位", 6000: "硕士", 7000: "博士", 8000: "博士后",
}


def _squash(text: str | None) -> str:
    return re.sub(r"[ \t\u3000\xa0]+", " ", text or "").strip()


def _ms_to_date(ms: int | None) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def format_salary(item: dict) -> str:
    """与牛客前端的展示规则保持一致。"""
    lo, hi = item.get("salaryMin") or 0, item.get("salaryMax") or 0
    if lo == 0 and hi >= 9_999_999:
        return "薪资面议"
    if item.get("recruitType") == 2:
        return f"{lo}-{hi}元/天"
    if item.get("salaryMonth"):
        return f"{lo}-{hi}K·{item['salaryMonth']}薪"
    return f"{lo}-{hi}K"


def search_page(
    client: PoliteClient, recruit_type: int, page: int, query: str = "", career_job_id: str = ""
) -> dict | None:
    """请求一页职位列表；失败时返回 None。"""
    data = {
        "page": page,
        "pageSize": PAGE_SIZE,
        "random": "false",
        "recommend": "false",
        "jobCity": "",
        "careerJobId": career_job_id,
        "query": query,
        "recruitType": recruit_type,
        "requestFrom": 0,
        "pageSource": 5026,
    }
    headers = {
        "Referer": "https://www.nowcoder.com/jobs/fulltime/center",
        "Origin": "https://www.nowcoder.com",
    }
    resp = client.request("POST", ENDPOINT, data=data, headers=headers)
    if resp is None or resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None
    if payload.get("code") != 0:
        return None
    return payload.get("data") or {}


def minimize(item: dict, task: dict) -> dict | None:
    """只保留研究需要的字段；广告位或没有正文的条目返回 None。"""
    if not item.get("jobName"):
        return None
    try:
        ext = json.loads(item.get("ext") or "{}")
    except (TypeError, ValueError):
        ext = {}
    description = _squash(ext.get("infos"))
    requirements = _squash(ext.get("requirements"))
    if not description and not requirements:
        return None
    company = item.get("recommendInternCompany") or {}
    job_id = str(item.get("id"))
    return {
        "source": "nowcoder",
        "source_id": job_id,
        "url": DETAIL_URL.format(job_id=job_id),
        "title": _squash(item.get("jobName")),
        "recruit_type": RECRUIT_TYPES.get(item.get("recruitType", task["recruit_type"]), "未知"),
        "category_id": item.get("careerJobId"),
        "category_name": task["label"] if task.get("career_job_id") else None,
        "description": description,
        "requirements": requirements,
        "city": item.get("jobCity"),
        "city_list": item.get("jobCityList") or [],
        "edu_level": EDU_LEVEL.get(item.get("eduLevel"), "未标注"),
        "salary_text": format_salary(item),
        "salary_min": item.get("salaryMin"),
        "salary_max": item.get("salaryMax"),
        "salary_month": item.get("salaryMonth"),
        "work_year_text": None,
        "graduation_year": item.get("graduationYear"),
        "site_skill_tags": [t for t in (item.get("jobKeys") or "").split(",") if t],
        "company_alias": company_alias(company.get("companyName")),
        "company_industry": company.get("industryTagNameList") or [],
        "company_scale": company.get("scaleTagName"),
        "company_size": company.get("personScales"),
        "published_at": _ms_to_date(item.get("createTime")),
        "updated_at": _ms_to_date(item.get("updateTime")),
    }


def build_tasks(cfg: dict) -> list[dict]:
    """采集任务 = 职位类别 × 招聘类型 + 关键词 × 招聘类型。"""
    tasks = []
    for cat in cfg["categories"]:
        for rt in cfg["recruit_types"]:
            tasks.append(
                {"key": f"cat:{cat['name']}:{rt}", "label": cat["name"], "career_job_id": str(cat["id"]), "recruit_type": rt}
            )
    for kw in cfg["keywords"]:
        for rt in cfg["recruit_types"]:
            tasks.append({"key": f"kw:{kw}:{rt}", "label": kw, "query": kw, "recruit_type": rt})
    return tasks


def _fetch_page(client: PoliteClient, task: dict, page: int):
    data = search_page(
        client, task["recruit_type"], page, query=task.get("query", ""), career_job_id=task.get("career_job_id", "")
    )
    if data is None:
        return None
    items = [x.get("data") or {} for x in (data.get("datas") or [])]
    return items, int(data.get("totalPage") or 0)


def crawl(cfg: dict, out_dir, source_name: str = "nowcoder") -> dict:
    client = PoliteClient(delay_range=tuple(cfg["delay_seconds"]))
    return run_tasks(
        client,
        build_tasks(cfg),
        _fetch_page,
        minimize,
        out_dir,
        source_name,
        cfg["max_pages_per_task"],
        manifest_extra={"endpoint": ENDPOINT, "config": cfg},
    )
