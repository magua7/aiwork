"""采集公共组件：统一 User-Agent、遵守 robots.txt、按主机限速、失败退避重试。

所有爬虫都经由 PoliteClient 发请求，"遵守爬虫规范"只在这一处实现：
1. 每个主机首次访问前先读取 robots.txt，被 Disallow 的 URL 直接拒绝。
   按 RFC 9309：robots.txt 返回 4xx 视为无限制；返回 5xx 或不可达时保守地视为全站禁止。
2. 同一主机两次请求之间随机等待 delay_range 秒。
3. 遇到 429/5xx 指数退避重试，最多 max_retries 次；遇到 403 立即停止，不做任何绕过。
4. 每次请求都记入请求日志，随数据集一起保存，便于审计与复现。
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

USER_AGENT = (
    "JD-Skill-ResearchBot/1.0 "
    "(university course project on job-skill analysis; low-rate polite crawler)"
)

# 公司代号使用的固定盐：只用于把公司名映射成稳定代号，盐本身不含任何信息
_COMPANY_SALT = "jd-skill-research/v1"


def company_alias(name: str | None) -> str | None:
    """公司名 -> 稳定代号，例如 C0a3f9b2。同一家公司在整个数据集中代号不变。"""
    if not name:
        return None
    digest = hashlib.sha256((_COMPANY_SALT + name.strip().lower()).encode("utf-8")).hexdigest()
    return "C" + digest[:7]


class RobotsBlocked(RuntimeError):
    """目标 URL 被 robots.txt 禁止。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: Path, text: str) -> None:
    """先写临时文件再替换，避免中断时留下半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class PoliteClient:
    def __init__(
        self,
        delay_range: tuple[float, float] = (3.0, 6.0),
        timeout: int = 30,
        max_retries: int = 3,
        respect_robots: bool = True,
        user_agent: str = USER_AGENT,
    ) -> None:
        self.delay_range = delay_range
        self.timeout = timeout
        self.max_retries = max_retries
        self.respect_robots = respect_robots
        self.user_agent = user_agent
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": user_agent, "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}
        )
        self._parsers: dict[str, RobotFileParser] = {}
        self._robots_text: dict[str, str] = {}
        self._last_hit: dict[str, float] = {}
        self.request_log: list[dict] = []

    @staticmethod
    def _host(url: str) -> str:
        return urlsplit(url).netloc

    def _load_robots(self, url: str) -> RobotFileParser:
        host = self._host(url)
        if host in self._parsers:
            return self._parsers[host]
        parts = urlsplit(url)
        robots_url = f"{parts.scheme}://{host}/robots.txt"
        parser = RobotFileParser()
        resp = None
        text = ""
        try:
            resp = self.session.get(robots_url, timeout=self.timeout)
            self._log("GET", robots_url, resp)
            text = resp.text if resp.status_code == 200 else ""
        except requests.RequestException:
            self._log("GET", robots_url, None)
        if resp is None or resp.status_code >= 500:
            parser.parse(["User-agent: *", "Disallow: /"])
            text = text or "(robots.txt unavailable; host treated as fully disallowed)"
        else:
            parser.parse(text.splitlines())
        self._parsers[host] = parser
        self._robots_text[host] = text
        return parser

    def can_fetch(self, url: str) -> tuple[bool, str]:
        """返回 (是否允许抓取, 原因)。"""
        if not self.respect_robots:
            return True, "robots.txt checking disabled"
        parser = self._load_robots(url)
        allowed = bool(parser.can_fetch(self.user_agent, url))
        reason = "" if allowed else f"disallowed by robots.txt for UA {self.user_agent!r}"
        return allowed, reason

    def _throttle(self, url: str) -> None:
        host = self._host(url)
        target_gap = random.uniform(*self.delay_range)
        elapsed = time.monotonic() - self._last_hit.get(host, 0.0)
        if (remaining := target_gap - elapsed) > 0:
            time.sleep(remaining)
        self._last_hit[host] = time.monotonic()

    def _log(self, method: str, url: str, resp: requests.Response | None) -> None:
        entry = {
            "time": utc_now(),
            "method": method,
            "host": self._host(url),
            "path": urlsplit(url).path,
            "status": None if resp is None else resp.status_code,
            "bytes": None if resp is None else len(resp.content),
        }
        self.request_log.append(entry)

    def request(self, method: str, url: str, **kwargs) -> requests.Response | None:
        """发请求。被 robots 禁止时抛 RobotsBlocked；重试耗尽后返回最后一次的响应或 None。"""
        allowed, reason = self.can_fetch(url)
        if not allowed:
            raise RobotsBlocked(f"{url}: {reason}")
        resp = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(min(60, 5 * 2 ** attempt))
            self._throttle(url)
            try:
                resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
            except requests.RequestException:
                self._log(method, url, None)
                resp = None
                continue
            self._log(method, url, resp)
            if resp.status_code == 403:
                break  # 站点明确拒绝访问：停止，不尝试任何规避手段
            if resp.status_code != 429 and resp.status_code < 500:
                return resp
        return resp

    def robots_snapshot(self) -> dict[str, str]:
        return dict(self._robots_text)
