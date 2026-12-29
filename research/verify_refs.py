"""参考文献核验：每条文献都必须能被机读来源证实，核验结果写入 research/refs_verified.json，
再据此生成 report/refs.bib（不手工誊抄题录）。

来源：Crossref API（DOI 题录）、arXiv API、GitHub API、国家标准全文公开系统检索页、网页 HTTP 状态与标题。
用法：python research/verify_refs.py      （需要代理时先设置环境变量 REFS_PROXY=http://127.0.0.1:7897）
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PROXIES = {"http": os.environ["REFS_PROXY"], "https": os.environ["REFS_PROXY"]} if os.environ.get("REFS_PROXY") else {}
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) JD-Skill-ResearchBot/1.0"}
DOIS = {
    "nist_airmf": "10.6028/NIST.AI.100-1",
    "nist_ai600": "10.6028/NIST.AI.600-1",
    "nist_csf": "10.6028/NIST.CSWP.29",
    "nist_80061": "10.6028/NIST.SP.800-61r2",
    "broder1997": "10.1109/SEQUEN.1997.666900",
    "blondel2008": "10.1088/1742-5468/2008/10/P10008",
    "efron1994": "10.1201/9780429246593",
    "dietterich1998": "10.1162/089976698300017197",
    "greshake2023": "10.1145/3605764.3623985",
    "nguyen2024": "10.18653/v1/2024.nlp4hr-1.3",
    "senger2024": "10.18653/v1/2024.nlp4hr-1.1",
    "menezes2026": "10.1016/j.mex.2026.103907",
    "rfc9309": "10.17487/RFC9309",
}
ARXIV = {"qwen3": "2505.09388", "qwen35omni": "2604.15804", "garak2024": "2406.11036"}
WEB = {
    "owasp2021": "https://owasp.org/Top10/",
    "cac2023": "https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm",
}
GB = {"gbt45654": "45654", "gbt22239": "22239"}
OWASP_REPO = "OWASP/www-project-top-10-for-large-language-model-applications"


def crossref(doi: str) -> dict:
    m = requests.get(f"https://api.crossref.org/works/{doi}", proxies=PROXIES, headers=UA, timeout=40).json()["message"]
    year = None
    for field in ("issued", "published-print", "published-online", "published"):   # 个别旧文献只登记了其中一项
        parts = (m.get(field, {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
            break
    source = "crossref"
    if year is None:                                  # Crossref 没有任何日期字段时，取 DOI 里的年份
        year, source = int(re.search(r"\.((?:19|20)\d{2})\.", doi).group(1)), "doi"
    return {"source": f"https://api.crossref.org/works/{doi}", "doi": doi, "doi_ok": True,
            "title": (m.get("title") or [""])[0], "subtitle": (m.get("subtitle") or [""])[0] if m.get("subtitle") else "",
            "authors": [(a.get("family") or a.get("name") or "", a.get("given") or "") for a in m.get("author", [])],
            "year": year, "year_source": source, "container": (m.get("container-title") or [""])[0],
            "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"),
            "publisher": m.get("publisher"), "type": m.get("type")}


def arxiv(aid: str) -> dict:
    xml = requests.get("http://export.arxiv.org/api/query", params={"id_list": aid}, proxies=PROXIES, headers=UA, timeout=40).text
    if "<entry>" not in xml:
        return {"source": f"http://export.arxiv.org/api/query?id_list={aid}", "arxiv_id": aid, "ok": False, "error": xml[:160], "authors": []}
    entry = xml.split("<entry>", 1)[1]
    return {"source": f"http://export.arxiv.org/api/query?id_list={aid}", "arxiv_id": aid, "ok": True,
            "title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S).group(1)).strip(),
            "authors": re.findall(r"<name>(.*?)</name>", entry),
            "year": re.search(r"<published>(\d{4})", entry).group(1)}


def web(key: str, url: str) -> dict:
    r = requests.get(url, proxies=PROXIES, headers={**UA, "Accept-Language": "zh-CN,zh;q=0.9"}, timeout=40)
    r.encoding = r.apparent_encoding if "cac.gov.cn" in url else r.encoding
    title = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.S | re.I)
    return {"source": url, "ok": r.status_code == 200 and bool(title), "status": r.status_code,
            "title": re.sub(r"\s+", " ", title.group(1)).strip() if title else ""}


def gb(code: str) -> dict:
    url = f"https://openstd.samr.gov.cn/bzgk/gb/std_list?p.p1=0&p.p90=circulation_date&p.p91=desc&p.p2={code}"
    r = requests.get(url, proxies=PROXIES, headers=UA, timeout=40)
    r.encoding = "utf-8"
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", r.text, re.S):
        cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if cells and cells[0] == "1" and "现行" in cells:
            return {"source": url, "ok": True, "code": cells[1], "name": cells[4], "state": cells[6],
                    "issued": cells[7][:10], "effective": cells[8][:10],
                    "hcno": re.findall(r"([0-9A-F]{20,})", row)[0]}
    return {"source": url, "ok": False}


def owasp() -> dict:
    api = f"https://api.github.com/repos/{OWASP_REPO}"
    repo = requests.get(api, proxies=PROXIES, headers=UA, timeout=40).json()
    tree = requests.get(f"{api}/git/trees/main?recursive=1", proxies=PROXIES, headers=UA, timeout=40).json()
    files = sorted(t["path"] for t in tree.get("tree", []) if re.match(r"2_0_vulns/LLM\d\d_.*\.md$", t["path"]))
    preface = requests.get(f"{api}/contents/2_0_vulns/LLM00_Preface.md", proxies=PROXIES, headers=UA, timeout=40).json()
    import base64
    text = base64.b64decode(preface["content"]).decode("utf-8", "ignore")
    return {"source": api, "ok": bool(files) and "2025" in text, "html_url": repo.get("html_url"),
            "description": repo.get("description"), "files": files, "preface_mentions_2025": "2025" in text}


def main() -> None:
    out = {"doi": {}, "arxiv": {}, "web": {}, "gb": {}, "github": {}}
    for key, doi in DOIS.items():
        out["doi"][key] = crossref(doi)
    for key, aid in ARXIV.items():
        out["arxiv"][key] = arxiv(aid)
    for key, url in WEB.items():
        out["web"][key] = web(key, url)
    for key, code in GB.items():
        out["gb"][key] = gb(code)
    out["github"]["owasp_llm_top10_2025"] = owasp()
    (ROOT / "research" / "refs_verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for group, items in out.items():
        for key, rec in items.items():
            name = rec.get("title") or rec.get("name") or rec.get("description") or ""
            print(f"{group:7s} {key:24s} ok={rec.get('ok', rec.get('doi_ok'))!s:5s} {rec.get('year', rec.get('issued', ''))!s:12s} {name[:70]}")
    bib = build_bib(out)
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "refs.bib").write_text(bib, encoding="utf-8")
    print(f"\nrefs.bib: {bib.count('@')} entries")


def authors_bib(authors, limit: int | None = None) -> str:
    return " and ".join(f"{family}, {given}" if given else f"{{{family}}}" for family, given in (authors[:limit] if limit else authors))


def build_bib(v: dict) -> str:
    """用已核验的题录拼 BibTeX；花括号是字面量，不走 f-string。"""
    d, a, w, g = v["doi"], v["arxiv"], v["web"], v["gb"]
    gh = v["github"]["owasp_llm_top10_2025"]
    e = []

    def add(kind, key, **fields):
        body = ",\n  ".join(f"{k} = {{{val}}}" for k, val in fields.items() if val not in ("", None))
        e.append("@%s{%s,\n  %s}\n" % (kind, key, body))

    add("online", "owasp_llm2025", author="OWASP Foundation", title="OWASP Top 10 for Large Language Model Applications and Generative AI 2025",
        year="2025", url=gh["html_url"], note="目录 2\_0\_vulns/，经 GitHub API 核验")
    add("online", "owasp2021", author="OWASP Foundation", title="OWASP Top 10", year="2021", url=w["owasp2021"]["source"])
    add("techreport", "nist_airmf", author=authors_bib(d["nist_airmf"]["authors"]), title=d["nist_airmf"]["title"],
        institution="National Institute of Standards and Technology", number="NIST AI 100-1", year=d["nist_airmf"]["year"], doi=d["nist_airmf"]["doi"])
    add("techreport", "nist_ai600", author=authors_bib(d["nist_ai600"]["authors"]),
        title=(d["nist_ai600"]["title"] + " " + d["nist_ai600"]["subtitle"]).strip(),
        institution="National Institute of Standards and Technology", number="NIST AI 600-1", year=d["nist_ai600"]["year"], doi=d["nist_ai600"]["doi"])
    add("techreport", "nist_csf", author=authors_bib(d["nist_csf"]["authors"]), title=d["nist_csf"]["title"],
        institution="National Institute of Standards and Technology", number="NIST CSWP 29", year=d["nist_csf"]["year"], doi=d["nist_csf"]["doi"])
    add("techreport", "nist_80061", author=authors_bib(d["nist_80061"]["authors"]), title="Computer Security Incident Handling Guide",
        institution="National Institute of Standards and Technology", number="NIST SP 800-61 Rev. 2", year=d["nist_80061"]["year"], doi=d["nist_80061"]["doi"])
    limited = {"greshake2023": 6, "nguyen2024": 6, "senger2024": 6, "menezes2026": 6}
    for key in ("broder1997", "blondel2008", "greshake2023", "nguyen2024", "senger2024", "menezes2026", "dietterich1998", "rfc9309"):
        r = d[key]
        kind = "inproceedings" if r["type"] in ("proceedings-article", "book-chapter") else ("article" if r["type"] == "journal-article" else "techreport")
        add(kind, key, author=authors_bib(r["authors"], limited.get(key)), title=r["title"],
            **{("booktitle" if kind == "inproceedings" else "journal" if kind == "article" else "institution"): r["container"]},
            year=r["year"], volume=r["volume"] or "", number=r["issue"] or "", pages=(r["page"] or "").replace("-", "--"), doi=r["doi"])
    add("book", "efron1994", author=authors_bib(d["efron1994"]["authors"]), title=d["efron1994"]["title"],
        publisher=d["efron1994"]["publisher"], year=d["efron1994"]["year"], doi=d["efron1994"]["doi"])
    for key in ("qwen3", "qwen35omni", "garak2024"):
        r = a[key]
        if not r.get("ok"):
            continue
        add("online", key, author=" and ".join(n.strip() for n in r["authors"][:6 if key == "qwen3" else 4]), title=r["title"],
            year=r["year"], eprint=r["arxiv_id"], archivePrefix="arXiv", url="https://arxiv.org/abs/" + r["arxiv_id"])
    add("standard", "gbt45654", author="国家市场监督管理总局 and 国家标准化管理委员会", title=g["gbt45654"]["name"],
        number="GB/T 45654-2025", year="2025", address="北京", url="https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?hcno=" + g["gbt45654"]["hcno"])
    add("standard", "gbt22239", author="国家市场监督管理总局 and 国家标准化管理委员会", title=g["gbt22239"]["name"],
        number="GB/T 22239-2019", year="2019", address="北京", url="https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?hcno=" + g["gbt22239"]["hcno"])
    add("online", "cac2023", author="国家互联网信息办公室 and 国家发展和改革委员会 and 教育部 and 科学技术部 and 工业和信息化部 and 公安部 and 国家广播电视总局",
        title="生成式人工智能服务管理暂行办法", year="2023", url=w["cac2023"]["source"])
    return "\n".join(e)


if __name__ == "__main__":
    main()
