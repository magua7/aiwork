"""参考文献核验：每条文献都必须能被机读来源证实，结果写入 research/refs_verified.json，再据此生成 report/refs.bib
（不手工誊抄题录；第一轮核验曾把 6 条凭记忆写下的 DOI 判为错误，已按标题检索更正）。

来源：Crossref API（DOI 题录）、arXiv API（按编号）、国家标准全文公开系统、网页 HTTP 状态与标题。
用法：python research/verify_refs.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Text-Detector-ResearchBot/1.0 (course work)"}
DOIS = {
    "gltr2019": "10.18653/v1/P19-3019",
    "ippolito2020": "10.18653/v1/2020.acl-main.164",
    "liang2023biased": "10.1016/j.patter.2023.100779",
    "weberwulff2023": "10.1007/s40979-023-00146-z",
    "dathathri2024": "10.1038/s41586-024-08025-4",
    "boucher2022bad": "10.1109/SP46214.2022.9833641",
    "chen2024m3": "10.18653/v1/2024.findings-acl.137",
    "abdelnabi2021awt": "10.1109/sp40001.2021.00083",
    "verma2024ghostbuster": "10.18653/v1/2024.naacl-long.95",
}
ARXIV = {
    "kirchenbauer2023": "2301.10226", "kirchenbauer2024reliability": "2306.04634", "sadasivan2023": "2303.11156",
    "mitchell2023detectgpt": "2301.11305", "bao2024fastdetectgpt": "2310.05130", "hans2024binoculars": "2401.12070",
    "yang2023dnagpt": "2305.17359", "hu2023radar": "2307.03838", "zhao2024unigram": "2306.17439", "kuditipudi2024": "2307.15593",
    "solaiman2019": "1908.09203", "zellers2019grover": "1905.12616", "liang2024mapping": "2404.01268", "krishna2023paraphrase": "2303.13408",
    "qwen3": "2505.09388", "guo2023hc3": "2301.07597", "wang2024m4": "2305.14902", "koike2024outfox": "2307.11729",
    "yang2023survey": "2310.15654", "bhattacharjee2023conda": "2309.03992", "proehl2024benchmark": "2406.11670",
}
WEB = {
    "cac2023": "https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm",
    "cac2025labels": "https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm",
    "sklearn": "https://jmlr.org/papers/v12/pedregosa11a.html",
    "hc3chinese": "https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese",
    "gptzero": "https://gptzero.me",
    "siliconflow_pricing": "https://siliconflow.cn/pricing",
    "qwen36": "https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
    "glmz1": "https://huggingface.co/THUDM/GLM-Z1-9B-0414",
}
GB = {"gb45438": "45438"}


def get(url: str, **kw) -> requests.Response:
    return requests.get(url, headers=UA, timeout=50, **kw)


def crossref(doi: str) -> dict:
    m = get(f"https://api.crossref.org/works/{doi}").json()["message"]
    year = None
    for field in ("issued", "published-print", "published-online", "published"):
        parts = (m.get(field, {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
            break
    return {"source": f"https://api.crossref.org/works/{doi}", "doi": doi, "doi_ok": True,
            "title": (m.get("title") or [""])[0], "authors": [(a.get("family") or a.get("name") or "", a.get("given") or "") for a in m.get("author", [])],
            "year": year, "container": (m.get("container-title") or [""])[0], "volume": m.get("volume"), "issue": m.get("issue"),
            "page": m.get("page"), "publisher": m.get("publisher"), "type": m.get("type")}


def arxiv(aid: str) -> dict:
    xml = get("http://export.arxiv.org/api/query", params={"id_list": aid}).text
    if "<entry>" not in xml or "<title>Error</title>" in xml:
        return {"source": f"http://export.arxiv.org/api/query?id_list={aid}", "arxiv_id": aid, "ok": False, "error": xml[:160], "authors": []}
    entry = xml.split("<entry>", 1)[1]
    return {"source": f"http://export.arxiv.org/api/query?id_list={aid}", "arxiv_id": aid, "ok": True,
            "title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S).group(1)).strip(),
            "authors": re.findall(r"<name>(.*?)</name>", entry), "year": re.search(r"<published>(\d{4})", entry).group(1)}


def web(key: str, url: str) -> dict:
    try:
        r = get(url)
        r.encoding = r.apparent_encoding if "cac.gov.cn" in url else r.encoding
        title = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.S | re.I)
        return {"source": url, "ok": r.status_code == 200 and bool(title), "status": r.status_code,
                "title": re.sub(r"\s+", " ", title.group(1)).strip()[:120] if title else ""}
    except requests.RequestException as exc:
        return {"source": url, "ok": False, "error": str(exc)[:120]}


def gb(code: str) -> dict:
    url = f"https://openstd.samr.gov.cn/bzgk/gb/std_list?p.p1=0&p.p90=circulation_date&p.p91=desc&p.p2={code}"
    r = get(url)
    r.encoding = "utf-8"
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", r.text, re.S):
        cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if cells and cells[0] == "1":
            return {"source": url, "ok": True, "code": cells[1], "name": cells[4], "state": cells[6], "issued": cells[7][:10],
                    "effective": cells[8][:10], "hcno": (re.findall(r"([0-9A-F]{20,})", row) or [""])[0]}
    return {"source": url, "ok": False}


def verify() -> dict:
    out = {"doi": {}, "arxiv": {}, "web": {}, "gb": {}}
    for group, items, fn in (("doi", DOIS, crossref), ("arxiv", ARXIV, arxiv), ("web", WEB, web), ("gb", GB, gb)):
        for key, value in items.items():
            try:
                out[group][key] = fn(value) if group != "web" else fn(key, value)
            except Exception as exc:                       # noqa: BLE001
                out[group][key] = {"source": value, "ok": False, "error": str(exc)[:120]}
            rec = out[group][key]
            print(f"{group:6s} {key:26s} ok={rec.get('ok', rec.get('doi_ok'))!s:5s} {rec.get('year', rec.get('issued', ''))!s:10s} "
                  f"{(rec.get('title') or rec.get('name') or rec.get('error', ''))[:80]}", flush=True)
    return out


def authors_bib(authors, limit: int | None = None) -> str:
    return " and ".join(f"{family}, {given}" if given else f"{{{family}}}" for family, given in (authors[:limit] if limit else authors))


def arxiv_authors(names: list[str]) -> str:
    return " and ".join(f"{n.rsplit(' ', 1)[-1]}, {n.rsplit(' ', 1)[0]}" if " " in n else n for n in names[:8]) + (" and others" if len(names) > 8 else "")


def build_bib(v: dict) -> str:
    """用已核验的题录拼 BibTeX。"""
    d, a, w, g = v["doi"], v["arxiv"], v["web"], v["gb"]
    e = []

    def protect(title: str) -> str:
        return re.sub(r"(?<![A-Za-z{])([A-Za-z]*[A-Z][A-Za-z]*[A-Z][A-Za-z-]*)(?![A-Za-z}])", lambda m: "{" + m.group(1) + "}", title)

    def add(kind, key, **fields):
        if "title" in fields and fields["title"]:
            fields["title"] = protect(fields["title"])
        body = ",\n  ".join(f"{k} = {{{val}}}" for k, val in fields.items() if val not in ("", None))
        e.append("@%s{%s,\n  %s}\n" % (kind, key, body))

    for key, r in d.items():
        if not r.get("doi_ok"):
            continue
        kind = "inproceedings" if r["type"] in ("proceedings-article", "book-chapter") else "article"
        add(kind, key, author=authors_bib(r["authors"], 8), title=r["title"],
            **{("booktitle" if kind == "inproceedings" else "journal"): r["container"]},
            year=r["year"], volume=r["volume"] or "", number=r["issue"] or "", pages=(r["page"] or "").replace("-", "--"),
            publisher=r["publisher"] or "", doi=r["doi"])
    for key, r in a.items():
        if not r.get("ok"):
            continue
        add("misc", key, author=arxiv_authors(r["authors"]), title=r["title"], year=r["year"], eprint=r["arxiv_id"],
            archivePrefix="arXiv", primaryClass="cs.CL", url="https://arxiv.org/abs/" + r["arxiv_id"])
    add("misc", "sklearn", author="Pedregosa, Fabian and Varoquaux, Ga{{\\'e}}l and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and "
        "Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron and Dubourg, Vincent and others", title="Scikit-learn: Machine Learning in Python",
        year="2011", howpublished="Journal of Machine Learning Research 12: 2825--2830", url=w["sklearn"]["source"])
    add("misc", "hc3chinese", author="{{Hello-SimpleAI}}", title="HC3-Chinese: Human ChatGPT Comparison Corpus (Chinese)", year="2023",
        howpublished="Hugging Face 数据集，许可证 CC-BY-SA-4.0", url=w["hc3chinese"]["source"])
    add("misc", "qwen36", author="{{Qwen Team}}", title="Qwen3.6-35B-A3B", year="2026", howpublished="Hugging Face 模型页", url=w["qwen36"]["source"])
    add("misc", "glmz1", author="{{Zhipu AI / THUDM}}", title="GLM-Z1-9B-0414", year="2024", howpublished="Hugging Face 模型页", url=w["glmz1"]["source"])
    add("misc", "gptzero", author="{{GPTZero}}", title="GPTZero: AI Detector", year="2024", url=w["gptzero"]["source"])
    add("misc", "siliconflow_pricing", author="{{硅基流动}}", title="大模型 API 价格方案", year="2026", url=w["siliconflow_pricing"]["source"],
        note="2026-12-31 查询")
    add("standard", "gb45438", author="国家市场监督管理总局 and 国家标准化管理委员会", title=g["gb45438"]["name"], number="GB 45438-2025",
        year="2025", address="北京", url="https://openstd.samr.gov.cn/bzgk/gb/newGbInfo?hcno=" + g["gb45438"]["hcno"])
    add("online", "cac2023", author="国家互联网信息办公室 and others", title="生成式人工智能服务管理暂行办法", year="2023", url=w["cac2023"]["source"])
    add("online", "cac2025labels", author="国家互联网信息办公室 and others", title="人工智能生成合成内容标识办法", year="2025", url=w["cac2025labels"]["source"])
    return "\n".join(e)


def main() -> None:
    import sys
    if "--bib-only" in sys.argv:
        out = json.loads((ROOT / "research" / "refs_verified.json").read_text(encoding="utf-8"))
    else:
        out = verify()
    (ROOT / "research" / "refs_verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [f"{g}:{k}" for g, items in out.items() for k, r in items.items() if not r.get("ok", r.get("doi_ok"))]
    bib = build_bib(out)
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "refs.bib").write_text(bib, encoding="utf-8")
    print(f"\nrefs.bib: {bib.count('@')} entries; unverified (excluded): {bad}")


if __name__ == "__main__":
    main()
