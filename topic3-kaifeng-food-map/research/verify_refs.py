"""参考文献核验：每条文献都要被机读来源证实（Crossref DOI / arXiv 编号 / 网页可达），据此生成 report/refs.bib。
用法：python research/verify_refs.py"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Hometown-Food-Map-ResearchBot/1.0 (course work)"}
DOIS = {
    "min2019food": "10.1145/3329168",
    "hahlay2008osm": "10.1109/MPRV.2008.80",
    "ji2023hallucination": "10.1145/3571730",
    "chen2024m3": "10.18653/v1/2024.findings-acl.137",
}
ARXIV = {
    "lewis2020rag": "2005.11401", "wang2023selfconsistency": "2203.11171", "manakul2023selfcheckgpt": "2303.08896",
    "dhuliawala2023cov": "2309.11495", "min2023factscore": "2305.14251", "zheng2023llmjudge": "2306.05685",
    "he2023llmrec": "2305.19860", "feng2023chatgptrec": "2305.02182", "xie2024travelplanner": "2402.01622",
    "xiao2023cpack": "2309.07597", "qwen3": "2505.09388", "abdollahpouri2019popularity": "1907.13286",
    "es2023ragas": "2309.15217",
}
WEB = {
    "siliconflow_pricing": "https://siliconflow.cn/pricing", "glmz1": "https://huggingface.co/THUDM/GLM-Z1-9B-0414",
    "bge_reranker": "https://huggingface.co/BAAI/bge-reranker-v2-m3", "kolors_hf": "https://huggingface.co/Kwai-Kolors/Kolors",
    "osrm": "http://project-osrm.org/", "folium": "https://python-visualization.github.io/folium/", "nominatim": "https://nominatim.org/",
    "osm_copyright": "https://www.openstreetmap.org/copyright", "ctrip_kaifeng": "https://you.ctrip.com/restaurantlist/kaifeng165/p1.html",
}


def crossref(doi: str) -> dict:
    m = requests.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=50).json()["message"]
    year = None
    for f in ("issued", "published-print", "published-online", "published"):
        parts = (m.get(f, {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
            break
    return {"kind": "doi", "doi": doi, "title": (m.get("title") or [""])[0], "authors": [(a.get("family") or a.get("name") or "", a.get("given") or "") for a in m.get("author", [])],
            "year": year, "container": (m.get("container-title") or [""])[0], "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"), "publisher": m.get("publisher")}


def arxiv(aid: str) -> dict:
    xml = requests.get("http://export.arxiv.org/api/query", params={"id_list": aid}, headers=UA, timeout=60).text
    if "<entry>" not in xml or "<title>Error</title>" in xml:
        return {"kind": "arxiv", "arxiv_id": aid, "ok": False, "error": xml[:200]}
    entry = xml.split("<entry>", 1)[1]
    return {"kind": "arxiv", "arxiv_id": aid, "ok": True, "title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S).group(1)).strip(),
            "authors": re.findall(r"<name>(.*?)</name>", entry), "year": re.search(r"<published>(\d{4})", entry).group(1)}


def web(key: str, url: str) -> dict:
    try:
        r = requests.get(url, headers=UA, timeout=40)
        t = re.search(r"<title[^>]*>(.*?)</title>", r.text, flags=re.S | re.I)
        return {"kind": "web", "url": url, "ok": r.status_code == 200, "status": r.status_code, "title": re.sub(r"\s+", " ", t.group(1)).strip()[:120] if t else ""}
    except Exception as e:
        return {"kind": "web", "url": url, "ok": False, "error": type(e).__name__}


def main() -> None:
    out = {}
    for k, d in DOIS.items():
        try:
            out[k] = crossref(d)
            print(f"[doi] {k}: {out[k]['title'][:70]} ({out[k]['year']})")
        except Exception as e:
            out[k] = {"kind": "doi", "doi": d, "ok": False, "error": str(e)[:100]}
            print(f"[doi] {k}: FAILED {e}")
    for k, a in ARXIV.items():
        out[k] = arxiv(a)
        print(f"[arxiv] {k}: {'OK ' + out[k].get('title', '')[:70] if out[k].get('ok') else 'FAILED ' + out[k].get('error', '')[:80]} ({out[k].get('year')})")
    for k, u in WEB.items():
        out[k] = web(k, u)
        print(f"[web] {k}: {out[k].get('status')} {out[k].get('title', '')[:60]}")
    (ROOT / "research" / "refs_verified.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
