"""第二轮核验：按标题检索 arXiv / Crossref，找回凭记忆写错的题录。结果追加到 research/refs_verified.json。"""
import json
import re

import requests

from research.verify_refs import UA, ROOT, arxiv, get


def arxiv_search(title: str) -> list[dict]:
    xml = get("http://export.arxiv.org/api/query", params={"search_query": f'ti:"{title}"', "max_results": 3}).text
    out = []
    for entry in xml.split("<entry>")[1:]:
        out.append({"arxiv_id": re.search(r"<id>http://arxiv.org/abs/([^<v]+)", entry).group(1),
                    "title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S).group(1)).strip(),
                    "authors": re.findall(r"<name>(.*?)</name>", entry), "year": re.search(r"<published>(\d{4})", entry).group(1)})
    return out


def crossref_search(title: str) -> list[dict]:
    m = get("https://api.crossref.org/works", params={"query.bibliographic": title, "rows": 3, "select": "DOI,title,author,issued,container-title,type"}).json()["message"]["items"]
    return [{"doi": i["DOI"], "title": (i.get("title") or [""])[0][:90], "year": (i.get("issued", {}).get("date-parts") or [[None]])[0][0],
             "container": (i.get("container-title") or [""])[0], "first_author": (i.get("author") or [{}])[0].get("family", ""), "type": i.get("type")} for i in m]


if __name__ == "__main__":
    out = {"arxiv_search": {}, "crossref_search": {}}
    for key, title in {"hc3": "How Close is ChatGPT to Human Experts", "m4": "Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection",
                       "outfox": "OUTFOX: LLM-Generated Essay Detection Through In-Context Learning with Adversarially Generated Examples",
                       "ghostbuster": "Ghostbuster: Detecting Text Ghostwritten by Large Language Models",
                       "detective": "LLM-DetectivE: LLM-Generated Text Detection via In-Context Learning",
                       "reliability": "On the Reliability of Watermarks for Large Language Models",
                       "odyssey": "Odyssey of AI Text Detectors",
                       "survey": "A Survey on Detection of LLMs",
                       "conda": "ConDA: Contrastive Domain Adaptation for AI-generated Text Detection"}.items():
        out["arxiv_search"][key] = arxiv_search(title)
        print(key, "->", out["arxiv_search"][key][:2], flush=True)
    for key, title in {"awt": "Adversarial Watermarking Transformer: Towards Tracing and Provenance of Natural Language Generation",
                       "ghostbuster": "Ghostbuster: Detecting Text Ghostwritten by Large Language Models",
                       "hc3": "How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection"}.items():
        out["crossref_search"][key] = crossref_search(title)
        print(key, "->", out["crossref_search"][key], flush=True)
    (ROOT / "research" / "refs_search.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
