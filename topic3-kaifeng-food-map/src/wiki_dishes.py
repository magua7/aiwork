"""为菜品 / 特产目录取回维基百科摘要与配图：data/processed/dishes_wiki.json（含 found、匹配关系、摘要是否提到该菜、图片许可）。
匹配规则：作者给出的候选条目名优先（“exact”= 条目名与菜名互含，“alias”= 作者指定的别名 / 上位条目）；
搜索兜底的结果只有与菜名有 >=2 字连续重合时才接受（避免“黄焖鱼”被匹配到“黄鳝”）。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, wiki  # noqa: E402
from src.dishes import DISHES  # noqa: E402


TRAD = str.maketrans("雞湯魚條鴨燒餅鍋貼醬麵涼醃捲蘿蔔滷雞絲麵飯館", "鸡汤鱼条鸭烧饼锅贴酱面凉腌卷萝卜卤鸡丝面饭馆")


def sim(s: str) -> str:
    return s.translate(TRAD).replace(" ", "").replace("（", "(").split("(")[0]


def overlap(a: str, b: str) -> bool:
    a, b = sim(b), sim(a)  # 参数顺序：overlap(菜名, 条目名)
    if a in b or b in a:
        return True
    return any(a[i:i + 3] in b for i in range(len(a) - 2)) or any(b[i:i + 3] in a for i in range(len(b) - 2))


def main() -> None:
    out = []
    for key, name, cat, where, titles in DISHES:
        rec = {"key": key, "name": name, "category": cat, "where": where, "wiki": None, "relation": "", "mentions": False, "image": "", "tried": []}
        for t in titles:
            art = wiki.article(t)
            rec["tried"].append(t)
            if art["found"]:
                ct, cn = sim(art["canonical"]), sim(name)
                text = sim(art["canonical"] + " " + (art.get("extract") or ""))
                mentions = any(sim(x) in text for x in [name] + titles if len(x) >= 2)
                exact = len(ct) >= 2 and (ct == cn or ct in cn or cn in ct)
                if (exact and (art.get("extract") or mentions or ct == cn)) or (mentions and art.get("extract") and (ct in cn or cn in ct or any(sim(t) == ct for t in titles))):
                    rec["wiki"] = art
                    rec["relation"] = "exact" if exact else "alias"
                    rec["mentions"] = mentions
                    break
            time.sleep(0.3)
        if rec["wiki"] is None:
            for t in wiki.search(name)[:3]:
                if not overlap(name, t):
                    continue
                art = wiki.article(t)
                rec["tried"].append(t)
                if art["found"]:
                    text = sim(art["canonical"] + " " + (art.get("extract") or ""))
                    ct, cn = sim(art["canonical"]), sim(name)
                    exact = len(ct) >= 2 and (ct == cn or ct in cn or cn in ct)
                    if (exact and art.get("extract") and art["canonical"] != t) or (art.get("extract") and any(sim(x) in text for x in [name] + titles if len(x) >= 2)):
                        rec["wiki"] = art
                        rec["relation"] = "exact" if exact else "alias"
                        rec["mentions"] = any(sim(x) in text for x in [name] + titles if len(x) >= 2)
                        break
                time.sleep(0.3)
        if rec["wiki"]:
            text = rec["wiki"].get("extract") or ""
            rec["mentions"] = any(x in text for x in [name] + titles if len(x) >= 2)
            rec["image"] = wiki.download_image(rec["wiki"].get("image_thumb") or "", f"dish_{key}")
        out.append(rec)
        w = rec["wiki"] or {}
        print(f"{name}: found={w.get('found')} rel={rec['relation']} mentions={rec['mentions']} title={w.get('canonical')} extract={len(w.get('extract') or '')} img={rec['image']} ({w.get('license')})", flush=True)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    (config.PROCESSED / "dishes_wiki.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
