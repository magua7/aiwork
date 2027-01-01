"""测试各类页面能否直接读取：携程 html5 单店页、携程美食林榜单页、搜狐文章、什么值得买、今日头条、城市地图8、本地宝、政府页。每页只打印长度与关键字出现次数。"""
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src import search_harvest as sh  # noqa: E402

PAGES = [
    ("ctrip_html5", "https://gs.ctrip.com/html5/you/foods/fooddetail/165/15451252.html"),
    ("ctrip_food", "https://you.ctrip.com/food/kaifeng165/107296.html"),
    ("ctrip_fooditem", "https://you.ctrip.com/fooditem/kaifeng165/7755973-p1.html"),
    ("sohu", "https://www.sohu.com/a/1096526346_121285248"),
    ("chihe_sohu", "https://chihe.sohu.com/a/868822418_121963337"),
    ("smzdm", "https://post.smzdm.com/p/anvo39x7/"),
    ("toutiao", "https://www.toutiao.com/article/7623309894833259035/"),
    ("163", "https://www.163.com/dy/article/KOV5AC7V0556KRN0.html"),
    ("qq", "https://news.qq.com/rain/a/20261031A04MKB00"),
    ("thepaper", "https://www.thepaper.cn/newsDetail_forward_27062258"),
    ("sina", "https://k.sina.cn/article_7880068208_1d5b04c7006801hgn0.html"),
    ("city8", "https://ditu.city8.com/kaifeng/cater/867ozg7ch5s3b5255c"),
    ("bendibao", "https://m.kf.bendibao.com/meishi/19693.shtm"),
    ("gov", "https://www.kaifeng.gov.cn/kfsrmzfwz/ssjfy/pc/content/content_1792740021543161856.html"),
    ("cncn", "https://kaifeng.cncn.com/store/1668/"),
    ("dianping", "http://www.dianping.com/shop/57008083"),
]
s = requests.Session()
s.headers.update(sh.UA)
for name, url in PAGES:
    try:
        time.sleep(3)
        r = s.get(url, timeout=30)
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S)
        plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
        keys = {k: plain.count(k) for k in ["人均", "地址", "推荐菜", "特色菜", "营业时间", "开封"]}
        lat = re.search(r"(?:lat|latitude)[\"']?\s*[:=]\s*[\"']?(\d{2}\.\d{4,})", r.text)
        m = re.search(r".{0,30}人均.{0,50}", plain)
        print(f"{name}: status {r.status_code}, bytes {len(r.text)}, plain {len(plain)}, {keys}, lat={lat.group(1) if lat else None}, ctx={(m.group(0) if m else '')[:70]!r}")
    except Exception as e:
        print(f"{name}: ERR {type(e).__name__} {str(e)[:100]}")
