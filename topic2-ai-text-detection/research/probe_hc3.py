"""HC3 文件清单与 Range 分段支持探测（只取几百字节，不下载数据集）。"""
import requests
import urllib3

urllib3.disable_warnings()
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AI-Text-Detector-CourseBot/1.0 (course research)"}
r = requests.get("https://hf-mirror.com/api/datasets/Hello-SimpleAI/HC3/tree/main", headers=UA, timeout=25)
for f in r.json():
    print(f.get("type"), f.get("path"), f.get("size"))
for path in [f["path"] for f in r.json() if f.get("lfs")]:
    url = f"https://hf-mirror.com/datasets/Hello-SimpleAI/HC3/resolve/main/{path}"
    r = requests.get(url, headers={**UA, "Range": "bytes=0-1535"}, timeout=40, stream=True)
    first = next(r.iter_content(1536), b"")
    print(path, "status", r.status_code, "content-range", r.headers.get("Content-Range"), "len", r.headers.get("Content-Length"))
    print("  head:", first[:200].decode("utf-8", "ignore"))
    r.close()
