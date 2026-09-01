from __future__ import annotations

import json
import re
from html import unescape
from urllib.parse import urljoin

import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept": "text/html,application/json,application/pdf;q=0.9,*/*;q=0.8",
}

URLS = [
    "https://api2.openreview.net/notes?id=nYyfpPubnW",
    "https://api.openreview.net/notes?id=nYyfpPubnW",
    "https://openreview.net/forum?id=nYyfpPubnW",
    "https://icml.cc/virtual/2026/poster/61713",
    "https://www.lamda.nju.edu.cn/zhangzz/",
    "https://www.lamda.nju.edu.cn/zhangzz/publications.htm",
    "https://www.lamda.nju.edu.cn/zhangzz/publications.html",
]


def walk(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_path = f"{path}.{k}"
            if any(term in str(k).lower() for term in ("pdf", "attachment", "content", "title")):
                text = repr(v)
                if len(text) > 1200:
                    text = text[:1200] + "..."
                print(f"JSON {new_path} = {text}")
            walk(v, new_path)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]")


def inspect(url: str) -> None:
    print("\n" + "=" * 100)
    print("URL", url)
    try:
        r = requests.get(url, headers=HEADERS, timeout=(30, 90), allow_redirects=True)
    except Exception as exc:
        print("REQUEST_ERROR", repr(exc))
        return
    print("STATUS", r.status_code)
    print("FINAL", r.url)
    print("CTYPE", r.headers.get("content-type"))
    print("LENGTH", len(r.content))
    print("DISPOSITION", r.headers.get("content-disposition"))
    head = r.content[:300]
    print("HEAD_BYTES", repr(head))

    ctype = (r.headers.get("content-type") or "").lower()
    if "json" in ctype or r.text.lstrip().startswith(("{", "[")):
        try:
            data = r.json()
            print("JSON_TOP_KEYS", list(data) if isinstance(data, dict) else type(data).__name__)
            walk(data)
        except Exception as exc:
            print("JSON_ERROR", repr(exc))

    if "html" in ctype or b"<html" in r.content[:1000].lower() or b"<!doctype" in r.content[:1000].lower():
        text = unescape(r.text)
        title_match = re.search(r"<title[^>]*>(.*?)</title>", text, flags=re.I | re.S)
        if title_match:
            print("HTML_TITLE", re.sub(r"\s+", " ", title_match.group(1)).strip())
        hrefs = re.findall(r"href\s*=\s*['\"]([^'\"]+)['\"]", text, flags=re.I)
        candidates = []
        for href in hrefs:
            full = urljoin(r.url, href)
            lower = full.lower()
            if any(term in lower for term in ("pdf", "nyyfppubnw", "61713", "disentangled", "dmawm", "openreview")):
                candidates.append(full)
        print("CANDIDATE_HREFS", json.dumps(sorted(set(candidates)), ensure_ascii=False, indent=2))
        for pattern in ("Learning Disentangled", "DMAWM", "nYyfpPubnW", "61713"):
            idx = text.lower().find(pattern.lower())
            if idx >= 0:
                print(f"CONTEXT[{pattern}]", re.sub(r"\s+", " ", text[max(0, idx-800):idx+1800])[:2600])


for item in URLS:
    inspect(item)
