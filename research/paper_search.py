#!/usr/bin/env python3
"""Search scientific papers with public OpenAlex, arXiv and Crossref endpoints.

No secrets or third-party Python packages required. Reports the provider of
each real search result; fails rather than manufacturing citations.
"""
import argparse
import datetime as dt
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

AGENT = "ai-for-slow-pc-paper-search/1.0"
def fetch(url, accept=None):
    headers = {"User-Agent": AGENT}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()

def abstract_from_inverted(inv):
    if not isinstance(inv, dict):
        return ""
    positions = [(i, word) for word, idx in inv.items() for i in idx if isinstance(i, int) and i < 1200]
    return " ".join(w for _, w in sorted(positions)[:300])

def openalex(query, limit, since):
    params = {"search": query, "per_page": str(limit), "select": "id,display_name,publication_date,doi,primary_location,abstract_inverted_index"}
    if since:
        params["filter"] = "from_publication_date:" + since
    key = os.getenv("OPENALEX_API_KEY", "").strip()
    if key:
        params["api_key"] = key
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    data = json.loads(fetch(url, "application/json"))
    result = []
    for w in data.get("results", []):
        loc = w.get("primary_location") or {}
        link = w.get("doi") or loc.get("landing_page_url") or w.get("id")
        if w.get("display_name") and link:
            result.append({"source": "OpenAlex", "title": w["display_name"], "date": w.get("publication_date"), "url": link, "abstract": abstract_from_inverted(w.get("abstract_inverted_index"))})
    return result

def arxiv(query, limit, since):
    # arXiv is a preprint index; its search has different coverage than OpenAlex.
    params = {"search_query": " AND ".join("all:" + w for w in re.findall(r"[\w-]+", query)), "start": "0", "max_results": str(limit), "sortBy": "relevance", "sortOrder": "descending"}
    root = ET.fromstring(fetch("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params), "application/atom+xml"))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    result = []
    for item in root.findall("a:entry", ns):
        pub = item.findtext("a:published", "", ns)[:10]
        if since and pub < since:
            continue
        link = item.findtext("a:id", "", ns)
        if not link:
            continue
        result.append({"source": "arXiv", "title": " ".join(item.findtext("a:title", "", ns).split()), "date": pub, "url": link, "abstract": " ".join(item.findtext("a:summary", "", ns).split())[:1100]})
        if len(result) >= limit:
            break
    return result

def crossref(query, limit, since):
    params = {"query.bibliographic": query, "rows": str(limit)}
    if since:
        params["filter"] = "from-pub-date:" + since
    data = json.loads(fetch("https://api.crossref.org/works?" + urllib.parse.urlencode(params), "application/json"))
    result = []
    for w in data.get("message", {}).get("items", []):
        titles = w.get("title") or []
        title = titles[0] if titles else ""
        link = "https://doi.org/" + w["DOI"] if w.get("DOI") else w.get("URL")
        date = None
        parts = (w.get("published") or w.get("created") or {}).get("date-parts", [[]])[0]
        if parts:
            date = "-".join(str(x).zfill(2) if i else str(x) for i, x in enumerate(parts))
        if title and link:
            result.append({"source": "Crossref", "title": title, "date": date, "url": link, "abstract": ""})
    return result

def rank(query, entries):
    aliases = {
        "cpu": r"\b(cpu[s]?|central processing unit|x86|avx2|arm cpu|processor[s]?)\b",
        "llm": r"\b(llm[s]?|language model[s]?)\b",
        "inference": r"\b(inference|prefill|decoding|generation|serving)\b",
        "optimization": r"\b(optimi[sz]\w*|accelerat\w*|efficien\w*|speed\w*|latency)\b",
    }
    words = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
    words = [w for w in words if w not in {"the","a","of","on","for","and","in","to","with"}]
    patterns = [aliases.get(w, r"\b" + re.escape(w) + r"\w*\b") for w in words]
    if not patterns:
        return []
    ranked = []
    for w in entries:
        title = w["title"].lower()
        body = title + " " + w.get("abstract", "").lower()
        hits = sum(bool(re.search(p, body)) for p in patterns)
        if hits != len(patterns):
            continue
        score = hits + 3 * sum(bool(re.search(p, title)) for p in patterns)
        ranked.append((score, bool(w.get("abstract")), w.get("date") or "", w))
    ranked.sort(key=lambda x: x[:3], reverse=True)
    seen = set()
    result = []
    for _, _, _, w in ranked:
        key = re.sub(r"[^\w]", "", w["title"].lower())
        if key not in seen:
            seen.add(key)
            result.append(w)
    return result

def search(query, limit=3, days=30):
    since = (dt.date.today() - dt.timedelta(days=days)).isoformat() if days else None
    errors = []
    entries = []
    def call(pair):
        name, provider = pair
        try:
            return provider(query, 30, since), None
        except Exception as exc:
            # Avoid printing URLs containing API keys.
            return [], name + ": " + type(exc).__name__ + " " + str(getattr(exc, "code", ""))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for records, error in pool.map(call, (("OpenAlex", openalex), ("arXiv", arxiv), ("Crossref", crossref))):
            entries.extend(records)
            if error:
                errors.append(error)
    return {"query": query, "candidates": len(entries), "errors": errors,
            "results": rank(query, entries)[:limit]}

def main():
    parser = argparse.ArgumentParser(description="Multi-source scientific search with strict keyword filtering")
    parser.add_argument("query", nargs="+")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--days", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20 or args.days < 0:
        parser.error("invalid limit or days")
    data = search(" ".join(args.query), args.limit, args.days)
    print(f"Candidates: {data['candidates']}; selected: {len(data['results'])}", file=sys.stderr)
    for error in data["errors"]:
        print(error, file=sys.stderr)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        for i, w in enumerate(data["results"], 1):
            print(f"\n[{i}] {w['title']}\nSource: {w['source']}\nDate: {w.get('date')}\nURL: {w['url']}\nAbstract: {w.get('abstract') or 'Unavailable'}")
    return 0 if data["results"] else 1

if __name__ == "__main__":
    sys.exit(main())
