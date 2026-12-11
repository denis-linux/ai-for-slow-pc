#!/usr/bin/env python3
"""Search scientific papers with public OpenAlex, arXiv and Crossref endpoints.

No secrets or third-party Python packages required. Reports the provider of
each real search result; fails rather than manufacturing citations.
"""
import argparse
import datetime as dt
import json
import os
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
    return " ".join(w for _, w in sorted(positions)[:180])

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
    params = {"search_query": "all:" + query, "start": "0", "max_results": str(limit * 4 if since else limit), "sortBy": "submittedDate", "sortOrder": "descending"}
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

def main():
    parser = argparse.ArgumentParser(description="Live scientific-paper search with fallback providers")
    parser.add_argument("query", nargs="+", help="Search terms")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--days", type=int, default=0, help="Only works published within the last N days (provider metadata)")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20 or args.days < 0:
        parser.error("--limit must be 1..20 and --days must be >=0")
    since = (dt.date.today() - dt.timedelta(days=args.days)).isoformat() if args.days else None
    errors = []
    query = " ".join(args.query)
    for name, provider in (("OpenAlex", openalex), ("arXiv", arxiv), ("Crossref", crossref)):
        try:
            entries = provider(query, args.limit, since)
            if not entries:
                errors.append(name + ": no matching records")
                continue
            if args.json:
                print(json.dumps({"query": query, "provider": name, "results": entries}, ensure_ascii=False, indent=2))
            else:
                print("Search source:", name)
                for i, w in enumerate(entries, 1):
                    print(f"\n[{i}] {w['title']}\nDate: {w.get('date') or 'unknown'}\nURL: {w['url']}")
                    if w.get("abstract"):
                        print("Abstract:", w["abstract"])
            return 0
        except (urllib.error.URLError, TimeoutError, ValueError, ET.ParseError, KeyError) as exc:
            errors.append(name + ": " + str(exc))
    print("All providers failed or returned no records:\n" + "\n".join(errors), file=sys.stderr)
    return 1

if __name__ == "__main__":
    sys.exit(main())
