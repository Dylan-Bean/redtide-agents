"""Import source-linked open-access HAB literature into a separate corpus.
Run from repo root. No LLM-generated text is treated as published evidence.
"""
import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
QUERY = '(TITLE_ABS:"harmful algal bloom" OR TITLE_ABS:"red tide" OR TITLE_ABS:"harmful algal blooms" OR TITLE_ABS:"Karenia brevis" OR TITLE_ABS:"Pseudo-nitzschia") AND OPEN_ACCESS:y'
LICENSES = {"cc by", "cc by 4.0", "cc by 3.0", "cc0", "cc0 1.0"}

def normalize(record):
    license_name = re.sub(r"\s+", " ", str(record.get("license", "")).lower().replace("-", " ")).strip()
    if record.get("isOpenAccess") != "Y" or license_name not in LICENSES:
        return None
    title = html.unescape(re.sub(r"<[^>]*>", "", record.get("title") or "")).strip()
    abstract = html.unescape(re.sub(r"<[^>]*>", " ", record.get("abstractText") or "")).strip()
    identity = str(record.get("doi") or record.get("pmcid") or record.get("id") or "").lower().strip()
    if not identity or not title or len(abstract) < 100:
        return None
    url = "https://doi.org/" + record["doi"] if record.get("doi") else "https://europepmc.org/article/" + record.get("source", "MED") + "/" + record["id"]
    return {"id": "KBLIT" + hashlib.sha256(identity.encode()).hexdigest()[:16].upper(),
            "title": title, "abstract": abstract, "keywords": ["HAB", "harmful algal bloom", "赤潮", "藻华"],
            "category": "literature", "source_type": "published_abstract", "source_url": url,
            "authors": record.get("authorString", ""), "year": record.get("pubYear", ""),
            "license": record.get("license"), "source_id": identity}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=400)
    p.add_argument("--output", type=Path, default=ROOT / "knowledge" / "expanded.jsonl")
    args = p.parse_args()
    if args.output.resolve() == (ROOT / "knowledge" / "corpus.jsonl").resolve():
        p.error("use a separate output file")
    rows = [json.loads(line) for line in (ROOT / "knowledge" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seen_titles = {re.sub(r"\W+", "", r["title"].lower()) for r in rows}
    seen_ids = {r["id"] for r in rows}
    cursor = "*"
    for _ in range(30):
        if len(rows) >= args.target:
            break
        url = API + "?" + urlencode({"query": QUERY, "format": "json", "resultType": "core", "pageSize": 100, "cursorMark": cursor})
        with urlopen(Request(url, headers={"User-Agent": "RedTide-corpus-builder/1.0"}), timeout=60) as response:
            data = json.load(response)
        for record in data.get("resultList", {}).get("result", []):
            row = normalize(record)
            if not row:
                continue
            title_key = re.sub(r"\W+", "", row["title"].lower())
            if row["id"] in seen_ids or title_key in seen_titles:
                continue
            rows.append(row)
            seen_ids.add(row["id"])
            seen_titles.add(title_key)
            if len(rows) >= args.target:
                break
        nxt = data.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"records={len(rows)} target={args.target} file={args.output}")
    if len(rows) < args.target:
        raise SystemExit("target not reached; inspect license filters and source coverage")

if __name__ == "__main__":
    main()
