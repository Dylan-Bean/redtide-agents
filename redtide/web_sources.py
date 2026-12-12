"""Bounded public-source lookup. Search snippets are leads, never measurements."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import html
import csv
import io
import os
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse
import httpx


def clean(value):
    return " ".join(re.sub("<[^>]+>", " ", html.unescape(str(value or ""))).split())


def get(url, **params):
    response = httpx.get(url,params=params,timeout=6,follow_redirects=True,
                         headers={"User-Agent":"RedTideResearch/1.0"})
    response.raise_for_status()
    return response


def papers(query):
    from .lexicon import expand
    terms = re.findall(r"[A-Za-z][A-Za-z-]{2,}", expand(query))[:8]
    if not terms:
        return []
    phrase = " ".join(terms)
    try:
        data = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                   query=phrase,format="json",pageSize=4,resultType="core").json()
        hits = [dict(title=clean(r["title"]),url="https://europepmc.org/article/"+r["source"]+"/"+r["id"],
                     snippet=clean(r.get("abstractText"))[:1000],published=r.get("firstPublicationDate"),
                     kind="literature",provider="Europe PMC")
                for r in data["resultList"]["result"] if r.get("abstractText")]
        if hits:
            return hits
    except (httpx.HTTPError, ValueError, KeyError):
        pass
    # Crossref has separate infrastructure. Only return actual abstracts with DOI metadata.
    data = get("https://api.crossref.org/works", **{
        "query.title": phrase, "filter": "has-abstract:true,type:journal-article",
        "select": "DOI,title,abstract,published", "rows": 4}).json()
    hits = []
    for item in data["message"]["items"]:
        abstract = clean(item.get("abstract"))
        if not abstract or not item.get("title") or not item.get("DOI"):
            continue
        date = item.get("published", {}).get("date-parts", [[]])[0]
        hits.append(dict(title=clean(item["title"][0]),url="https://doi.org/"+item["DOI"],
                         snippet=abstract[:1000],published="-".join(map(str,date)),
                         kind="literature",provider="Crossref"))
    return hits


def public_search(query):
    # Optional broad web coverage. Only public search terms, no attached files or history.
    token = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not token:
        return []
    response = httpx.get("https://api.search.brave.com/res/v1/web/search",
                         params={"q":query,"count":4},headers={"X-Subscription-Token":token},timeout=6)
    response.raise_for_status()
    return [dict(title=clean(r["title"]),url=r["url"],snippet=clean(r.get("description"))[:700],
                 published=r.get("page_age"),kind="web_lead")
            for r in response.json().get("web",{}).get("results",[])]


def news(query):
    data = get("https://www.bing.com/news/search",q=query,format="rss").content
    return [dict(title=clean(x.findtext("title")),url=x.findtext("link"),
                 snippet=clean(x.findtext("description"))[:700],published=x.findtext("pubDate"),
                 kind="news_lead") for x in ET.fromstring(data).findall(".//item")[:4]]


def afcd_records(query, raw):
    """An exact sighting can support presence only, never toxicity or cause."""
    records = []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        fields = {k.lower().strip(): clean(v) for k,v in row.items() if k}
        place, species = fields.get("location",""),fields.get("species","")
        if not place or not species:
            continue
        day = fields.get("date of report") or fields.get("date","")
        for fmt in ("%d/%m/%Y","%Y-%m-%d","%Y/%m/%d","%d-%m-%Y","%d %b %Y","%d.%m.%Y"):
            try:
                day = datetime.strptime(day,fmt).date().isoformat()
                break
            except ValueError:
                continue
        else:
            continue
        places = [p.strip() for p in place.split(",") if len(p.strip()) > 2]
        if day not in query or not any(p.casefold() in query.casefold() for p in places):
            continue
        records.append(f"Report date {day} | {place} | {species}")
    return records


def official(query):
    if not re.search("香港|深圳湾|后海湾|后海灣|大鹏湾|Hong Kong|Deep Bay|Shenzhen Bay|Mirs Bay",query,re.I):
        return []
    url = "https://redtide.afcd.gov.hk/data/RTMS_ob_RTLE.csv"
    data = get(url).content
    if len(data)>5000000:
        return []
    translated = re.sub("深圳湾|后海湾|后海灣|Shenzhen Bay","Deep Bay",query,flags=re.I)
    translated = translated.replace("大鹏湾","Mirs Bay")
    records = afcd_records(translated,data)
    if not records:
        return []
    return [dict(title="AFCD · Hong Kong red tide sightings",url=url,
                 snippet="Hong Kong waters only. Sighting, not cause or toxicity. " + "; ".join(records)[:1000],
                 kind="official_sighting",published=None)]


def search(query, trace, *, event=False, now=None):
    today = (now or datetime.now(timezone(timedelta(hours=8)))).date()
    query = re.sub(r"昨天|昨日|yesterday",str(today-timedelta(days=1)),query,flags=re.I)
    query = re.sub(r"今天|today",str(today),query,flags=re.I)
    jobs = [official,public_search,news,papers] if event else [papers,public_search,news]
    rows, seen = [], set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [(fn,pool.submit(fn,query)) for fn in jobs]
        for fn,job in futures:
            try:
                items = job.result()
                trace.log("web","lookup",source=getattr(fn,"__name__","source"),count=len(items))
                for item in items[:2]:
                    url = item.get("url") or ""
                    if url in seen or urlparse(url).scheme not in ("http","https") or not urlparse(url).hostname:
                        continue
                    seen.add(url)
                    rows.append(dict(item,id=f"WEB{len(rows)+1}",retrieved=str(today),
                                     verified_observation=fn is official and item.get("kind")=="official_sighting"))
            except Exception as exc:
                trace.log("web","lookup_error",source=getattr(fn,"__name__","source"),error=type(exc).__name__)
    return rows
