"""Bounded public-source lookup. Search snippets are leads, never measurements."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import html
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
    data = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
               query=" ".join(terms),format="json",pageSize=4,resultType="core").json()
    return [dict(title=clean(r["title"]),url="https://europepmc.org/article/"+r["source"]+"/"+r["id"],
                 snippet=clean(r.get("abstractText"))[:1000],published=r.get("firstPublicationDate"),
                 kind="literature") for r in data["resultList"]["result"] if r.get("abstractText")]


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


def official(query):
    if not re.search("香港|深圳湾|后海湾|后海灣|香港仔|大鹏湾|Hong Kong|Deep Bay|Shenzhen Bay",query,re.I):
        return []
    from pypdf import PdfReader
    url = "https://www.afcd.gov.hk/data/Update_of_Red_Tide_Situation.pdf"
    data = get(url).content
    if not data.startswith(b"%PDF") or len(data)>5000000:
        return []
    body = " ".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages[:2])
    if not body.strip():
        return []
    return [dict(title="AFCD · Update of Red Tide Situation (Hong Kong waters)",url=url,
                 snippet=clean(body)[:1600],kind="official_bulletin",published=None)]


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
                                     verified_observation=False))
            except Exception as exc:
                trace.log("web","lookup_error",source=getattr(fn,"__name__","source"),error=type(exc).__name__)
    return rows
