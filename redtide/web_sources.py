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
    terms = re.findall(r"[A-Za-z0-9-]{3,}",query)[:9]
    if not terms:
        from .lexicon import expand
        terms = re.findall(r"[A-Za-z-]{3,}",expand(query))[:7]
    if not terms:
        return []
    data = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
               query=" ".join(terms),format="json",pageSize=4,resultType="core").json()
    return [dict(title=clean(r["title"]),url="https://europepmc.org/article/"+r["source"]+"/"+r["id"],
                 snippet=clean(r.get("abstractText"))[:1000],published=r.get("firstPublicationDate"),
                 kind="literature") for r in data["resultList"]["result"] if r.get("abstractText")]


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
    jobs = [official,news,papers] if event else [papers,news]
    rows, seen = [], set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [(fn,pool.submit(fn,query)) for fn in jobs]
        for fn,job in futures:
            try:
                items = job.result()
                trace.log("web","lookup",source=fn.__name__,count=len(items))
                for item in items[:3]:
                    url = item.get("url") or ""
                    if url in seen or urlparse(url).scheme not in ("http","https") or not urlparse(url).hostname:
                        continue
                    seen.add(url)
                    rows.append(dict(item,id=f"WEB{len(rows)+1}",retrieved=str(today),
                                     verified_observation=False))
            except Exception as exc:
                trace.log("web","lookup_error",source=fn.__name__,error=type(exc).__name__)
    return rows
