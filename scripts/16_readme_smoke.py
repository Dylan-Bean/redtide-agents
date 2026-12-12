"""Check the actual public GitHub README image and its text at rendered sizes."""
import hashlib
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "docs/architecture.svg"
repo = "https://github.com/Dylan-Bean/redtide-agents"
branch = os.environ.get("GITHUB_REF_NAME","fix/domain-reasoning")
url = repo if branch == "main" else repo + "/tree/" + branch

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    svg = browser.new_page()
    svg.goto(SVG.as_uri())
    result = svg.evaluate("""() => {
        const root = document.documentElement;
        const bounds = root.viewBox.baseVal;
        const labels = [...document.querySelectorAll('text')];
        const errors = [];
        const sizes = [];
        for(const t of labels){
            const panel=t.parentElement.querySelector(':scope > rect.panel');
            const b=t.getBBox();
            const r=panel ? panel.getBBox() : bounds;
            const pad=panel ? 4 : 0;
            if (b.x < r.x+pad || b.y < r.y+pad || b.x+b.width > r.x+r.width-pad ||
                b.y+b.height > r.y+r.height-pad) errors.push(t.textContent);
            sizes.push(parseFloat(getComputedStyle(t).fontSize));
        }
        return {errors, count:labels.length, smallest:Math.min(...sizes),w:bounds.width,h:bounds.height};
    }""")
    print("Label geometry",result,flush=True)
    assert result["count"] >= 25 and not result["errors"],result
    for width in [1440,390]:
        page=browser.new_page(viewport={"width":width,"height":1000},device_scale_factor=2)
        try:
            response=page.goto(url,wait_until="load",timeout=50000)
            print("README",response.status,page.url,page.title(),flush=True)
            assert response.ok
            image=page.locator('article img[src*="architecture.svg"]').first
            # GitHub hydrates the article after first paint. Always look up the
            # current node again, including after scrolling triggers lazy loading.
            page.wait_for_function("""() => {
                const i=document.querySelector('article img[src*="architecture.svg"]');
                if(!i) return false;
                i.scrollIntoView({block:'center'});
                const r=i.getBoundingClientRect();
                if (!i.complete || !i.naturalWidth || !r.width) return false;
                if(window.lastDiagram!==i || window.lastWidth!==r.width){
                    window.lastDiagram=i;window.lastWidth=r.width;window.stableFrom=performance.now();
                }
                return performance.now()-window.stableFrom > 1200;
            }""",timeout=35000)
            dims=image.evaluate("""i=>{
                const r=i.getBoundingClientRect(),a=i.closest('article').getBoundingClientRect();
                return [r.width,r.height,r.left,r.right,innerWidth,i.currentSrc,a.left,a.right]
            }""")
            w,h,left,right,inner,src,a,b=dims
            print("Rendered",dims,"minimum text CSS px",result["smallest"]*w/result["w"],flush=True)
            assert left>=-1 and right<=inner+1 and left>=a-1 and right<=b+1
            assert abs(w*result["h"]/result["w"]-h)<2 and result["smallest"]*w/result["w"]>=11
            # Confirm the displayed diagram is from this checkout, not a stale cached image.
            raw=page.request.get(src)
            print("Diagram response",raw.status,raw.url,flush=True)
            assert raw.ok and hashlib.sha256(raw.body()).digest()==hashlib.sha256(SVG.read_bytes()).digest()
            image.screenshot(path=f"diagram-{width}.png")
        finally:
            page.screenshot(path=f"readme-{width}.png")
            page.close()
    browser.close()
