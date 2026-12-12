"""Run against a local Streamlit container. Requires Playwright and Chrome."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1440, "height": 1024})
    page.goto(Path("docs/architecture.svg").resolve().as_uri())
    # Measure actual browser text bounds, including the service column.
    overflow = page.evaluate("""() => {
        const boxes = [...document.querySelectorAll('rect')].slice(1).map(r=>r.getBBox());
        return [...document.querySelectorAll('text')].filter(t=>{
            const b=t.getBBox();
            const fits = r=> b.x>=r.x && b.y>=r.y &&
                b.x+b.width<=r.x+r.width && b.y+b.height<=r.y+r.height;
            return !fits(document.documentElement.viewBox.baseVal) ||
                   (t.hasAttribute('data-node') && !boxes.some(fits));
        }).map(t=>t.textContent);
    }""")
    page.screenshot(path="architecture.png")
    print("SVG overflow", overflow)
    assert not overflow
    page.goto("http://127.0.0.1:8501")
    page.get_by_text("Example 1", exact=True).first.click()
    expect(page.locator("textarea").first).to_have_value("为什么暴雨后一周内容易发生赤潮？请给出机制链条。")
    for i, (route, scope, status) in enumerate([
        ("direct", "general", "not_run"), ("multi", "event", "insufficient")
    ]):
        if i:
            page.locator("textarea").first.fill("今天深圳湾水变红，只有目击描述，能确认是有毒赤潮吗？")
            page.keyboard.press("Tab")
        page.get_by_text("发送", exact=True).first.click()
        label = f"Workflow: {route} · Task scope: {scope} · Audit status: {status}"
        try:
            page.get_by_text(label, exact=False).first.wait_for(timeout=45000)
            print(label)
        finally:
            print(page.locator("body").inner_text()[:1200])
            page.screenshot(path=f"{route}.png", full_page=True)
    browser.close()
