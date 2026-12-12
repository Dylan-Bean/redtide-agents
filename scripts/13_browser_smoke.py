"""Submit real UI requests and check the exported run for each response."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def check_trace(events, question, route, scope):
    start = next(e for e in events if e["action"] == "start")
    assert start["question"] == question
    assert {e["run_id"] for e in events} == {start["run_id"]}
    plan = next(e for e in events if e["agent"] == "meta" and e["action"] == "workflow")
    assert (plan["route"], plan["scope"]) == (route, scope)
    audits = [e for e in events if e["agent"] == "audit" and e["action"] == "output"]
    if route == "direct":
        assert not audits and not any(e["agent"] == "supervisor" for e in events)
        assert any(e["agent"] == "direct" and e["action"] == "citation_check" for e in events)
    else:
        assert audits and audits[-1]["status"] == "insufficient"
        assert not audits[-1]["ready"] and audits[-1]["missing"]
        assert any(e["agent"] == "report" and e["action"] == "output" for e in events)
    print("Observed", route, scope, [a["status"] for a in audits], start["run_id"])


def run(page):
    page.goto("http://127.0.0.1:8501")
    page.get_by_text("Example 1", exact=True).first.click()
    field = page.locator("textarea").first
    for route, scope, question in [
        ("direct","general","为什么暴雨后一周内容易发生赤潮？请给出机制链条。"),
        ("multi","event","今天深圳湾水变红，只有目击描述，能确认是有毒赤潮吗？")
    ]:
        if route == "multi":
            field.fill(question)
            field.press("Tab")
        expect(field).to_have_value(question)
        page.get_by_text("发送", exact=True).first.click()
        try:
            messages = page.locator('[data-testid="stChatMessage"]')
            expect(messages.filter(has_text=question).first).to_be_visible(timeout=45000)
            answer = messages.last
            expect(answer).to_contain_text("[KB" if route == "direct" else "证据缺口",timeout=45000)
            download = page.get_by_text("Download trajectory JSONL", exact=True).first
            if not download.is_visible():
                page.get_by_text("来源、工具调用与推理记录",exact=True).first.click()
            with page.expect_download() as event:
                download.click()
            target = Path(route + ".jsonl")
            event.value.save_as(target)
            check_trace([json.loads(line) for line in target.read_text(encoding="utf8").splitlines()],
                        question, route, scope)
        finally:
            print(page.locator("body").inner_text()[:900])
            page.screenshot(path=route+".png", full_page=True)


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        run(browser.new_page(viewport={"width":1440,"height":1024},accept_downloads=True))
        browser.close()
