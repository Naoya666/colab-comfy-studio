"""Real local browser + real local API/worker v2 offline verification, with external browser traffic denied."""

import json
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get("OFFLINE_BROWSER_BASE", "http://127.0.0.1:18788")
OUT = Path(os.environ.get("STUDIO_OFFLINE_EVIDENCE_DIR", "artifacts/offline-evidence"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "screenshots").mkdir(exist_ok=True)
report = {"page_errors": [], "external_requests": [], "screens": [], "api_checks": {}}
assert BASE.startswith("http://127.0.0.1:"), "local-only test origin required"


def _chromium_launch_kwargs(playwright):
    candidates = []
    if os.environ.get("OFFLINE_CHROMIUM"):
        candidates.append(Path(os.environ["OFFLINE_CHROMIUM"]))
    default_exec = getattr(playwright.chromium, "executable_path", None)
    if default_exec:
        candidates.append(Path(default_exec))
    for cache_root in (Path.home() / ".cache/ms-playwright", Path("/opt/data/.cache/ms-playwright")):
        if cache_root.is_dir():
            candidates.extend(sorted(cache_root.glob("chromium-*/chrome-linux*/chrome"), reverse=True))
    kwargs = {"headless": True, "args": ["--no-sandbox"]}
    for candidate in candidates:
        if candidate.is_file():
            kwargs["executable_path"] = str(candidate)
            break
    return kwargs


with sync_playwright() as p:
    browser = p.chromium.launch(**_chromium_launch_kwargs(p))
    context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True)

    def intercept(route):
        if route.request.url.startswith((BASE + "/", "data:", "blob:")):
            route.continue_()
        else:
            report["external_requests"].append(route.request.url)
            route.abort()

    context.route("**/*", intercept)
    page = context.new_page()
    page.on("pageerror", lambda err: report["page_errors"].append(str(err)))

    page.goto(BASE)
    page.locator("input[type=password]").fill("mock-local-only")
    page.get_by_role("button", name="进入工作台").click()
    page.get_by_role("navigation").wait_for()

    # Verify core v2 API endpoints respond cleanly in offline mode
    for ep in ("/api/health", "/api/gpu/jobs", "/api/gpu/instances", "/api/gpu/native/status", "/api/gpu/model-library"):
        resp = context.request.get(BASE + ep)
        assert resp.ok, f"{ep} failed: {resp.status} {resp.text()}"
        report["api_checks"][ep] = resp.status

    for theme in ["dark", "light"]:
        page.evaluate(
            '(theme)=>{document.documentElement.dataset.theme=theme;localStorage.setItem("studio-theme",theme)}',
            theme,
        )
        for width in [360, 390, 430, 768, 1024, 1440]:
            page.set_viewport_size({"width": width, "height": 844})
            tabs = ["创作", "原生 ComfyUI", "资产", "作品", "监控", "设置"]
            for name in tabs:
                if name == "设置":
                    page.get_by_role("button", name="打开设置", exact=True).click()
                else:
                    label = re.compile(r"^原生(?: ComfyUI)?$") if name == "原生 ComfyUI" else name
                    page.get_by_role("navigation").get_by_role("button", name=label, exact=True).click()
                page.evaluate("scrollTo(0,0)")
                page.wait_for_timeout(100)
                metrics = page.evaluate(
                    "({width:innerWidth,scroll:document.documentElement.scrollWidth,height:innerHeight})"
                )
                report["screens"].append({"page": name, "theme": theme, **metrics})
                if width == 390:
                    safe_name = name.replace(" ", "_")
                    page.screenshot(path=str(OUT / "screenshots" / f"{safe_name}-390-{theme}.png"), full_page=False)

    page.set_viewport_size({"width": 390, "height": 430})
    page.get_by_role("navigation").locator("button").filter(has_text="创作").first.click()
    report["keyboard_viewport_overflow"] = page.evaluate("document.documentElement.scrollWidth>innerWidth")
    assert not report["keyboard_viewport_overflow"], report
    page.reload()
    page.get_by_role("navigation").wait_for()
    report["session_survived_reload"] = True

    browser.close()

assert not report["page_errors"], report
assert not report["external_requests"], report
(OUT / "offline-browser-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print("PASS: v2 offline browser check")
