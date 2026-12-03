"""Run the image reversal UI against scripts/offline_server.py.

Set STUDIO_BROWSER_URL to override the local demo URL. Set STUDIO_CHROMIUM to
use an existing Chromium executable instead of Playwright's bundled browser.
"""
import asyncio
import io
import os

from PIL import Image, PngImagePlugin
from playwright.async_api import async_playwright, expect

URL = os.getenv("STUDIO_BROWSER_URL", "http://127.0.0.1:18788").rstrip("/")
PNG = io.BytesIO()
META = PngImagePlugin.PngInfo()
META.add_text("parameters", "Sunrise over a forest\nSteps: 16")
Image.new("RGB", (80, 144), "orange").save(PNG, "PNG", pnginfo=META)
FILE = {"name": "sunrise.png", "mimeType": "image/png", "buffer": PNG.getvalue()}


async def check(browser, width):
    page = await browser.new_page(viewport={"width": width, "height": 844})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    await page.goto(URL)
    await page.get_by_label("访问密码").fill("mock-local-only")
    await page.get_by_role("button", name="进入工作台").click()
    trigger = page.get_by_role("button", name="图片反推", exact=True)
    await trigger.click()
    dialog = page.get_by_role("dialog", name="图片反推")
    await expect(dialog).to_be_visible()
    assert await dialog.evaluate("(el) => el.scrollWidth <= el.clientWidth"), "image reversal dialog overflows"
    if width == 390:
        await dialog.evaluate("""(el, data) => {
            const dt = new DataTransfer();
            dt.items.add(new File([new Uint8Array(data)], 'clip.png', {type: 'image/png'}));
            el.dispatchEvent(new ClipboardEvent('paste', {bubbles: true, clipboardData: dt}));
        }""", list(PNG.getvalue()))
    else:
        await dialog.locator("input[type=file]").set_input_files(FILE)
    await expect(dialog.get_by_text("80 × 144")).to_be_visible()
    await dialog.get_by_role("button", name="免费直读").click()
    await expect(dialog.get_by_label("反推结果")).to_have_value("Sunrise over a forest")
    ratio = dialog.get_by_role("button", name="按此图比例调整画幅")
    if await ratio.count():
        await ratio.click()
        await expect(dialog.get_by_text("已调整画幅")).to_be_visible()
    await dialog.get_by_role("button", name="返回图片设置").click()
    if width == 1280:
        await dialog.get_by_label("反推模型").select_option("joycaption-beta-one-q4")
        await dialog.get_by_label("输出风格").select_option("english_concise")
    await dialog.get_by_role("button", name="开始反推").click()
    await expect(dialog.get_by_role("button", name="确认提交")).to_be_disabled()
    await dialog.get_by_role("radio", name="新建所选规格").check()
    async with page.expect_response(lambda r: r.url.endswith("/api/gpu/reverse/jobs") and r.request.method == "POST") as response:
        await dialog.get_by_role("button", name="确认提交").click()
    posted = await response.value
    assert posted.status == 202, await posted.text()
    job = (await posted.json())["data"]
    expected = "Sunrise over a mountain valley." if width == 1280 else "landscape, mountains, sunrise"
    await expect(dialog.get_by_label("反推结果")).to_have_value(expected, timeout=20000)
    await dialog.get_by_role("button", name="替换主提示词").click()
    await expect(dialog.get_by_text("已填入主提示词")).to_be_visible()
    await dialog.get_by_role("button", name="关闭图片反推").click()
    await expect(page.get_by_role("textbox", name="提示词", exact=True)).to_have_value(expected)
    await page.goto(f"{URL}/#/tasks?job={job['id']}")
    await expect(page.get_by_role("button", name="填入创作页提示词")).to_be_visible()
    await page.get_by_role("button", name="填入创作页提示词").click()
    await expect(dialog.get_by_label("反推结果")).to_have_value(expected)
    await dialog.get_by_role("button", name="关闭图片反推").click()
    await page.goto(f"{URL}/#/tasks")
    await page.get_by_role("button", name="反推", exact=True).click()
    await expect(page.get_by_text("图片反推", exact=True).first).to_be_visible()
    await page.get_by_role("button", name="生成", exact=True).click()
    await expect(page.get_by_text("图片反推", exact=True)).to_have_count(0)
    assert not errors, errors
    print(f"{width}px: staged {('file' if width == 1280 else 'clipboard')}, embedded prompt, explicit submit, result apply, history and filters")
    await page.close()


async def main():
    async with async_playwright() as runtime:
        browser = await runtime.chromium.launch(executable_path=os.getenv('STUDIO_CHROMIUM'))
        for width in (1280, 390):
            await check(browser, width)
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
