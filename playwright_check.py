"""Playwright Chromium smoke check.

Verifies that Playwright can launch Chromium, load a DOM page, and run
`automation_engine.extract_page_elements` cleanly.
"""

import asyncio
import sys

from playwright.async_api import async_playwright

import automation_engine as ae


_SMOKE_HTML = (
    "<!DOCTYPE html><html><head><title>Playwright Smoke</title></head>"
    "<body><button id='go'>Continue</button>"
    "<a href='https://external.example.com/docs'>Docs</a></body></html>"
)


async def run_check():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.set_content(_SMOKE_HTML)
            title = await page.title()
            discovery = await ae.extract_page_elements(
                page, "button, a", enable_mechanical=True
            )
            options = discovery.get("options") or []
            tags = discovery.get("mechanical_safety_tags") or {}
            ok = (
                title == "Playwright Smoke"
                and "Continue" in options
                and "Docs" in options
                and tags.get("Docs") == ae.SAFETY_EXTERNAL_SITE
            )
            print(f"[PlaywrightCheck] title={title!r} options={options} tags={tags}")
            return 0 if ok else 1
        finally:
            await browser.close()


def main():
    try:
        return asyncio.run(run_check())
    except Exception as exc:
        print(f"[PlaywrightCheck] FAILED: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
