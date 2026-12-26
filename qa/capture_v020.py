"""Capture the 52 v0.2.0 comparison files on the same browser as verify_studio."""

import argparse
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

from verify_studio import launch, open_page, serve


def capture(browser, url, output):
    manifest = {}

    def start():
        page = open_page(browser)
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector('[aria-label="Source: Bridge Clip"][aria-pressed=true]')
        page.wait_for_function("document.querySelector('video').readyState >= 2")
        if not page.locator("video").evaluate("v=>v.paused"):
            page.click('[aria-label="Pause video"]')
        return page

    def save(key, filename, data):
        (output / key).write_bytes(data)
        manifest[key] = dict(file=filename, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def download(key, index):
        with page.expect_download() as pending:
            page.locator(".export-grid button").nth(index).click()
        item = pending.value
        save(key, item.suggested_filename, item.path().read_bytes())

    def bundle(label, still=False):
        page.click("#d-tab-export")
        for size in (17, 65, 33):
            page.get_by_role("button", name=f"{size}³", exact=True).click()
            for index, kind in enumerate(("cube", "xmp", "hald")):
                download(f"{label}-{size}-{kind}", index)
            page.click('[aria-label="Copy FFmpeg command"]')
            text = page.evaluate("navigator.clipboard.readText()")
            save(f"{label}-{size}-ffmpeg", "clipboard", text.encode())
        if still:
            download(f"{label}-33-frame", 3)

    page = start()
    bundle("initial")
    for label in ("Kodak 2383", "Golden Cinema"):
        page.click(f'[aria-label="Look: {label}"]')
    bundle("pool")
    page.click('[aria-label="Source: B-Cam Shift"]')
    page.wait_for_selector('[aria-label="Look: A-Cam Match"][aria-pressed=true]')
    bundle("paired", True)
    page.click("#d-tab-trim")
    for key in ("ArrowRight", "ArrowUp"):
        page.press('[aria-label="Midtones color wheel"]', key)
    page.press("#trim-exposure", "ArrowRight")
    bundle("trim", True)
    page.context.close()

    page = start()
    page.locator("video").evaluate("""v=>new Promise(resolve=>{
      v.addEventListener('seeked',resolve,{once:true}); v.currentTime = 1.6;
    })""")
    page.click("#d-tab-export")
    download("bridge-33-frame", 3)
    page.click('[aria-label="Fit LUT from current video frame"]')
    download("refit-33-cube", 0)
    assert len(manifest) == 52
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Built web/dist at 0b7fbbd")
    parser.add_argument("output", type=Path, help="New directory for baseline files")
    args = parser.parse_args()
    args.output.mkdir()
    with serve(args.dist.resolve()) as url, sync_playwright() as pw:
        browser = launch(pw)
        capture(browser, url, args.output)
        browser.close()
