"""Playwright regression checks against the production Studio and optional original exports."""

import hashlib
import http.server
import json
import os
import sys
import xml.etree.ElementTree as ET
from io import BytesIO
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from playwright.sync_api import sync_playwright


@contextmanager
def serve(dist: Path):
    index = dist / "index.html"
    prefix = "/lut-match/" if index.is_file() and 'src="/lut-match/' in index.read_text() else "/"

    class Assets(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dist), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            self.path = "/" + self.path.removeprefix(prefix)
            if self.headers.get("Range"):
                path = Path(self.translate_path(self.path))
                if path.is_file() and path.suffix in (".mp4", ".webm"):
                    data = path.read_bytes()
                    start, end = self.headers["Range"].removeprefix("bytes=").split("-")
                    i, j = int(start), int(end) + 1 if end else len(data)
                    self.send_response(206)
                    self.send_header("Content-Type", self.guess_type(str(path)))
                    self.send_header("Content-Length", str(j-i))
                    self.send_header("Content-Range", f"bytes {i}-{j-1}/{len(data)}")
                    self.end_headers()
                    self.wfile.write(data[i:j])
                    return
            super().do_GET()

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Assets) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{prefix}"
        finally:
            server.shutdown()


def launch(pw):
    angle = ["--use-angle=metal"] if sys.platform == "darwin" else ["--enable-unsafe-swiftshader"]
    return pw.chromium.launch(args=[*angle, "--disable-accelerated-2d-canvas"])


def open_page(browser, mobile=False):
    context = browser.new_context(
        viewport={"width": 390, "height": 844} if mobile else {"width": 1280, "height": 900},
        is_mobile=mobile, has_touch=mobile, device_scale_factor=3 if mobile else 1,
        accept_downloads=True, permissions=["clipboard-read", "clipboard-write"],
    )
    page = context.new_page()
    page.set_default_timeout(60000)
    return page


QA = Path(__file__).resolve().parent
DIST = QA.parent / "web" / "dist"
BASELINE = os.environ.get("LUT_MATCH_BASELINE_DIR")
ORIGINAL = json.loads((Path(BASELINE) / "manifest.json").read_text()) if BASELINE else None
BRIDGE, PORTRAIT = "src-cinema-video", "src-cinema-portrait"
STEEL, KODAK, GOLD = "ref-steel-noir", "ref-kodak-2383-cinema", "ref-golden-cinema"
A_CAM, B_CAM = "ref-acam-bridge", "src-bcam-bridge"


def inspect(key, file, data):
    info = {"file": file, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if ORIGINAL:
        assert info == ORIGINAL[key], (key, info, ORIGINAL[key])
        assert data == (Path(BASELINE) / key).read_bytes(), key
    _, size, kind = key.split("-")
    if kind == "cube":
        assert data.startswith(b'TITLE "lut-match ')
        assert f"LUT_3D_SIZE {size}\n".encode() in data
        assert len(data.splitlines()) == int(size)**3 + 4
        assert b"nan" not in data.lower() and b"inf" not in data.lower()
    elif kind == "xmp":
        ns = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
        attrs = ET.fromstring(data).find(".//{*}Description").attrib
        assert attrs[ns + "PresetType"] == "Look"
        assert len(attrs[ns + "Table_" + attrs[ns + "RGBTable"]]) > 10_000
    elif kind in ("hald", "frame"):
        with Image.open(BytesIO(data)) as image:
            size = (512, 512) if kind == "hald" else (960, 401 if key.startswith("bridge-") else 400)
            assert image.format == "PNG" and image.size == size, (key, image.size)
            image.verify()
    else:
        assert kind == "ffmpeg"
        expected = f'ffmpeg -i input.mp4 -vf "lut3d=file=lut-match-{size}-srgb.cube:interp=tetrahedral" -c:a copy graded.mp4'
        assert data.decode() == expected
    return info


def probe(page, mobile):
    result = page.evaluate("""() => {
      const doc = document.documentElement, sizes = {}, blocked = [], clipped = [];
      const left = [...document.querySelectorAll('*')].filter(e => e.scrollWidth > e.clientWidth)
        .map(e => [e, e.scrollLeft]);
      const top = scrollY;
      const controls = 'button, a[href], .wheel-disc, [role=slider], [role=option], [role=combobox]';
      for (const el of document.querySelectorAll(controls)) {
        if (!el.checkVisibility() || !el.getClientRects().length) continue;
        el.scrollIntoView({behavior:'instant',block:'center',inline:'center'});
        const { x,y,width,height,right,bottom } = el.getBoundingClientRect();
        const label = el.id || Object.entries(el.dataset).flat().join('-') || el.getAttribute("aria-label") || el.innerText;
        sizes[label] = [Math.floor(width + .01), Math.floor(height + .01)];
        if (x < -.5 || right > innerWidth + .5 || y < -.5 || bottom > innerHeight + .5) clipped.push(label);
        if (!el.disabled && !el.contains(document.elementFromPoint(x+width/2,y+height/2))) blocked.push(label);
      }
      for (const [el,x] of left) el.scrollLeft=x;
      scrollTo(0,top);
      return {width:doc.scrollWidth, height:doc.scrollHeight, sizes, blocked, clipped};
    }""")
    assert result["width"] == page.viewport_size["width"], result
    assert not result["blocked"] and not result["clipped"], result
    if mobile:
        small = {k: v for k, v in result["sizes"].items() if min(v) < 44 or
                 (k.startswith(("source-", "look-")) and v[1] < 54)}
        assert not small, small
    else:
        assert result["height"] <= 900, result
    return result


def exercise(browser, url, mobile):
    page = open_page(browser, mobile)
    device = "mobile" if mobile else "desktop"
    shots, steps, errors, outputs = [], [], [], {}
    tap = page.tap if mobile else page.click
    cdp = page.context.new_cdp_session(page)
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("response", lambda r: errors.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None)
    page.on("requestfailed", lambda r: errors.append(f"{r.url} {r.failure}") if
            r.failure != "net::ERR_ABORTED" or r.resource_type != "media" else None)

    def step(action, *checks, **evidence):
        steps.append(dict(action=action, assertions=checks, status="pass", **evidence))
        print(device, action, flush=True)

    def capture(label, full=False):
        page.evaluate("scrollTo(0,0)")
        path = QA / f"{device}-{label}.png"
        page.screenshot(path=path, full_page=full, animations="disabled")
        shots.append(path.name)

    def stats():
        return page.evaluate("window.__lutStats")

    def ready(condition="true"):
        page.wait_for_function(f"""() => {{
          const s = window.__lutStats;
          return s?.ready && document.querySelector('#room').getAttribute('aria-busy')==='false'
            && ({condition});
        }}""")
        return stats()

    def drag(selector, start, end):
        loc = page.locator(selector)
        loc.evaluate("e=>e.scrollIntoView({block:'center', inline:'center', behavior:'instant'})")
        box = loc.bounding_box()
        x, y = box["x"] + box["width"] * start[0], box["y"] + box["height"] * start[1]
        dx, dy = box["width"] * (end[0]-start[0]), box["height"] * (end[1]-start[1])
        if mobile:
            for i in range(7):
                cdp.send("Input.dispatchTouchEvent", dict(type="touchMove" if i else "touchStart",
                         touchPoints=[dict(x=x+dx*i/6, y=y+dy*i/6)]))
            cdp.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
        else:
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x+dx, y+dy, steps=6)
            page.mouse.up()

    def now(selector):
        return float(page.get_attribute(selector, "aria-valuenow"))

    def source(key):
        tap(f"[data-source='{key}']")
        return ready(f"s.source==='{key}'")

    def look(key):
        before = stats()["references"]
        tap(f"[data-look='{key}']")
        return ready(f"s.references.includes('{key}')==={json.dumps(key not in before)}")

    def download(key, button=None):
        with page.expect_download(timeout=30_000) as event:
            tap(button or "#exp-" + key.split("-")[-1])
        item = event.value
        data = item.path().read_bytes()
        outputs[key] = inspect(key, item.suggested_filename, data)
        if not button:
            assert item.suggested_filename.lower() in page.inner_text("#saved").lower(), item.suggested_filename

    def bundle(label, still=False):
        tap("[data-tab=export]")
        if label == "initial":
            assert not page.is_visible("#saved")
            layouts["export"] = probe(page, mobile)
        for size in (17, 65, 33):
            tap(f"[data-grid='{size}']")
            ready(f"s.gridSize==={size}")
            for kind in ("cube", "xmp", "hald"):
                download(f"{label}-{size}-{kind}")
            tap("#copy-ffmpeg")
            page.wait_for_function("async token => (await navigator.clipboard.readText()).includes(token)", arg=f"-{size}-srgb.cube")
            key = f"{label}-{size}-ffmpeg"
            outputs[key] = inspect(key, "clipboard", page.evaluate("navigator.clipboard.readText()").encode())
        if still:
            download(f"{label}-33-frame")
        step(f"Export {label} at 17³, 33³ and 65³", "CUBE dimensions", "Embedded XMP RGB table",
             "512×512 HALD PNG", "Clipboard FFmpeg command", "Saved filename", frame=still)

    def verify_play(playing):
        leader = page.locator("#play")
        page.wait_for_selector(f'#play[aria-pressed="{str(playing).lower()}"]:not(:active)')
        actual = leader.evaluate("""e => {
          const s = getComputedStyle(e);
          return [s.backgroundColor, s.webkitTapHighlightColor];
        }""")
        expected = "rgb(236, 232, 220)" if playing else "rgb(29, 30, 34)"
        assert actual == [expected, "rgba(0, 0, 0, 0)"], actual

    def pause():
        page.wait_for_function("document.querySelector('video')?.readyState >= 2")
        if not page.locator("video").evaluate("e=>e.paused"):
            tap("#play")
        page.wait_for_function("document.querySelector('video').paused")
        verify_play(False)

    def seek_fixture():
        page.locator("video").evaluate("""v => new Promise(resolve => {
            v.addEventListener('seeked', () => resolve(), {once:true});
            v.currentTime = 1.6;
        })""")
        assert abs(page.locator("video").evaluate("v=>v.currentTime") - 1.6) < .001

    def tablet(selector, increment):
        start = now(selector)
        drag(selector, (.21, .7), (.76, .7))
        changed = now(selector)
        assert changed != start, selector
        page.press(selector, "ArrowLeft")
        assert abs(now(selector) - changed + increment) < 1e-5, selector
        page.press(selector, "0")
        assert now(selector) == start, selector

    page.goto(url, wait_until="domcontentloaded")
    ready(f"s.source==='{BRIDGE}' && s.cinexReady")
    page.set_default_timeout(15000)
    page.evaluate("document.fonts.ready")
    pause()
    seek_fixture()
    initial = stats()
    assert initial["references"] == [STEEL] and initial["mode"] == "balanced"
    assert initial["inversionCount"] == 0 and initial["gridSize"] == 33
    assert page.locator("#screen canvas").evaluate("c=>!!c.getContext('webgl2')")
    assert "CC BY 3.0" in page.inner_text("#room").upper()
    layouts = {"match": probe(page, mobile)}
    capture("match")
    if mobile:
        capture("full", True)
    step("Open Bridge Clip on Steel Noir", "WebGL2 preview", "33³ balanced LUT", "Zero inversions",
         "Credit visible", "Reachable controls", fixtureSecond=1.6)

    page.evaluate("""() => {
      window.busySeen = false;
      const room = document.querySelector('#room');
      const observer = new MutationObserver(() => {
        if (room.ariaBusy === 'true' && document.querySelector('.academy-leader') &&
            document.querySelector('#exp-cube')?.disabled) {
          window.busySeen = true;
          observer.disconnect();
        }
      });
      observer.observe(room, {attributes: true, attributeFilter:['aria-busy']});
    }""")
    bundle("initial")
    assert page.evaluate("window.busySeen")
    for kind in ("cube", "xmp"):
        key = f"initial-33-{kind}"
        previous = outputs[key]
        download(key, "#quick-" + kind)
        assert outputs[key] == previous
    download("bridge-33-frame")
    step("Use both quick exports and pull the paused Bridge frame", "Busy countdown and disabled export during fit",
         "Quick CUBE and XMP match the desk", "Frame PNG at 1.600 seconds")
    tap("[data-tab=match]")
    ready("s.cinexReady")
    tiles = page.locator("#strength canvas").evaluate_all("""els=>els.map(c=>[c.dataset.strength,c.toDataURL()])""")
    assert [int(v) for v, _ in tiles] == [0, 17, 33, 50, 67, 83, 100]
    assert len({pixels for _, pixels in tiles}) == 7
    first = page.locator("#screen canvas").screenshot()
    page.keyboard.down("Backslash")
    assert page.get_attribute("#bypass", "aria-pressed") == "true"
    page.keyboard.up("Backslash")
    tap("#bypass")
    assert page.get_attribute("#bypass", "aria-pressed") == "true"
    assert first != page.locator("#screen canvas").screenshot()
    tap("#bypass")
    tap("#wipe")
    tap("#wipe")
    wipe = "#screen [role=slider]"
    drag("#screen canvas", (.25,.5), (.64,.5))
    ready("Math.abs(s.splitPos - .64) < .01")
    pos = now(wipe)
    page.press(wipe, "ArrowRight")
    assert now(wipe) > pos
    step("Bypass, restore and move the wipe", "Bypass changes pixels", "Wipe drags and steps",
         "Seven distinct graded cinex frames")

    look(KODAK)
    pooled = look(GOLD)
    assert pooled["references"] == [STEEL, KODAK, GOLD]
    if not mobile:
        ready("s.cinexReady")
        capture("pool")
    bundle("pool")
    source(B_CAM)
    assert stats()["references"] == [STEEL, KODAK, GOLD]
    look(A_CAM)
    for ref in (STEEL, KODAK, GOLD):
        look(ref)
    assert stats()["references"] == [A_CAM]
    assert page.locator(f"[data-look='{A_CAM}']").evaluate("""e=>{
      const bounds = e.closest('.gate').getBoundingClientRect();
      const item = e.getBoundingClientRect();
      return item.left >= bounds.left - 1 && item.right <= bounds.right + 1;
    }""")
    step("Pool three references, switch to B-Cam, add A-Cam and release the pool",
         "Pool survives source change", "Only A-Cam remains and is visible")
    bundle("paired", True)
    page.press("[data-tab=export]", "ArrowLeft")
    assert page.get_attribute("[data-tab=trim]", "aria-selected") == "true"
    layouts["trim"] = probe(page, mobile)
    mid = "[data-wheel=midtones]"
    page.press(mid, "ArrowRight")
    page.press(mid, "ArrowUp")
    page.press("#trim-exposure", "ArrowRight")
    trim = ready("s.trim.exposure===.02")["trim"]
    assert trim["midTint"] == [.005, .005], trim
    capture("trim", mobile)
    bundle("trim", True)
    if not mobile:
        tap(".scope-tabs [data-mode=cube3d]")
        download("trim-33-xmp")
        capture("export")
    tap("[data-tab=trim]")
    reset = '[aria-label="Reset colorist trim"]'
    tap(reset)
    for wheel, key in (("shadows", "shadowTint"), ("midtones", "midTint"), ("highlights", "highTint")):
        selector = f"[data-wheel={wheel}]"
        drag(selector, (.5,.5), (.72,.31))
        ready(f"s.trim.{key}?.some(v=>v!==0)")
        if mobile:
            page.press(selector, "0")
        else:
            page.dblclick(selector)
        ready(f"s.trim.{key}?.every(v=>v===0)")
    for key, increment in (("exposure", .02), ("contrast", .01), ("temp", .02), ("tint", .02), ("sat", .02), ("hue", .5)):
        tablet("#trim-" + key, increment)
    assert page.is_disabled(reset)
    step("Move and reset all three trackballs and six trim tablets",
         "Three tint pairs return to zero", "Keyboard steps", "Reset disabled when neutral", fixture=trim)


    tap("[data-tab=match]")
    look(STEEL)
    look(A_CAM)
    source(BRIDGE)
    pause()
    seek_fixture()
    previous = ready("s.cinexReady")["revision"]
    tap("#fit")
    ready(f"s.revision>{previous}")
    tap("[data-tab=export]")
    download("refit-33-cube")
    assert outputs["refit-33-cube"]["sha256"] != outputs["initial-33-cube"]["sha256"]
    tap("#play")
    page.wait_for_function("document.querySelector('video').currentTime>1.85")
    verify_play(True)
    pause()
    drag("#scrub", (.2,.5), (.71,.5))
    page.wait_for_function("""() => {
        const v=document.querySelector('video'); return !v.seeking && Math.abs(v.currentTime/v.duration-.71)<.06
    }""")
    current = page.locator("video").evaluate("v=>v.currentTime")
    page.press("#scrub", "ArrowRight")
    page.wait_for_function("t => document.querySelector('video').currentTime>t", arg=current)
    for expected in ("false", "true"):
        tap("#loop")
        assert page.get_attribute("#loop", "aria-pressed") == expected
    step("Re-fit Bridge at 1.600 s, play, scrub, nudge and loop", "Re-fit CUBE changed", "Time advances",
         "Black paused and white playing leaders", "Pointer and keyboard seeking", "Loop toggles")

    tap("[data-tab=match]")
    source(PORTRAIT)
    assert not page.is_visible("#play")
    assert source(B_CAM)["references"] == [A_CAM]
    log = source("src-slog3-bridge")
    assert log["idt"] == "slog3" and log["references"] == [KODAK]
    tap("#idt")
    page.keyboard.press("Escape")
    assert page.evaluate("document.activeElement.id") == "idt"
    for idt in ("rec709", "apple-log", "slog3", "vlog", "clog3", "srgb"):
        tap("#idt")
        if mobile:
            assert page.locator("[data-idt]").evaluate_all(
                "els=>els.length===6 && els.every(el=>Math.min(el.offsetWidth,el.offsetHeight)>=44)")
        tap(f"[data-idt='{idt}']")
        ready(f"s.idt==='{idt}'")
    tap("[data-mode=creative]")
    ready("s.mode==='creative'")
    tap("[data-mode=balanced]")
    ready("s.mode==='balanced' && s.cinexReady")
    step("Switch through four sources, six IDTs and both transfer modes",
         "Single-look automatic pairing", "S-Log3 recommends Kodak", "Escape returns focus")

    tap("#strength", position=dict(x=page.locator("#strength").bounding_box()["width"]/2, y=35))
    ready("s.strength===.5")
    drag("#strength", (.52,.72), (.81,.72))
    ready("s.strength>.76 && s.strength<.96")
    page.press("#strength", "End")
    ready("s.strength===1")
    for name in ("skin", "rolloff", "shadow", "smooth"):
        tablet("#slider-" + name, .01)
    ready("s.cinexReady")
    step("Tap, drag and reset Strength, then edit four Match tablets",
         "50% middle frame", "End reaches 100%", "0.01 increments", "Bipolar shadows restored")

    if page.is_visible(".scopes-panel"):
        tap("#scopes")
    assert not page.is_visible(".scopes-panel")
    tap("#scopes")
    traces = set()
    for mode in ("vectorscope", "waveform", "parade", "cube3d"):
        selector = f".scope-tabs [data-mode={mode}]"
        tap(selector)
        assert page.get_attribute(selector, "aria-pressed") == "true"
        traces.add(page.locator(".scope-canvas").evaluate("c=>c.toDataURL()"))
    assert len(traces) == 4
    drag(".scope-canvas-wrap", (.34,.49), (.7,.75))
    assert page.locator(".scope-canvas").evaluate("c=>c.toDataURL()") not in traces
    assert "inversion" in page.inner_text(".scope-stats").lower()
    step("Hide and show scopes, then rotate 3D Cube", "Four distinct traces", "Lattice redraws", "Inversion readout")

    def choose(selector, files):
        with page.expect_file_chooser() as event:
            tap(selector)
        field = "source-file" if selector == "#load-source" else "look-files"
        assert event.value.element.get_attribute("id") == field
        event.value.set_files(files)

    old = stats()
    for selector in ("#load-source", "#add-look"):
        choose(selector, dict(name="broken.png", mimeType="image/png", buffer=b"broken"))
        page.wait_for_function("/failed|decode|invalid/i.test(document.querySelector('#message').textContent)")
        assert stats()["source"] == old["source"] and stats()["references"] == old["references"]
    still = DIST / "samples" / "src-cinema-portrait.jpg"
    if mobile:
        choose("#load-source", still)
    else:
        box = page.locator("#screen canvas").bounding_box()
        for event in ("dragEnter", "dragOver", "drop"):
            cdp.send("Input.dispatchDragEvent", {
                "type": event, "x": box["x"] + box["width"]/2, "y": box["y"] + box["height"]/2,
                "data": {"items": [], "files": [str(still)], "dragOperationsMask": 1}
            })
            if event == "dragOver":
                assert page.is_visible(".drop-overlay") and not page.inner_text("#message")
                capture("drop")
    ready("s.source.startsWith('upload-')")
    choose("#add-look", [still, DIST / "samples" / "ref-tungsten-lab.jpg"])
    ready("s.references.length===3")
    look(GOLD)
    look(STEEL)
    five = ready()["references"]
    assert len(five) == 5 and page.is_disabled("#add-look")
    replace = look(A_CAM)["references"]
    assert replace == [*five[1:], A_CAM]
    probe(page, mobile)
    choose("#load-source", DIST / "samples" / "cinema-bridge.mp4")
    ready("s.source.startsWith('upload-vid-')")
    pause()
    assert page.locator("video").evaluate("v=>v.duration>4 && v.videoWidth===960")
    step("Reject damaged source and look, load stills, pool five and import a video",
         "Prior grade survives both errors", "Custom references", "Local MP4 decodes",
         stillInput="file picker" if mobile else "file drop")

    assert not errors, errors
    flow = dict(name=device, viewport=page.viewport_size, dpr=page.evaluate("devicePixelRatio"),
                input="touch and keyboard" if mobile else "mouse, keyboard and file drop",
                status="pass", steps=steps)
    page.context.close()
    return flow, dict(initial=initial, layouts=layouts, screenshots=shots, errors=errors), outputs


def main():
    with serve(DIST) as url, sync_playwright() as pw:
        browser = launch(pw)
        report = dict(app="lut-match-studio", tool="playwright", browser=browser.version,
                      route=urlsplit(url).path, flows=[])
        for mobile in (False, True):
            flow, checks, outputs = exercise(browser, url, mobile)
            report["flows"].append(flow)
            report[flow["name"]] = checks
            assert report.setdefault("downloads", outputs) == outputs
            if ORIGINAL:
                assert outputs == ORIGINAL
        report["comparison"] = dict(
            method="Raw bytes and SHA-256" if ORIGINAL else "SHA-256 across viewports",
            originalMatches=len(ORIGINAL)*2 if ORIGINAL else 0, identicalAcrossViewports=True,
        )
        browser.close()
    (QA / "frontend-review.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Studio QA passed", report["comparison"])


if __name__ == "__main__":
    main()
