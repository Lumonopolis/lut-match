"""Film web/dist with Playwright Chromium, Pillow, and FFmpeg."""

import argparse
import hashlib
import json
from math import ceil
import subprocess
from bisect import bisect_right
from io import BytesIO
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "web/dist"
ASSETS = ROOT / "docs/assets"
VIDEO = ASSETS / "lut-match-showcase.mp4"
POSTER = ASSETS / "studio-poster.png"
DURATION, FPS = 24.2, 30
TOTAL = round(DURATION*FPS)
CUTS = {
    0: "screen", 48: "steel", 84: "screen", 192: "steel", 228: "screen", 300: "source",
    336: "acam", 372: "screen", 450: "trim", 486: "screen", 540: "scopeTabs",
    582: "export", 630: "export", 666: "whole",
}
BRIDGE = [(0, 48, 0), (84, 192, 18), (228, 300, 48)]
STEEL = "[data-look=ref-steel-noir]"
KODAK = "[data-look=ref-kodak-2383-cinema]"
GOLD = "[data-look=ref-golden-cinema]"
ACAM = "[data-look=ref-acam-bridge]"
BCAM = "[data-source=src-bcam-bridge]"
IMAGE = "#screen .viewport-canvas-wrap"
TAPS = {
    57: STEEL, 58: KODAK, 201: KODAK, 213: GOLD, 309: BCAM, 342: ACAM, 349: GOLD,
    357: KODAK, 363: STEEL, 456: "[data-tab=trim]", 549: "[data-mode=cube3d]",
    588: "[data-tab=export]",
}
DOWNLOADS = {603: "cube", 639: "xmp"}
MIDS = [(a+b)//2 for a, b in zip(CUTS, [*list(CUTS)[1:], TOTAL])]
DETAILS = [0, 54, 62, 84, 87, 93, 111, 134, 177, 204, 222, 241, 307, 317, 336, 343, 353, 369, 371, 383,
           405, 426, 459, 476, 480, 484, 519, 544, 553, 579, 591, 604, 628, 640, 657, 674, 725]
MARKS = sorted(set(MIDS+DETAILS))


def ease(n, start, end):
    u = (n-start)/(end-start)
    return u*u*(3-2*u)


def capture(page, work, output):
    page.wait_for_function("window.__lutStats?.ready && document.querySelector('video')?.readyState >= 2")
    page.evaluate("document.querySelector('video').pause()")
    page.evaluate("document.fonts.ready")
    page.evaluate(Path(__file__).with_name("showcase_camera.js").read_text())
    renderer = page.locator("#screen").get_attribute("data-renderer")
    assert renderer == "webgl2", renderer
    events, frames, files = {}, {}, {}

    def move(name, to=None, t=0):
        page.evaluate("camera.go", [name, to, t])

    def wait():
        page.evaluate("camera.paint")
        page.wait_for_function("window.__lutStats.ready")
        page.evaluate("camera.paint")

    def rest():
        page.mouse.move(1279, 899)

    def point(selector, x=.5, y=.5):
        return page.evaluate("args => camera.point(...args)", [selector, x, y])

    def tap(selector, x=.5):
        target = point(selector, x)
        if not page.evaluate("""([s,x,y]) => document.querySelector(s).contains(
            document.elementFromPoint(x,y))""", [selector, *target]):
            raise ValueError(f"{selector} out of frame at {target}")
        page.mouse.click(*target)
        rest()

    def drag(selector, n, start, end, x, y=.5):
        page.mouse.move(*point(selector, x, y))
        if n == start:
            page.mouse.down()
        if n == end:
            page.mouse.up()
            rest()
        page.evaluate("camera.paint")

    def export(kind):
        with page.expect_download() as pending:
            tap(f"#exp-{kind}")
        file = pending.value
        name = file.suggested_filename
        data = file.path().read_bytes()
        if kind == "cube":
            assert b"LUT_3D_SIZE 33" in data and len(data.splitlines()) >= 33**3
        else:
            ElementTree.fromstring(data)
            assert b"crs:PresetType=" in data
        saved = page.locator("#saved").inner_text()
        assert name.endswith("." + kind) and name.lower() in saved.lower(), saved
        files[kind] = dict(filename=name, saved=saved, size=len(data), sha256=hashlib.sha256(data).hexdigest())

    move("whole")
    tap(KODAK)
    tap(STEEL)
    tap(IMAGE, .999)
    tap("#bypass")
    wait()
    prev = None
    for n in range(TOTAL):
        changed = n in CUTS or n in TAPS
        if n in CUTS:
            print(f"{n:3}  {CUTS[n]}", flush=True)
            shot = n
            move(CUTS[n])
        if n == 87:
            move("whole")
            tap("#bypass")
            move("screen")
            changed = True
        if n == 228:
            move("whole")
            tap("#wipe")
            move("screen")
        if n == 372:
            tap(IMAGE, .92)
        if 339 <= n <= 354:
            move("acam", "pool", ease(n, 339, 354))
            changed = True
        if 543 <= n <= 558:
            move("scopeTabs", "scopes", ease(n, 543, 558))
            changed = True
        if n in TAPS:
            tap(TAPS[n])
            page.evaluate("camera.animate", n)
            wait()
        if any(0 < n-start < 7 for start in TAPS):
            page.evaluate("camera.animate", n)
            changed = True
        if 93 <= n <= 129:
            drag(IMAGE, n, 93, 129, .999 - .499*ease(n, 93, 129))
            changed = True
        if 384 <= n <= 426:
            drag(IMAGE, n, 384, 426, .92 - .44*ease(n, 384, 426))
            changed = True
        if 465 <= n <= 483:
            t = ease(n, 465, 483)
            drag("[data-wheel=midtones]", n, 465, 483, .5+.15*t, .5-.28*t)
            changed = True
        if 558 <= n <= 579:
            t = ease(n, 558, 579)
            drag(".scope-canvas-wrap", n, 558, 579, .32+.36*t, .54-.11*t)
            changed = True
        if n == 600:
            page.clock.install()
            page.clock.pause_at((page.evaluate("Date.now()")+250)/1000)
        if n > 600:
            page.clock.run_for(round(n*1000/FPS)-round((n-1)*1000/FPS))
        if n in DOWNLOADS:
            export(DOWNLOADS[n])
        if any(0 <= n-start < 7 for start in DOWNLOADS):
            page.evaluate("camera.animate", n)
            changed = True
        if n == 714:
            changed = True
        if n == TOTAL-1:
            assert not page.locator("#message").inner_text()
            assert files["xmp"]["filename"] in page.locator("#saved").inner_text()
        for start, end, first in BRIDGE:
            if start <= n < end and (output or n in MARKS or n in CUTS):
                src = first + (n-start)*24//FPS
                if src != prev:
                    frames[n] = page.evaluate("camera.seek", src)
                    prev = src
                    changed = True
                elif changed:
                    frames[n] = page.evaluate("camera.shader")
        if n in MARKS or n in CUTS or n in TAPS:
            events[n] = page.evaluate("() => ({...window.__lutStats, shader:camera.shader()})")
            if n in (480, 484):
                events[n]["midtones"] = page.evaluate("camera.offset")
                assert events[n]["midtones"]["fraction"] >= .4
            if n == 354:
                assert page.evaluate("""() => ['#looks .frames', '#sources .frames', '#looks h2', '#sources h2']
                    .every(s => {
                      const b = document.querySelector(s).getBoundingClientRect();
                      return b.left >= 0 && b.top >= 0 && b.bottom <= 720 &&
                        (s.endsWith('h2') || b.right <= 1280);
                    })""")
        if (output and changed) or (not output and n in MARKS):
            if CUTS[shot] == "screen":
                h = int(page.locator(".mask").bounding_box()["height"]/2) * 2
                top = (720 - h)//2
                source = page.screenshot(clip=dict(x=0, y=top, width=1280, height=h))
                frame = Image.new("RGB", (1280,720))
                frame.paste(Image.open(BytesIO(source)), (0,top))
                buf = BytesIO()
                frame.save(buf, format="PNG", compress_level=2)
                png = buf.getvalue()
            else:
                png = page.screenshot(clip=dict(x=0, y=0, width=1280, height=720))
        if output:
            output.write(png)
            if n == TOTAL-1:
                (work / POSTER.name).write_bytes(png)
        elif n in MARKS:
            (work / f"frame-{n}.png").write_bytes(png)

    assert events[0]["shader"]["original"] == 1 and events[87]["shader"]["original"] == 0
    assert abs(events[134]["shader"]["split"]-.5) < .005 and events[241]["shader"]["split"] == 0
    assert abs(events[725]["shader"]["split"]-.48) < .005
    assert [len(events[n]["references"]) for n in (62, 222, 343, 371)] == [1, 3, 4, 1]
    assert events[725]["shader"]["stamp"] != events[426]["shader"]["stamp"]
    return dict(renderer=renderer, shots=CUTS, cameras=page.evaluate("camera.poses"), events=events, seeks=frames, downloads=files)


def film(work, output):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kw):
            super().__init__(*args, directory=DIST, **kw)

        def translate_path(self, path):
            return super().translate_path(path.removeprefix("/lut-match/").lstrip("/"))

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("requestfailed", lambda r: errors.append(r.url))
            page.goto(f"http://127.0.0.1:{server.server_port}/lut-match/")
            result = capture(page, work, output)
            assert not errors, errors
            browser.close()
            return result
        finally:
            server.shutdown()


def review(work, dest, video, report):
    dest.mkdir(exist_ok=True, parents=True)
    if video:
        expr = "+".join(f"eq(n,{n})" for n in MARKS)
        subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", f"select='{expr}'",
                        "-fps_mode", "passthrough", "-start_number", "0", work / "shot-%d.png"], check=True)
    for i, n in enumerate(MARKS):
        src = work / (f"shot-{i}.png" if video else f"frame-{n}.png")
        (dest / f"frame-{n}.png").write_bytes(src.read_bytes())
    font = ImageFont.load_default(size=16)
    for name, frames in [("shots", MIDS), ("details", DETAILS)]:
        sheet = Image.new("RGB", (3*568, ceil(len(frames)/3)*345), "#131313")
        draw = ImageDraw.Draw(sheet)
        for j, n in enumerate(frames):
            x, y = (j%3)*568+4, (j//3)*345
            shot = bisect_right(list(CUTS), n)
            draw.text((x, y+4), f"Shot {shot:02}    |    {n/FPS:05.2f} s    |    Frame {n}", font=font)
            with Image.open(dest / f"frame-{n}.png") as frame:
                sheet.paste(frame.resize((560, 315), Image.Resampling.LANCZOS), (x, y+26))
        sheet.save(dest / f"{name}.jpg", quality=95, subsampling=0)
    (dest / "film.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Only capture review frames")
    parser.add_argument("--review-dir", type=Path, help="Save frames, sheets and shader telemetry")
    args = parser.parse_args()
    if args.preview and not args.review_dir:
        parser.error("--preview needs --review-dir")
    if not (DIST / "index.html").exists():
        parser.error("Build web/dist before filming")
    ASSETS.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ASSETS) as tmp:
        work = Path(tmp)
        video = None
        if args.preview:
            report = film(work, None)
        else:
            video = work / VIDEO.name
            cmd = ["ffmpeg", "-v", "error", "-f", "image2pipe", "-vcodec", "png", "-framerate",
                   str(FPS), "-i", "-", "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={DURATION}",
                   "-c:v", "libx264", "-profile:v", "main", "-level:v", "4.0", "-pix_fmt", "yuv420p",
                   "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
                   "-metadata", "comment=Adapted from Tears of Steel, Blender Foundation, CC BY 3.0 "
                   "(https://creativecommons.org/licenses/by/3.0/). Excerpts graded with lut-match.",
                   "-movflags", "+faststart", video]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
                report = film(work, enc.stdin)
            if enc.returncode:
                raise subprocess.CalledProcessError(enc.returncode, cmd)
        if args.review_dir:
            review(work, args.review_dir, video, report)
        if video:
            video.replace(VIDEO)
            (work / POSTER.name).replace(POSTER)


if __name__ == "__main__":
    main()
