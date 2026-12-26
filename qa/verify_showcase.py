"""Check the silent Studio film and its playback on mobile WebKit."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

from verify_studio import serve

FILM = Path(__file__).resolve().parents[1] / "docs/assets/lut-match-showcase.mp4"
MARKS = (1.6, 1.9, 2.8, 3.1, 4.3, 6.4, 7.1, 7.6, 10, 11.4, 12.4, 14.2, 15.2, 16.2, 18, 19.4, 20.1, 21, 21.3, 22.2)


def streams():
    data = FILM.read_bytes()
    moov, mdat = data.find(b"moov"), data.find(b"mdat")
    assert 0 < moov < mdat
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", FILM,
    ]))
    v, a = info["streams"]
    assert (v["codec_name"], v["profile"], v["level"], v["pix_fmt"]) == ("h264", "Main", 40, "yuv420p")
    assert (v["width"], v["height"], v["nb_frames"], v["avg_frame_rate"]) == (1280, 720, "726", "30/1")
    assert (a["codec_name"], a["profile"], a["sample_rate"], a["channels"]) == ("aac", "LC", "48000", 2)
    assert abs(float(info["format"]["duration"]) - 24.2) < .01
    assert "Blender Foundation" in info["format"]["tags"]["comment"]
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", FILM, "-vn", "-f", "s16le", "-"])
    assert not any(pcm) and 0 <= len(pcm)//4 - 1161600 < 1024
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), moov=moov, mdat=mdat,
                samples_per_channel=len(pcm)//4, silence=True)


def playback(output):
    with serve(FILM.parent) as url, sync_playwright() as pw:
        browser = pw.webkit.launch()
        page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True,
                                is_mobile=True, device_scale_factor=3)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.set_content(f"""<meta name="viewport" content="width=device-width, initial-scale=1">
          <body style="margin:0"><button onclick="film.play()">Play</button>
          <video id="film" width="390" playsinline src="{url}{FILM.name}"></video></body>""")
        page.locator("button").tap()
        page.wait_for_function("film.currentTime > .92")
        start = page.evaluate("[film.videoWidth,film.videoHeight,film.duration,film.currentTime,film.paused,film.muted,film.error]")
        assert start[:2] == [1280, 720] and abs(start[2]-24.2) < .01 and start[4:] == [False, False, None]
        page.locator("video").screenshot(path=output / "webkit-start.png")
        seeks = []
        for t in MARKS:
            page.evaluate("t => film.currentTime = t", t)
            page.wait_for_function("""t => !film.seeking && !film.paused && !film.error
                && film.readyState >= 3 && film.currentTime > t + .15""", arg=t, timeout=8000)
            seeks.append(page.evaluate("[film.readyState,film.currentTime,film.error]"))
        page.wait_for_function("film.ended", timeout=8000)
        end = page.evaluate("[film.currentTime,film.ended,film.error]")
        assert not errors and end[1:] == [True, None]
        page.locator("video").screenshot(path=output / "webkit-end.png")
        browser.close()
        return dict(playback=start, targets=MARKS, seeks=seeks, complete=end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    report = streams()
    report.update(playback(folder))
    (folder / "webkit-film.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["sha256"], len(report["seeks"]), "seeks passed")
