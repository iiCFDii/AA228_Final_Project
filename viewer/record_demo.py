"""Record a replay page as a GIF by stepping the real page in a headless browser.

usage: python viewer/record_demo.py <replay.html> <out.gif> <out_still.png> <browser binary>
The impostor is revealed for the whole recording, so the kills show up too. The last frame is held.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

from PIL import Image

SIZE = (1120, 590)
TICK_MS, MEETING_MS, END_MS = 600, 3500, 5000


def main(page, gif, still, browser):
    text = open(page, encoding="utf-8").read()
    hook = ('go(Number(location.hash.slice(1))||0);'
            'document.getElementById("reveal").checked=location.search=="?r";show(cur);')
    assert text.count("\ngo(0);\n") == 1
    recs = json.loads(re.search(r'id="log" type="application/json">(.*?)</script>', text, re.S)
                      .group(1).replace("<\\/", "</"))
    kinds = [r["type"] for r in recs if r["type"] in ("tick", "meeting")]
    with tempfile.TemporaryDirectory() as d:
        copy = os.path.join(d, "p.html")
        open(copy, "w", encoding="utf-8").write(text.replace("\ngo(0);\n", "\n" + hook + "\n"))

        def shot(i, reveal):
            png = os.path.join(d, f"{i}_{reveal}.png")
            subprocess.run([browser, "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                            f"--window-size={SIZE[0]},{SIZE[1]}", f"--screenshot={png}",
                            f"file://{copy}{'?r' if reveal else ''}#{i}"],
                           check=True, capture_output=True)
            return Image.open(png).convert("RGB")

        frames = [shot(i, True) for i in range(len(kinds))]
        frames[-1].save(still)
    durations = [MEETING_MS if k == "meeting" else TICK_MS for k in kinds]
    durations[-1] = END_MS
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
           for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(len(frames), "frames,", sum(durations) / 1000, "seconds,", os.path.getsize(gif), "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])
