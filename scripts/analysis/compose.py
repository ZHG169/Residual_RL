"""Put a synced x-z trajectory panel next to each per-seed MuJoCo video and join them per method.

argv: scratch_dir out_dir.  Needs all_traj.json (with _videos), traj.json (block outlines) and media/<key>.mp4.
"""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((S / "all_traj.json").read_text())
PICKS = D.pop("_videos")
S0 = json.loads((S / "traj.json").read_text())["50001"]["residual"]["steps"][0]
BLOCKS = [S0["L"], S0["R"]]
STARTS = list(range(50000, 50100))
PW, PH = 420, 720
X0, X1, Z0, Z1 = -55, 55, -50, 135
ML, MT = 40, 70
K = (PW - ML - 14) / (X1 - X0)
COL = {"hand": (110, 119, 130), "residual": (42, 120, 214), "rl": (235, 104, 52)}
RED = (200, 60, 45)
F = ImageFont.load_default(size=17)
FS = ImageFont.load_default(size=13)


def sx(x):
    return ML + (x - X0) * K


def sz(z):
    return MT + (Z1 - z) * K


def base(key, method):
    im = Image.new("RGB", (PW, PH), (250, 251, 252))
    d = ImageDraw.Draw(im, "RGBA")
    for g in range(-50, 51, 25):
        d.line([(sx(g), sz(Z1)), (sx(g), sz(Z0))], fill=(232, 236, 239))
        d.text((sx(g), sz(Z0) + 4), str(g), font=FS, fill=(120, 130, 140), anchor="mt")
    for g in range(-50, 136, 25):
        d.line([(sx(X0), sz(g)), (sx(X1), sz(g))], fill=(232, 236, 239))
        d.text((ML - 6, sz(g)), str(g), font=FS, fill=(120, 130, 140), anchor="rm")
    d.text((sx(X1), sz(Z0) + 20), "x mm", font=FS, fill=(120, 130, 140), anchor="rt")
    d.text((ML, MT - 16), "z mm (side view, goal = +)", font=FS, fill=(120, 130, 140))
    d.rectangle([sx(X0), sz(-45), sx(X1), sz(Z0)], fill=(214, 219, 225))
    for b in BLOCKS:
        d.polygon([(sx(x), sz(z)) for x, z in b], fill=(140, 190, 240, 90), outline=(90, 110, 130))
    for e in D[key]:  # every start of this seed, faint; failures faint red
        pts = [(sx(p[0]), sz(p[2])) for p in e["p"]]
        d.line(pts, fill=(*(COL[method] if e["ok"] else RED), 40), width=1)
    d.line([(sx(-3), sz(0)), (sx(3), sz(0))], fill=(20, 30, 40), width=2)
    d.line([(sx(0), sz(-3)), (sx(0), sz(3))], fill=(20, 30, 40), width=2)
    return im


def dashed(d, a, b, fill, dash=6):
    a, b = np.array(a, float), np.array(b, float)
    n = int(np.linalg.norm(b - a) // dash)
    for i in range(0, n, 2):
        d.line([tuple(a + (b - a) * i / n), tuple(a + (b - a) * min(i + 1, n) / n)], fill=fill, width=2)


def panel(bg, method, title, ep, start, i, final):
    im = bg.copy()
    d = ImageDraw.Draw(im, "RGBA")
    P = ep["p"]
    p0 = P[0]
    dashed(d, (sx(p0[0]), sz(p0[2])), (sx(0), sz(0)), (110, 119, 130))
    c = COL[method] if (ep["ok"] or not final) else RED
    pts = [(sx(p[0]), sz(p[2])) for p in P[: i + 1]]
    if len(pts) > 1:
        d.line(pts, fill=c, width=3)
    x, y, z = P[i]
    d.rectangle([sx(x - 14.3), sz(z + 40), sx(x + 14.3), sz(z - 40)], outline=c, width=2)
    d.ellipse([sx(x) - 5, sz(z) - 5, sx(x) + 5, sz(z) + 5], fill=c, outline=(255, 255, 255))
    d.rectangle([0, 0, PW, 54], fill=(20, 20, 20))
    d.text((10, 6), title, font=F, fill=(255, 255, 255))
    status = ("SUCCESS" if ep["ok"] else "FAIL") if final else f"step {i}"
    d.text((10, 30), f"start {start}  {status}   x {x:+.1f}  z {z:.1f} mm", font=F, fill=(255, 214, 90))
    return np.asarray(im)


def main():
    groups = {"hand": ["hand"], "residual": [f"residual_{s}" for s in range(10)], "rl": [f"rl_{s}" for s in range(10)]}
    for method, keys in groups.items():
        path = OUT / f"test37_{method}_all_seeds.mp4"
        with imageio.get_writer(path, fps=25, codec="libx264", pixelformat="yuv420p",
                                ffmpeg_params=["-crf", "26", "-movflags", "+faststart"]) as w:
            for key in keys:
                seed = key.split("_")[-1] if "_" in key else ""
                ok = sum(e["ok"] for e in D[key])
                title = {"hand": "pi_H", "residual": f"Residual seed {seed}", "rl": f"Only RL seed {seed}"}[method] + f"  ({ok}/100)"
                bg = base(key, method)
                frames = imageio.get_reader(S / "media" / f"{method}_{seed or 0}.mp4")
                fi = iter(frames)
                for start in PICKS[key]:
                    ep = D[key][STARTS.index(start)]
                    for i in range(1, 126):  # 100 steps + 25 hold frames, as recorded
                        k = min(i, 100)
                        w.append_data(np.hstack([next(fi), panel(bg, method, title, ep, start, k, i > 100)]))
                frames.close()
        print("saved", path)


if __name__ == "__main__":
    main()
