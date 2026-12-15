#!/usr/bin/env python3
"""
Overlay the OSM centrelines and the 1 m buffer on train images, reading straight from the zip (no need to
unpack the gigabyte of images). Answers RQ3: does the label sit on the road, or is it shifted?

Usage:
  python3 overlay_labels.py --zip path/to/HOTOSM_Train.zip --out outputs/overlays

Needs: pip install pillow shapely
Writes one PNG sheet per city (12 random tiles with roads, fixed seed).
Magenta = OSM centreline. Translucent yellow = the ±1 m band (the F1 tolerance).
"""

import argparse
import csv
import io
import pathlib
import random
import zipfile

from PIL import Image, ImageDraw
from shapely import from_wkt, get_parts

CITY = {
    "0.2953": "Freetown",
    "0.2954": "Freetown",
    "0.2985": "Nairobi",
    "0.2477": "Stellenbosch",
    "0.2478": "Stellenbosch",
}
SCALE = 2  # each tile is shown at 512 px
COLS = 4
HEADER = 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to the competition train zip")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--per-city", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(pathlib.Path(a.zip).expanduser()) as z:
        names = set(z.namelist())
        csv_name = next(n for n in sorted(names) if n.endswith("Train.csv"))
        prefix = csv_name[: -len("Train.csv")]
        with z.open(csv_name) as fh:
            rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig")))
        by_city = {}
        for r in rows:
            if r["geometry"].strip() != "MULTILINESTRING EMPTY":
                by_city.setdefault(CITY.get(r["metres_per_pixel"].strip(), "other"), []).append(r)

        rng = random.Random(a.seed)
        tile = 256 * SCALE
        for city, rs in sorted(by_city.items()):
            pick = rng.sample(rs, min(a.per_city, len(rs)))
            n_rows = (len(pick) + COLS - 1) // COLS
            sheet = Image.new("RGB", (COLS * tile, n_rows * (tile + HEADER)), "white")
            draw_sheet = ImageDraw.Draw(sheet)
            for i, r in enumerate(pick):
                img_name = f"{prefix}images/{r['ID']}.png"
                if img_name not in names:
                    print(f"{img_name} not found in the zip; skipped")
                    continue
                with z.open(img_name) as fh:
                    img = Image.open(fh).convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
                layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
                d = ImageDraw.Draw(layer)
                band = max(1, round(2 * SCALE / float(r["metres_per_pixel"])))  # 2 m wide = ±1 m
                for line in get_parts(from_wkt(r["geometry"])):
                    # continuous coordinate x -> view x*SCALE; PIL centres pixel j at j, hence the -0.5
                    pts = [(x * SCALE - 0.5, y * SCALE - 0.5) for x, y in line.coords]
                    d.line(pts, fill=(255, 230, 0, 80), width=band)
                    d.line(pts, fill=(255, 0, 255, 255), width=1)
                img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
                x0, y0 = (i % COLS) * tile, (i // COLS) * (tile + HEADER)
                sheet.paste(img, (x0, y0 + HEADER))
                draw_sheet.text((x0 + 4, y0 + 5), f"{r['ID']}  mpp={r['metres_per_pixel']}", fill="black")
            path = out / f"overlay_{city}.png"
            sheet.save(path)
            print(f"Saved: {path}")


if __name__ == "__main__":
    main()
