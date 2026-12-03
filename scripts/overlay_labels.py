#!/usr/bin/env python3
"""
Superpone las centrelines de OSM y el buffer de 1 m sobre imágenes de train, leyendo directo
del zip (no hace falta descomprimir el giga de imágenes). Sirve para RQ3: ¿la etiqueta cae
sobre la vía, o está corrida?

Uso (en tu PC):
  python3 overlay_labels.py --zip ~/Descargas/"HOTOSM_Train(2).zip" \
      --out ~/proyectos/hotosm-road-extraction/outputs/overlays

Requiere: pip install pillow shapely
Genera una lámina PNG por ciudad (12 teselas con carreteras elegidas al azar, semilla fija).
Magenta = centreline de OSM. Amarillo translúcido = franja de ±1 m (la tolerancia de la F1).
"""
import argparse
import csv
import io
import pathlib
import random
import zipfile

from PIL import Image, ImageDraw
from shapely import from_wkt, get_parts

CITY = {"0.2953": "Freetown", "0.2954": "Freetown", "0.2985": "Nairobi",
        "0.2477": "Stellenbosch", "0.2478": "Stellenbosch"}
SCALE = 2      # cada tesela se ve a 512 px
COLS = 4
HEADER = 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="ruta a HOTOSM_Train(2).zip")
    ap.add_argument("--out", required=True, help="carpeta de salida")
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
                by_city.setdefault(CITY.get(r["metres_per_pixel"].strip(), "otra"), []).append(r)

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
                    print(f"No encuentro {img_name} en el zip; la salto")
                    continue
                with z.open(img_name) as fh:
                    img = Image.open(fh).convert("RGB").resize((tile, tile), Image.Resampling.NEAREST)
                layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
                d = ImageDraw.Draw(layer)
                band = max(1, round(2 * SCALE / float(r["metres_per_pixel"])))  # 2 m de ancho = ±1 m
                for line in get_parts(from_wkt(r["geometry"])):
                    # coordenada continua x -> vista x*SCALE; PIL centra el píxel j en j, de ahí el -0,5
                    pts = [(x * SCALE - 0.5, y * SCALE - 0.5) for x, y in line.coords]
                    d.line(pts, fill=(255, 230, 0, 80), width=band)
                    d.line(pts, fill=(255, 0, 255, 255), width=1)
                img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
                x0, y0 = (i % COLS) * tile, (i // COLS) * (tile + HEADER)
                sheet.paste(img, (x0, y0 + HEADER))
                draw_sheet.text((x0 + 4, y0 + 5), f"{r['ID']}  mpp={r['metres_per_pixel']}", fill="black")
            path = out / f"overlay_{city}.png"
            sheet.save(path)
            print(f"Guardado: {path}")


if __name__ == "__main__":
    main()
