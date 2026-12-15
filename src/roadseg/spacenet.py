"""E10: SpaceNet 3 Roads (CC BY-SA 4.0) -> 256x256 training tiles at our scale (CPU only).

Source: public bucket s3://spacenet-dataset/spacenet/SN3_roads/train/<AOI>/ read over anonymous HTTPS.
For each PS-RGB image (1300x1300 GeoTIFF, uint16, EPSG:4326):
  1. no-data = pixels where all three bands are 0;
  2. 2-98 percentile stretch per band on the valid pixels -> uint8;
  3. resample to square pixels of TARGET_MPP metres (the degree grid is not square in metres: x shrinks with
     cos(lat)); lines (WKT_Pix of the AOI label CSV, pixel coordinates of the original image) get the same scale;
  4. cut 256x256 tiles on a grid that covers the image (last tile flush with the edge, so tiles may overlap);
     drop tiles with more than MAX_NODATA of no-data; lines are clipped to the tile, 2 decimals, as in Train.csv.
Outputs in --out: images/<ID>.png, tiles.csv (ID, geometry, metres_per_pixel, city, source key, x0, y0,
nodata), provenance.csv (S3 key, size, ETag of every source file), overlays/<city>.png (control).

CLI: python -m roadseg.spacenet --out /kaggle/working/spacenet --aois AOI_5_Khartoum,AOI_4_Shanghai,AOI_2_Vegas
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from shapely import affinity
from shapely.geometry import MultiLineString

from .config import TILE_SIZE

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
PREFIX = "spacenet/SN3_roads/train"
TARGET_MPP = 0.295  # our tiles: Freetown 0.2953 m (Web Mercator zoom 19)
MAX_NODATA = 0.05
CITY = {"AOI_2_Vegas": "Vegas", "AOI_3_Paris": "Paris", "AOI_4_Shanghai": "Shanghai", "AOI_5_Khartoum": "Khartoum"}


def metres_per_degree(lat: float) -> tuple[float, float]:
    """(metres per degree of longitude, of latitude) on the WGS84 ellipsoid at latitude `lat`."""
    p = math.radians(lat)
    lon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p)
    lat_m = 111132.92 - 559.82 * math.cos(2 * p) + 1.175 * math.cos(4 * p)
    return lon, lat_m


def stretch(img: np.ndarray, valid: np.ndarray, low: float = 2, high: float = 98) -> np.ndarray:
    """uint16 (H, W, 3) -> uint8 with a per-band percentile stretch computed on valid pixels; no-data -> 0."""
    out = np.zeros(img.shape, np.uint8)
    if not valid.any():
        return out
    for c in range(img.shape[2]):
        band = img[..., c].astype(np.float32)
        lo, hi = np.percentile(band[valid], [low, high])
        scaled = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        out[..., c] = np.where(valid, np.round(scaled), 0).astype(np.uint8)
    return out


def tile_origins(length: int, size: int = TILE_SIZE) -> list[int]:
    """Tile starts covering [0, length): evenly spread, the last one flush with the end (overlap allowed)."""
    if length <= size:
        return [0] if length == size else []
    n = math.ceil(length / size)
    return [round(i * (length - size) / (n - 1)) for i in range(n)]


def lines_from_wkt(wkts: list[str]) -> MultiLineString:
    parts = []
    for w in wkts:
        g = shapely.from_wkt(w)
        if not g.is_empty:
            parts += [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 0]
    return MultiLineString(parts)


def clip_to_tile(lines, x0: float, y0: float, size: int = TILE_SIZE) -> str:
    """Lines inside [x0, x0+size) x [y0, y0+size), shifted to tile coordinates, as a 2-decimal WKT."""
    clipped = shapely.clip_by_rect(lines, x0, y0, x0 + size, y0 + size)
    parts = [p for p in shapely.get_parts(clipped) if p.geom_type == "LineString" and p.length > 0]
    if not parts:
        return "MULTILINESTRING EMPTY"
    geom = affinity.translate(MultiLineString(parts), -x0, -y0)
    return shapely.to_wkt(geom, rounding_precision=2, trim=False)


def prepare_image(
    img: np.ndarray,
    lat: float,
    deg_px: tuple[float, float],
    wkts: list[str],
    stem: str,
    target_mpp: float = TARGET_MPP,
    max_nodata: float = MAX_NODATA,
):
    """One source image -> list of (tile_id, uint8 tile, wkt, x0, y0, nodata fraction) at target_mpp."""
    h, w = img.shape[:2]
    valid = (img != 0).any(axis=2)
    rgb = stretch(img, valid)
    m_lon, m_lat = metres_per_degree(lat)
    sx = deg_px[0] * m_lon / target_mpp  # new pixels per old pixel along x
    sy = deg_px[1] * m_lat / target_mpp
    nw, nh = round(w * sx), round(h * sy)
    sx, sy = nw / w, nh / h  # exact factors of the integer size, applied to image and lines alike
    rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    valid_r = np.asarray(Image.fromarray(valid.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 0
    lines = affinity.scale(lines_from_wkt(wkts), xfact=sx, yfact=sy, origin=(0, 0))
    tiles = []
    for y0 in tile_origins(nh):
        for x0 in tile_origins(nw):
            nodata = 1.0 - float(valid_r[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE].mean())
            if nodata > max_nodata:
                continue
            tiles.append(
                (
                    f"SN3_{stem}_x{x0}_y{y0}",
                    rgb[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE].copy(),
                    clip_to_tile(lines, x0, y0),
                    x0,
                    y0,
                    nodata,
                )
            )
    return tiles, (nw, nh)


# ---------------------------------------------------------------- S3 access (anonymous HTTPS)


def _get(url: str, tries: int = 5) -> bytes:
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:  # network hiccups: retry with backoff
            if t == tries - 1:
                raise
            time.sleep(2**t)


def list_keys(prefix: str) -> list[dict]:
    """[{key, size, etag}] of every object under prefix (ListObjectsV2, paged)."""
    out, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        x = _get(url).decode()
        for block in re.findall(r"<Contents>(.*?)</Contents>", x, re.S):
            out.append(
                {
                    "key": re.search(r"<Key>(.*?)</Key>", block).group(1),
                    "size": int(re.search(r"<Size>(\d+)</Size>", block).group(1)),
                    "etag": re.search(r"<ETag>(.*?)</ETag>", block).group(1).replace("&quot;", "").strip('"'),
                }
            )
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m:
            return out
        token = m.group(1)


def read_geotiff(data: bytes) -> tuple[np.ndarray, float, tuple[float, float]]:
    """(uint16 image, latitude of the image centre, (deg per px x, deg per px y)) from GeoTIFF bytes."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as t:
        page = t.pages[0]
        img = page.asarray()
        sx, sy = page.tags["ModelPixelScaleTag"].value[:2]
        top_lat = page.tags["ModelTiepointTag"].value[4]
    return img, top_lat - sy * img.shape[0] / 2, (sx, sy)


def _process(job):
    key, stem, wkts, out_dir = job
    img, lat, deg_px = read_geotiff(_get(f"{BUCKET}/{key}"))
    tiles, size = prepare_image(img, lat, deg_px, wkts, stem)
    rows = []
    for tid, rgb, wkt, x0, y0, nodata in tiles:
        Image.fromarray(rgb).save(os.path.join(out_dir, "images", f"{tid}.png"))
        rows.append(
            {
                "ID": tid,
                "geometry": wkt,
                "metres_per_pixel": TARGET_MPP,
                "source_key": key,
                "x0": x0,
                "y0": y0,
                "nodata": round(nodata, 4),
            }
        )
    return key, rows, size, lat


def save_overlay(out_dir: str, tile_id: str, wkt: str, path: str) -> None:
    """Image with the 5 px training band in semi-transparent red, enlarged x2."""
    from .geometry import band_mask, parse_wkt

    img = np.asarray(Image.open(os.path.join(out_dir, "images", f"{tile_id}.png")).convert("RGB")).astype(np.float32)
    band = band_mask(parse_wkt(wkt)) > 0
    over = img.copy()
    over[band] = 0.45 * over[band] + 0.55 * np.array([255, 0, 0])
    both = np.concatenate([img, np.full((TILE_SIZE, 8, 3), 255.0), over], axis=1).astype(np.uint8)
    Image.fromarray(both).resize((both.shape[1] * 2, TILE_SIZE * 2), Image.NEAREST).save(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--aois", default="AOI_5_Khartoum,AOI_4_Shanghai,AOI_2_Vegas")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-images", type=int, default=0, help="debug: first N images per AOI")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    provenance, jobs = [], []
    for aoi in a.aois.split(","):
        keys = list_keys(f"{PREFIX}/{aoi}/")
        label_key = f"{PREFIX}/{aoi}/SN3_roads_train_{aoi}_road_labels.csv"
        labels = pd.read_csv(io.BytesIO(_get(f"{BUCKET}/{label_key}")))
        by_image = labels.groupby("ImageId")["WKT_Pix"].apply(list).to_dict()
        rgb = [k for k in keys if "/PS-RGB/" in k["key"] and k["key"].endswith(".tif")]
        if a.limit_images:
            rgb = sorted(rgb, key=lambda k: int(re.search(r"img(\d+)", k["key"]).group(1)))[: a.limit_images]
        provenance += [k for k in keys if k["key"] == label_key] + rgb
        n_no_label = 0
        for k in rgb:
            num = re.search(r"_img(\d+)\.tif$", k["key"]).group(1)
            image_id = f"{aoi}_img{num}"
            if image_id not in by_image:  # no label row at all: roads unknown, skip the image
                n_no_label += 1
                continue
            jobs.append((k["key"], f"{CITY[aoi]}_img{num}", by_image[image_id], a.out))
        print(
            f"{aoi}: {len(rgb)} PS-RGB images ({sum(k['size'] for k in rgb) / 2**30:.2f} GiB), "
            f"{n_no_label} without labels skipped",
            flush=True,
        )
    pd.DataFrame(provenance).to_csv(os.path.join(a.out, "provenance.csv"), index=False)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (key, r, size, lat) in enumerate(ex.map(_process, jobs, chunksize=1)):
            city = next(c for aoi, c in CITY.items() if f"/{aoi}/" in key)
            rows += [{**x, "city": city} for x in r]
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"{i + 1}/{len(jobs)} images, {len(rows)} tiles, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "tiles.csv"), index=False)
    empty = df["geometry"].eq("MULTILINESTRING EMPTY")
    print(df.assign(empty=empty).groupby("city").agg(tiles=("ID", "size"), empty_share=("empty", "mean")).round(3))
    # Control overlays: per city, the tile with the most road length (reproducible choice).
    for city, g in df[~empty].groupby("city"):
        best = g.loc[g["geometry"].map(lambda w: shapely.from_wkt(w).length).idxmax()]
        save_overlay(a.out, best["ID"], best["geometry"], os.path.join(a.out, "overlays", f"{city}.png"))
        print("overlay", city, best["ID"], flush=True)


if __name__ == "__main__":
    main()
