"""Round trip: true labels -> 5 px band mask -> vectoriser. Must not shift lines (D5: |s| < 0.05 px)."""

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString

from conftest import TRAIN_CSV, require
from roadseg.config import city_of
from roadseg.geometry import band_mask, parse_wkt
from roadseg.metric import ShiftAccumulator, buffered_f1
from roadseg.vectorize import to_wkt, vectorize

MAX_SHIFT_PX = 0.05
N_FREETOWN = 1500  # plus every Nairobi and Stellenbosch tile


def round_trip(rows):
    acc, preds, truths, mpps = ShiftAccumulator(), [], [], []
    for wkt, mpp in rows:
        gt = parse_wkt(wkt)
        pr = vectorize(band_mask(gt, 5.0))
        acc.add(gt, pr, 1.0 / mpp)
        preds.append(pr), truths.append(gt), mpps.append(mpp)
    return acc.solve(), buffered_f1(preds, truths, mpps)


@pytest.fixture(scope="module")
def train_rows():
    df = pd.read_csv(require(TRAIN_CSV), dtype={"metres_per_pixel": str})
    df = df[df["geometry"] != "MULTILINESTRING EMPTY"].copy()
    df["city"] = df["metres_per_pixel"].map(city_of)
    ft = df[df["city"] == "Freetown"].sample(N_FREETOWN, random_state=0)
    df = pd.concat([ft, df[df["city"] != "Freetown"]])
    return df


def test_round_trip_shift_on_train_labels(train_rows):
    rows = list(zip(train_rows["geometry"], train_rows["metres_per_pixel"].astype(float)))
    shift, counts = round_trip(rows)
    print(
        f"\nround trip on {len(rows)} non-empty train tiles: shift sx={shift[0]:+.4f} sy={shift[1]:+.4f} px, "
        f"buffered F1={counts.f1:.4f} (P={counts.precision:.4f}, R={counts.recall:.4f})"
    )
    assert np.all(np.abs(shift) < MAX_SHIFT_PX), shift
    assert counts.f1 > 0.995


@pytest.mark.parametrize("city", ["Freetown", "Nairobi", "Stellenbosch"])
def test_round_trip_shift_per_city(train_rows, city):
    sel = train_rows[train_rows["city"] == city]
    shift, counts = round_trip(zip(sel["geometry"], sel["metres_per_pixel"].astype(float)))
    print(f"\n{city:12s} n={len(sel):5d} sx={shift[0]:+.4f} sy={shift[1]:+.4f} F1={counts.f1:.4f}")
    assert np.all(np.abs(shift) < MAX_SHIFT_PX), shift


def test_round_trip_keeps_graph_connected(train_rows):
    """Refinement must not split traces at junctions (it did once: approx APLS 0.78 instead of 0.98)."""
    from roadseg.metric import apls_tile, mean_defined, topo_tile

    sel = train_rows.sample(300, random_state=1)
    apls, topo = [], []
    for wkt, mpp in zip(sel["geometry"], sel["metres_per_pixel"].astype(float)):
        gt = parse_wkt(wkt)
        pr = vectorize(band_mask(gt, 5.0))
        apls.append(apls_tile(pr, gt, mpp))
        topo.append(topo_tile(pr, gt, mpp))
    a, t = mean_defined(apls), mean_defined(topo)
    print(f"\nround trip approx APLS={a:.4f} TOPO={t:.4f} on {len(sel)} tiles")
    assert a > 0.95 and t > 0.93


def test_round_trip_synthetic_lines():
    """Random straight lines with sub-pixel offsets and all orientations."""
    rng = np.random.default_rng(0)
    acc = ShiftAccumulator()
    for _ in range(300):
        c = rng.uniform(60, 196, 2)
        a = rng.uniform(0, np.pi)
        d = np.array([np.cos(a), np.sin(a)]) * rng.uniform(40, 60)
        gt = MultiLineString([LineString([c - d, c + d])])
        acc.add(gt, vectorize(band_mask(gt, 5.0)), 1 / 0.2953)
    shift = acc.solve()
    assert np.all(np.abs(shift) < MAX_SHIFT_PX), shift


def test_starter_vectoriser_without_refinement_is_biased():
    """Documents why refinement exists: plain Zhang–Suen leaves a ~0.2 px bias (E01 found -0.13)."""
    rng = np.random.default_rng(1)
    acc = ShiftAccumulator()
    for _ in range(200):
        c = rng.uniform(60, 196, 2)
        a = rng.uniform(0, np.pi)
        d = np.array([np.cos(a), np.sin(a)]) * 50
        gt = MultiLineString([LineString([c - d, c + d])])
        acc.add(gt, vectorize(band_mask(gt, 5.0), refine=False), 1 / 0.2953)
    assert np.max(np.abs(acc.solve())) > MAX_SHIFT_PX


def test_empty_and_tiny_masks():
    assert vectorize(np.zeros((256, 256), np.uint8)).is_empty
    m = np.zeros((256, 256), np.uint8)
    m[100:103, 100:103] = 1  # blob below MIN_COMPONENT_PIXELS after thinning
    assert vectorize(m).is_empty


def test_coordinates_stay_inside_tile():
    gt = parse_wkt("MULTILINESTRING ((0 0.3, 256 0.3), (255.8 0, 255.8 256))")
    pr = vectorize(band_mask(gt, 5.0))
    xmin, ymin, xmax, ymax = pr.bounds
    assert xmin >= 0 and ymin >= 0 and xmax <= 256 and ymax <= 256


def test_to_wkt():
    assert to_wkt(MultiLineString()) == "MULTILINESTRING EMPTY"
    w = to_wkt(LineString([(1.23456, 2), (3, 4)]))
    assert w.startswith("MULTILINESTRING") and "1.235" in w
    assert shapely.from_wkt(w).geom_type == "MultiLineString"
