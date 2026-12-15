import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString

from conftest import TEST_CSV, require
from roadseg.submission import check_submission, write_submission


def _write(tmp_path, text):
    p = tmp_path / "s.csv"
    p.write_text(text)
    return str(p)


def test_round_trip_full_test_ids(tmp_path):
    ids = pd.read_csv(require(TEST_CSV))["ID"].tolist()
    geoms = [
        MultiLineString() if i % 3 else MultiLineString([LineString([(0, 1.23456), (256, 200)])])
        for i in range(len(ids))
    ]
    out = tmp_path / "sub.csv"
    write_submission(str(out), ids, geoms, expected_ids=ids)
    df = pd.read_csv(out, keep_default_na=False)
    assert list(df.columns) == ["ID", "geometry", "metres_per_pixel"]
    assert len(df) == 4548 and (df["metres_per_pixel"] == "").all()
    assert (df["geometry"] == "MULTILINESTRING EMPTY").sum() == sum(1 for i in range(len(ids)) if i % 3)


def test_sample_submission_is_valid():
    sample = TEST_CSV.replace("Test.csv", "SampleSubmission.csv")
    assert check_submission(require(sample), pd.read_csv(TEST_CSV)["ID"]) == []


@pytest.mark.parametrize(
    "body, msg",
    [
        ("ID,geometry\nID_1,MULTILINESTRING EMPTY\n", "header"),
        ("ID,geometry,metres_per_pixel\nID_1,MULTILINESTRING EMPTY,0.2953\n", "blank"),
        ('ID,geometry,metres_per_pixel\nID_1,"LINESTRING (0 0, 1 1)",\n', "expected MultiLineString"),
        ('ID,geometry,metres_per_pixel\nID_1,"MULTILINESTRING ((0 0, 300 1))",\n', "outside"),
        ("ID,geometry,metres_per_pixel\nID_1,MULTILINESTRING ((0 0 1,\n", "unparsable"),
        ("ID,geometry,metres_per_pixel\nID_1,MULTILINESTRING EMPTY,\nID_1,MULTILINESTRING EMPTY,\n", "duplicate"),
    ],
)
def test_bad_submissions_are_rejected(tmp_path, body, msg):
    errors = check_submission(_write(tmp_path, body))
    assert errors and any(msg in e for e in errors), errors


def test_missing_ids_are_reported(tmp_path):
    p = _write(tmp_path, "ID,geometry,metres_per_pixel\nID_1,MULTILINESTRING EMPTY,\n")
    assert any("missing" in e for e in check_submission(p, ["ID_1", "ID_2"]))
