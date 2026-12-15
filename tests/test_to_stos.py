"""Checks for tools/to_stos.py: schema identical to the published stos labels, and readable the way stos reads it.

Run: python -m pytest -q tests   (or: python tests/test_to_stos.py)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import to_stos  # noqa: E402

# Schema of scrollprize/datasets stos/stos_ink_labels.parquet (read from its footer on 2026-12-15)
PUBLISHED = pa.schema([
    ("scroll", pa.string()), ("scribble_id", pa.string()), ("label", pa.string()), ("grown", pa.bool_()),
    ("parent_id", pa.string()),
    ("points_zyx", pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float32()), 3)))),
])


def export(scroll="PHerc0846A", scribbles=None):
    return {
        "format": "encre3d-scribbles", "format_version": 1, "app_version": "test", "scroll": scroll,
        "volume": "https://example.invalid/vol.zarr", "resolution": 0, "annotator": "test",
        "scribbles": scribbles if scribbles is not None else [
            {"id": "a", "label": "ink", "certain": True, "plane": "xz", "slice": 3300, "created_at": "2026-12-15T10:00:00Z",
             "points_zyx": [[13000, 3300, 3600], [13001.5, 3300, 3601.25], [13003, 3300, 3603]]},
            {"id": "b", "label": "no_ink", "certain": True, "plane": "xz", "slice": 3300, "created_at": "2026-12-15T10:01:00Z",
             "points_zyx": [[13010, 3300, 3620]]},
            {"id": "c", "label": "ink", "certain": False, "plane": "xy", "slice": 13000, "created_at": "2026-12-15T10:02:00Z",
             "points_zyx": [[13000, 3310, 3600], [13000, 3312, 3602]]},
        ],
    }


def run(doc, *extra):
    d = Path(tempfile.mkdtemp())
    (d / "e.json").write_text(json.dumps(doc))
    out = d / "labels.parquet"
    rc = to_stos.main([str(d / "e.json"), "--out", str(out), *extra])
    return rc, out


def test_schema_and_stos_read_path():
    rc, out = run(export())
    assert rc == 0
    assert pq.read_schema(out).equals(PUBLISHED, check_metadata=False)
    table = pq.read_table(out, columns=["points_zyx", "label", "grown", "scribble_id"], filters=[("scroll", "=", "PHerc0846A")])
    # same steps as vesuvius.ink_detection.stos.data.load_labels
    col = table["points_zyx"].combine_chunks()
    counts = np.diff(col.offsets.to_numpy())
    pts = col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3)
    assert counts.tolist() == [3, 1]  # the uncertain scribble is dropped by default
    assert pts.dtype == np.float32 and np.isfinite(pts).all()
    assert table["label"].to_pylist() == ["ink", "no_ink"]
    assert not any(table["grown"].to_pylist())
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest[0]["labels"] == "labels.parquet" and manifest[0]["resolution"] == 0


def test_include_uncertain():
    rc, out = run(export(), "--include-uncertain")
    assert rc == 0 and pq.read_table(out).num_rows == 3


def test_refuses_first_letters_scroll():
    try:
        run(export(scroll="PHerc1203"))
    except SystemExit as e:
        assert "First Letters" in str(e)
    else:
        raise AssertionError("a First Letters scroll was accepted")


def test_refuses_unknown_label():
    doc = export(scribbles=[{"id": "x", "label": "maybe", "certain": True, "points_zyx": [[1, 2, 3]]}])
    try:
        run(doc)
    except SystemExit as e:
        assert "unknown label" in str(e)
    else:
        raise AssertionError("an unknown label was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
