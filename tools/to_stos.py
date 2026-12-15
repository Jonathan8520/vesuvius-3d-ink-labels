#!/usr/bin/env python3
"""Convert scribble exports from the 3D ink tracing page (index.html) into the stos Parquet label format.

stos (ScrollPrize/villa, vesuvius/src/vesuvius/ink_detection/stos) reads one row per scribble:
    scroll: string, scribble_id: string, label: string, grown: bool, parent_id: string,
    points_zyx: list<fixed_size_list<float32>[3]>   (level-0 voxel indices, voxel centre = integer)
This script writes exactly that schema (same field names and types as scrollprize/datasets stos/stos_ink_labels.parquet),
plus a stos training manifest and a provenance JSON next to the Parquet file.

Usage:
    python tools/to_stos.py export1.json [export2.json ...] --out labels/PHerc0846A_scribbles.parquet
    python tools/to_stos.py exports/*.json --out out.parquet --include-uncertain --check-volume

Rules enforced (fail closed):
  * no scroll that is eligible for the First Letters prize or listed for the 2027 Grand Prize (prizeEligibility.json,
    ScrollPrize/villa, read 2026-12-15; pass --eligibility to use a newer copy);
  * every point lies inside the volume (with --check-volume, which reads the level-0 .zarray over HTTPS);
  * every scribble has a known label and finite coordinates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

FORMAT = "encre3d-scribbles"
LABELS = {"ink", "no_ink", "verso", "verso_fibre", "air"}
# prizeEligibility.json, keys "first-letters-2027" and "grand-prize-2027" (ScrollPrize/villa, read 2026-12-15)
BLOCKED_DEFAULT = {
    "PHerc0125", "PHerc0175A", "PHerc0175B", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358",
    "PHerc0483A", "PHerc0483B", "PHerc0490A", "PHerc0490B", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
    "PHerc1218", "PHerc1447", "PHerc1545",
}
POINT_TYPE = pa.list_(pa.field("element", pa.float32()), 3)
SCHEMA = pa.schema([
    pa.field("scroll", pa.string()),
    pa.field("scribble_id", pa.string()),
    pa.field("label", pa.string()),
    pa.field("grown", pa.bool_()),
    pa.field("parent_id", pa.string()),
    pa.field("points_zyx", pa.list_(pa.field("element", POINT_TYPE))),
])


def blocked_scrolls(path: str | None) -> set[str]:
    if not path:
        return set(BLOCKED_DEFAULT)
    data = json.loads(Path(path).read_text())
    out = set()
    for key in ("first-letters-2027", "grand-prize-2027"):
        out |= {entry["scroll"] for entry in data.get(key, [])}
    if not out:
        raise SystemExit(f"{path}: no first-letters-2027 / grand-prize-2027 entries found")
    return out


def volume_shape(volume_url: str) -> list[int]:
    import urllib.request

    with urllib.request.urlopen(volume_url.rstrip("/") + "/0/.zarray", timeout=60) as r:
        return json.loads(r.read())["shape"]


def load_exports(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    docs, rows = [], {}
    for path in paths:
        raw = path.read_bytes()
        doc = json.loads(raw)
        if doc.get("format") != FORMAT:
            raise SystemExit(f"{path}: not an {FORMAT} export (format={doc.get('format')!r})")
        if doc.get("resolution", 0) != 0:
            raise SystemExit(f"{path}: only level-0 coordinates are supported")
        docs.append({"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "scroll": doc["scroll"],
                     "volume": doc["volume"], "annotator": doc.get("annotator"), "exported_at": doc.get("exported_at"),
                     "active_seconds": doc.get("active_seconds"), "app_version": doc.get("app_version"),
                     "scribbles": len(doc.get("scribbles", []))})
        for s in doc.get("scribbles", []):
            rows[s["id"]] = {**s, "scroll": doc["scroll"], "volume": doc["volume"]}  # later files win on the same id
    return docs, list(rows.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", nargs="+", type=Path, help="JSON files exported by the tracing page")
    ap.add_argument("--out", required=True, type=Path, help="output Parquet file")
    ap.add_argument("--include-uncertain", action="store_true", help="also keep scribbles marked 'Incertain'")
    ap.add_argument("--check-volume", action="store_true", help="read the volume shape over HTTPS and check every point")
    ap.add_argument("--eligibility", help="local copy of prizeEligibility.json (default: list embedded in this script)")
    ap.add_argument("--weight", type=float, default=1.0, help="scroll weight written to the stos manifest")
    args = ap.parse_args(argv)

    docs, scribbles = load_exports(args.exports)
    scrolls = {d["scroll"] for d in docs}
    volumes = {d["volume"] for d in docs}
    if len(scrolls) != 1 or len(volumes) != 1:
        raise SystemExit(f"one scroll and one volume per output file, got {sorted(scrolls)} / {sorted(volumes)}")
    scroll, volume = scrolls.pop(), volumes.pop()
    if scroll in blocked_scrolls(args.eligibility):
        raise SystemExit(f"{scroll} is First Letters eligible or a 2027 Grand Prize scroll: refusing to write labels")

    shape = volume_shape(volume) if args.check_volume else None
    kept, dropped_uncertain = [], 0
    for s in scribbles:
        if s["label"] not in LABELS:
            raise SystemExit(f"scribble {s['id']}: unknown label {s['label']!r}")
        if not s.get("certain", True) and not args.include_uncertain:
            dropped_uncertain += 1
            continue
        pts = s["points_zyx"]
        if not pts or any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p) for p in pts):
            raise SystemExit(f"scribble {s['id']}: points_zyx must be non-empty [z, y, x] triples")
        if shape is not None:
            for p in pts:
                if not all(-0.5 <= float(v) <= n - 0.5 for v, n in zip(p, shape)):
                    raise SystemExit(f"scribble {s['id']}: point {p} outside the volume {shape}")
        kept.append(s)
    if not kept:
        raise SystemExit("no scribble to write")
    if not any(s["label"] == "ink" for s in kept) or not any(s["label"] != "ink" for s in kept):
        print("warning: stos training needs both ink and non-ink scribbles", file=sys.stderr)

    kept.sort(key=lambda s: (s.get("created_at") or "", s["id"]))
    table = pa.table({
        "scroll": pa.array([scroll] * len(kept), pa.string()),
        "scribble_id": pa.array([f"scribble:{s['id']}" for s in kept], pa.string()),
        "label": pa.array([s["label"] for s in kept], pa.string()),
        "grown": pa.array([False] * len(kept), pa.bool_()),
        "parent_id": pa.array([None] * len(kept), pa.string()),
        "points_zyx": pa.array([[[float(v) for v in p] for p in s["points_zyx"]] for s in kept], SCHEMA.field("points_zyx").type),
    }, schema=SCHEMA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out)

    n_points = sum(len(s["points_zyx"]) for s in kept)
    counts = {lab: sum(1 for s in kept if s["label"] == lab) for lab in sorted({s["label"] for s in kept})}
    manifest = [{"name": scroll, "scroll": scroll, "volume": volume, "labels": args.out.name, "resolution": 0, "weight": args.weight}]
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    prov = {
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": "vesuvius-3d-ink-labels/tools/to_stos.py",
        "scroll": scroll, "volume": volume, "rows": len(kept), "points": n_points, "labels": counts,
        "uncertain_dropped": dropped_uncertain, "include_uncertain": args.include_uncertain,
        "volume_checked": shape is not None, "volume_shape_zyx": shape,
        "parquet_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), "inputs": docs,
    }
    args.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"{args.out}: {len(kept)} scribbles ({counts}), {n_points} points; {dropped_uncertain} uncertain dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
