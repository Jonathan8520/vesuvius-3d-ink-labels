"""Replay labels for fine-tuning at ~9 um: compact regions of the upstream stos human 3D scribbles, at level 2.

usage: python make_replay.py STOS_INK_LABELS.parquet STOS_MANIFEST.json OUT_DIR [--budget SCROLL=CHUNKS:CLUSTERS ...]
           [--seed 0]

The upstream labels (Hugging Face bucket scrollprize/datasets, folder stos, files pinned by sha256 below) are
level-0 coordinates of ~2.4 um scans. Level 2 of those scans is ~9.6 um, close to the 9.36 um scans the 9 um
model reads, so the labels are moved to level 2 with p2 = (p0 - 1.5) / 4: a level-2 voxel j is the mean of
level-0 voxels 4j .. 4j+3 (the convention Lift9's Tier-1 replay uses and checked against the voxel data).

stos training reads every chunk within ~321 voxels of a label point, so the full label set would need far too
many chunks. For each scroll, CLUSTERS seeds are drawn among the level-2 chunks that hold human ink strokes
(weighted by ink points), then each cluster grows by the neighbouring labelled chunk that brings the most label
points per newly needed chunk, until the scroll's chunk budget is spent. Labels are cut to the chosen chunks:
human polylines are split where they leave a chosen chunk, grown point sets are kept point by point. Points are
de-duplicated per row on the level-2 voxel grid (centroid of the members, polyline order kept), and level-2
voxels that grown rows label both ink and non-ink are dropped.

Only scrolls outside the Grand Prize 2027 list are used (none of the upstream training scrolls is in it), and
PHerc0814 is left out like in Lift9 (its validation scroll).
"""
import argparse
import hashlib
import json
import math
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PINNED = {
    "stos_ink_labels.parquet": "cca25004a999cf847677d3979f6c4ab192ee7705f20236da3703e9bdae3151b8",
    "manifest.json": "a2814352549a82e978d32ca9bc60a49febf8dc46255239007985b62ba5371f42",
}
GP2027 = {"PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800",
          "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545"}
DEFAULT_BUDGET = {"PHerc1667": (2400, 4), "PHerc0139": (2400, 4), "PHercParis4": (1000, 2),
                  "PHerc0009B": (500, 1), "PHerc0500P2": (500, 1)}
CHUNK = 128
REACH = 3  # chunks: ceil-ish of stos's 321-voxel preload margin at view side 128 (321 / 128 -> 3 on each side)
NEG = {"no_ink", "verso", "verso_fibre", "air"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def choose_sites(cell_C3, ink_C, mass_C, grid_3, budget, clusters, rng):
    """Pick labelled level-2 chunks (sites); the cost of a set of sites is the chunks within REACH of them."""
    need = np.zeros(grid_3 + 2 * REACH, dtype=bool)  # padded so slices never clip
    chosen = np.zeros(len(cell_C3), dtype=bool)
    span = 2 * REACH + 1

    def added(i):
        z, y, x = cell_C3[i]
        return span ** 3 - int(need[z:z + span, y:y + span, x:x + span].sum())

    def take(i):
        z, y, x = cell_C3[i]
        need[z:z + span, y:y + span, x:x + span] = True
        chosen[i] = True

    per = budget / clusters
    for k in range(clusters):
        pool = np.flatnonzero(~chosen & (ink_C > 0))
        if len(pool) == 0:
            break
        if chosen.any():  # keep clusters apart: at least 2 * REACH + 2 chunks from earlier sites
            d = np.abs(cell_C3[pool][:, None, :] - cell_C3[chosen][None, :, :]).max(-1).min(1)
            far = pool[d > 2 * REACH + 1]
            pool = far if len(far) else pool
        p = ink_C[pool].astype(np.float64)
        seed = int(rng.choice(pool, p=p / p.sum()))
        if int(need.sum()) + added(seed) > budget * 1.02:
            break
        take(seed)
        members = [seed]
        while True:
            cur = cell_C3[members]
            near = np.flatnonzero(~chosen)
            if len(near) == 0:
                break
            d = np.abs(cell_C3[near][:, None, :] - cur[None, :, :]).max(-1).min(1)
            near = near[d <= REACH]
            if len(near) == 0:
                break
            cost = np.array([added(i) for i in near], dtype=np.float64)
            gain = mass_C[near] / np.maximum(cost, 1.0)
            best = near[int(np.argmax(gain))]
            c = added(best)
            if int(need.sum()) + c > budget or (int(need.sum()) > per * (k + 1) and k + 1 < clusters):
                break
            take(best)
            members.append(best)
    return chosen, int(need.sum())


def dedup_polyline(p):
    """Consecutive points in the same level-2 voxel collapse to their centroid (order kept)."""
    key = np.round(p).astype(np.int64)
    new = np.r_[True, (key[1:] != key[:-1]).any(1)]
    grp = np.cumsum(new) - 1
    n = grp[-1] + 1
    out = np.zeros((n, 3), np.float64)
    np.add.at(out, grp, p)
    return (out / np.bincount(grp, minlength=n)[:, None]).astype(np.float32)


def dedup_set(p):
    key = np.round(p).astype(np.int64)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros((len(u), 3), np.float64)
    np.add.at(out, inv, p)
    return (out / np.bincount(inv, minlength=len(u))[:, None]).astype(np.float32)


def point_keys(P, a, b):
    c = np.floor(P[a:b] / CHUNK).astype(np.int64)
    return (c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]


def build_scroll(t, scroll, budget, clusters, rng, grid_3, step=8_000_000):
    pts = t.column("points_zyx").combine_chunks()
    off = pts.offsets.to_numpy().astype(np.int64)
    P = pts.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float32)
    del pts
    P -= 1.5
    P /= 4.0
    labels = np.array(t.column("label").to_pylist())
    grown = t.column("grown").to_numpy(zero_copy_only=False).astype(bool)
    counts = np.diff(off)
    row_of = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    human_row = ~grown
    ink_row = labels == "ink"
    acc = {}
    for a in range(0, len(P), step):  # per-chunk point counts, in slices to bound memory
        k = point_keys(P, a, a + step)
        r = row_of[a:a + step]
        u, i = np.unique(k, return_inverse=True)
        i = i.ravel()
        h = np.bincount(i, weights=human_row[r], minlength=len(u))
        hi = np.bincount(i, weights=human_row[r] & ink_row[r], minlength=len(u))
        n = np.bincount(i, minlength=len(u))
        for kk, a1, a2, a3 in zip(u.tolist(), hi.tolist(), h.tolist(), n.tolist()):
            v = acc.setdefault(kk, [0.0, 0.0, 0.0])
            v[0] += a1
            v[1] += a2
            v[2] += a3 - a2
    ukey = np.array(sorted(acc), dtype=np.int64)
    V = np.array([acc[k] for k in ukey.tolist()])
    cell_C3 = np.stack([ukey // (4096 * 4096), (ukey // 4096) % 4096, ukey % 4096], 1)
    ink_C, hum_C, grw_C = V[:, 0], V[:, 1], V[:, 2]
    mass_C = 2.0 * ink_C + hum_C + 0.05 * grw_C
    chosen, need = choose_sites(cell_C3, ink_C, mass_C, grid_3, budget, clusters, rng)
    chosen_keys = ukey[chosen]
    keep_pt = np.zeros(len(P), dtype=bool)
    for a in range(0, len(P), step):
        keep_pt[a:a + step] = np.isin(point_keys(P, a, a + step), chosen_keys)
    cols = {k: [] for k in ("scroll", "scribble_id", "label", "grown", "parent_id", "points_zyx")}
    sids = t.column("scribble_id").to_pylist()
    parents = t.column("parent_id").to_pylist()
    for r in np.unique(row_of[keep_pt]):
        a, b = off[r], off[r + 1]
        m = keep_pt[a:b]
        p = P[a:b]
        if grown[r]:
            runs = [dedup_set(p[m])] if m.any() else []
        else:
            edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
            runs = [dedup_polyline(p[s:e]) for s, e in zip(edges[::2], edges[1::2])]
            runs = [q for q in runs if len(q) >= 2]
        for q in runs:
            cols["scroll"].append(scroll)
            cols["scribble_id"].append(sids[r])
            cols["label"].append(str(labels[r]))
            cols["grown"].append(bool(grown[r]))
            cols["parent_id"].append(parents[r])
            cols["points_zyx"].append(q)
    # grown voxels labelled both ink and non-ink are dropped
    g_rows = [i for i, g in enumerate(cols["grown"]) if g]
    if g_rows:
        vk, vlab, vrow = [], [], []
        for i in g_rows:
            k = np.round(cols["points_zyx"][i]).astype(np.int64)
            vk.append((k[:, 0] * 65536 + k[:, 1]) * 65536 + k[:, 2])
            vlab.append(np.full(len(k), cols["label"][i] == "ink"))
        allk, alli = np.concatenate(vk), np.concatenate(vlab)
        uk, ui = np.unique(allk, return_inverse=True)
        ui = ui.ravel()
        has_ink = np.bincount(ui, weights=alli, minlength=len(uk)) > 0
        has_neg = np.bincount(ui, weights=~alli, minlength=len(uk)) > 0
        bad = set(uk[has_ink & has_neg].tolist())
        dropped = 0
        if bad:
            for i, k in zip(g_rows, vk):
                m = ~np.isin(k, list(bad))
                dropped += int((~m).sum())
                cols["points_zyx"][i] = cols["points_zyx"][i][m]
        keep_rows = [i for i in range(len(cols["label"])) if len(cols["points_zyx"][i]) > 0]
        cols = {k: [v[i] for i in keep_rows] for k, v in cols.items()}
    else:
        dropped = 0
    stats = {
        "sites": int(chosen.sum()), "chunks_needed": need, "rows": len(cols["label"]),
        "points": int(sum(len(q) for q in cols["points_zyx"])),
        "human_rows": {lab: sum(1 for l, g in zip(cols["label"], cols["grown"]) if l == lab and not g)
                       for lab in sorted(set(cols["label"]))},
        "grown_rows": sum(cols["grown"]), "contested_grown_points_dropped": dropped,
        "site_chunks": cell_C3[chosen].tolist(),
    }
    return cols, stats


def points_array(rows, typ):
    offsets = np.r_[0, np.cumsum([len(q) for q in rows])].astype(np.int32)
    flat = np.concatenate(rows).astype(np.float32).ravel() if rows else np.zeros(0, np.float32)
    inner = pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.float32()), 3)
    arr = pa.ListArray.from_arrays(pa.array(offsets), inner)
    return arr.cast(typ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--budget", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None, help="build these scrolls only (for tests)")
    a = ap.parse_args()
    for path in (a.labels, a.manifest):
        h = sha256(path)
        if h != PINNED[os.path.basename(path)]:
            raise SystemExit(f"{path}: sha256 {h} is not the pinned upstream file")
    budget = dict(DEFAULT_BUDGET)
    for item in a.budget:
        name, v = item.split("=")
        c, k = v.split(":")
        budget[name] = (int(c), int(k))
    if a.only:
        budget = {k: v for k, v in budget.items() if k in a.only}
    man = {e["scroll"]: e for e in json.load(open(a.manifest))}
    os.makedirs(a.out, exist_ok=True)
    schema = pq.read_schema(a.labels)
    out_manifest, report = [], {"source": {k: PINNED[k] for k in PINNED}, "seed": a.seed, "scrolls": {}}
    total_w = sum(man[s]["weight"] for s in budget)
    for scroll, (chunks, clusters) in budget.items():
        assert scroll not in GP2027, scroll
        rng = np.random.default_rng([a.seed, int(hashlib.sha256(scroll.encode()).hexdigest()[:8], 16)])
        vol = man[scroll]["volume"]
        import urllib.request
        z = json.load(urllib.request.urlopen(f"{vol}/2/.zarray", timeout=60))
        assert z["compressor"] is None and z["chunks"] == [CHUNK] * 3, z
        grid_3 = np.array([math.ceil(s / CHUNK) for s in z["shape"]])
        t = pq.read_table(a.labels, filters=[("scroll", "=", scroll)])
        cols, stats = build_scroll(t, scroll, chunks, clusters, rng, grid_3)
        del t
        name = f"replay_{scroll}_L2.parquet"
        arrays = [pa.array(cols[f.name], type=f.type) if f.name != "points_zyx"
                  else points_array(cols["points_zyx"], f.type) for f in schema]
        pq.write_table(pa.Table.from_arrays(arrays, schema=schema), os.path.join(a.out, name), compression="zstd")
        stats["file_sha256"] = sha256(os.path.join(a.out, name))
        report["scrolls"][scroll] = stats
        out_manifest.append({"name": f"replay_{scroll}", "scroll": scroll, "volume": vol, "labels": name,
                             "resolution": 2, "weight": round(man[scroll]["weight"] / total_w, 4)})
        print(scroll, {k: v for k, v in stats.items() if k != "site_chunks"}, flush=True)
    json.dump(out_manifest, open(os.path.join(a.out, "replay_manifest.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(a.out, "replay_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
