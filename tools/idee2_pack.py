"""Idea 2 (handoff/idee2_liste.md, rules 4 and 5): pack the training data for kaggle/train_idee2.py.

  python idee2_pack.py OUT_DIR PACK_DIR --labels DIR [--cache DIR] [--steps 3000]

Reads OUT_DIR/segments.json and OUT_DIR/export/<roll>/ (tools/idee2_data.py), writes into PACK_DIR:
  bridge_slab.npy, bridge_lab.npy   tiles of the kept cubes sorted by (roll in the order 0139, 0500P2, 0009B, 0814,
                                    0343P, 0172; segment; cube z, y, x; foliation axis; leaf), the order rule 5 shuffles
  witness_img.npy, witness_lab.npy  team surface-volume tile (layers label_z - 8 .. label_z + 8) of the matched witness
  replay_img.npy, replay_lab.npy    replay pool: per segment (manifest order) 16 tiles of 256 px aligned on the
                                    128-px chunk grid with >= 10 % supervised pixels on layer label_z, drawn by one
                                    numpy.random.default_rng(0) in manifest order; layers label_z - 10 .. label_z + 10
  plan.npz                          bridge order: tile list permuted by default_rng(42), reshuffled with the same
                                    generator at each end of list, 4 per step; replay: default_rng(43), per slot roll
                                    uniform among the 6, segment uniform in the roll, pool tile uniform in the segment,
                                    jitter uniform in -2..2; augmentations default_rng(44): quarter turns uniform 0..3,
                                    flip with probability 0.5, gain U(0.9, 1.1), shift U(-0.1, 0.1)
  tiles.json, replay.json           where every tile comes from (cube, leaf, canvas box); manifest.json (sha256)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from idee2_data import ROLLS, SurfVol, label_layers  # noqa: E402

ORDER = list(ROLLS)
POOL_PER_SEG, MIN_SUP_FRAC, T = 16, 0.10, 256


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build_replay(segs, pack, a):
    rng = np.random.default_rng(0)
    pool = []
    for si, s in enumerate(segs):
        ink, sup = label_layers(s, a.labels)
        lz = s["label_z"]
        S = np.asarray(sup[lz]) > 0
        H, W = S.shape
        cand = []
        for cy in range(0, (H - T) // 128 + 1):
            for cx in range(0, (W - T) // 128 + 1):
                if S[cy * 128:cy * 128 + T, cx * 128:cx * 128 + T].mean() >= MIN_SUP_FRAC:
                    cand.append((cy * 128, cx * 128))
        pick = rng.permutation(len(cand))[:POOL_PER_SEG]
        for p in pick:
            pool.append({"seg": si, "segment": s["segment"], "roll": s["roll"], "rc": list(cand[p])})
        print(s["roll"], s["segment"], len(cand), "aligned tiles,", len(pick), "kept", flush=True)
    M = len(pool)
    ri = np.lib.format.open_memmap(pack / "replay_img.npy", "w+", np.uint8, (M, 21, T, T))
    rl = np.full((M, T, T), 255, np.uint8)
    for i, p in enumerate(pool):
        s = segs[p["seg"]]
        lz = s["label_z"]
        r0, c0 = p["rc"]
        ri[i] = SurfVol(s["surface_volume"], Path(a.cache) / "surfvol").read(list(range(lz - 10, lz + 11)), r0,
                                                                             r0 + T, c0, c0 + T)
        ink, sup = label_layers(s, a.labels)
        S = np.asarray(sup[lz, r0:r0 + T, c0:c0 + T]) > 0
        I = np.asarray(ink[lz, r0:r0 + T, c0:c0 + T]) > 0
        rl[i] = np.where(S & I, 1, np.where(S, 0, 255))
    ri.flush(); del ri
    np.save(pack / "replay_lab.npy", rl)

    (pack / "replay.json").write_text(json.dumps(pool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pack")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cache", default="idee2_cache")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--replay-only", action="store_true")
    a = ap.parse_args()
    out, pack = Path(a.out), Path(a.pack)
    pack.mkdir(parents=True, exist_ok=True)
    segs = json.load(open(out / "segments.json"))
    if a.replay_only:
        build_replay(segs, pack, a)
        return
    seg_by_name = {s["segment"]: i for i, s in enumerate(segs)}

    # 1. bridge tiles and witness labels (streamed cube by cube; rule 5 order: (roll, segment, cube, axis, leaf))
    tiles = []
    for roll in ORDER:
        f = out / "export" / roll / "walk.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in open(f)]
        for r in [r for r in recs if r.get("kept") and r.get("file")]:
            for t, m in enumerate(r["tiles"]):
                tiles.append({"roll": roll, "walk_i": r["i"], "cube": r["cube"], "segment_of_cube": r["segment"],
                              "file": r["file"], "t": t, **m})
    tiles.sort(key=lambda m: (ORDER.index(m["roll"]), m["segment_of_cube"], *m["cube"], m["axis"], m["k"]))
    N = len(tiles)
    assert N > 0
    bs = np.lib.format.open_memmap(pack / "bridge_slab.npy", "w+", np.float16, (N, 17, T, T))
    bl = np.full((N, T, T), 255, np.uint8)
    wlb = np.full((N, T, T), 255, np.uint8)
    cur, z = None, None
    for i, m in enumerate(tiles):
        if m["file"] != cur:   # load each cube's arrays once (an NpzFile decompresses on every access)
            cur = m["file"]
            with np.load(out / "export" / m["roll"] / cur) as f:
                z = {k: f[k] for k in ("slab", "lab", "wlab")}
        bs[i] = z["slab"][m["t"]]
        bl[i] = z["lab"][m["t"]]
        wlb[i] = z["wlab"][m["t"]]
    bs.flush(); del bs
    np.save(pack / "bridge_lab.npy", bl)
    np.save(pack / "witness_lab.npy", wlb)

    # 2. witness images
    wi = np.lib.format.open_memmap(pack / "witness_img.npy", "w+", np.uint8, (N, 17, T, T))
    for i, m in enumerate(tiles):
        s = segs[seg_by_name[m["w_segment"]]]
        lz = s["label_z"]
        sv = SurfVol(s["surface_volume"], Path(a.cache) / "surfvol")
        r0, c0 = m["w_rc"]
        wi[i] = sv.read(list(range(lz - 8, lz + 9)), r0, r0 + T, c0, c0 + T)
    wi.flush(); del wi

    # 3. replay pool (skipped if already built by --replay-only)
    if not ((pack / "replay.json").exists() and (pack / "replay_lab.npy").exists()):
        build_replay(segs, pack, a)
    pool = json.load(open(pack / "replay.json"))
    M = len(pool)

    # 4. batch plan
    S_ = a.steps
    g42 = np.random.default_rng(42)
    order = []
    while len(order) < 4 * S_:
        order += list(g42.permutation(N))
    bridge = np.asarray(order[:4 * S_], np.int32).reshape(S_, 4)
    g43 = np.random.default_rng(43)
    by_roll = {r: sorted({p["seg"] for p in pool if p["roll"] == r}) for r in ORDER}
    by_seg = {}
    for i, p in enumerate(pool):
        by_seg.setdefault(p["seg"], []).append(i)
    rolls = [r for r in ORDER if by_roll.get(r)]
    replay = np.zeros((S_, 4), np.int32)
    jitter = np.zeros((S_, 4), np.int8)
    for s_ in range(S_):
        for j in range(4):
            r = rolls[g43.integers(len(rolls))]
            sg = by_roll[r][g43.integers(len(by_roll[r]))]
            replay[s_, j] = by_seg[sg][g43.integers(len(by_seg[sg]))]
            jitter[s_, j] = g43.integers(-2, 3)
    g44 = np.random.default_rng(44)
    np.savez(pack / "plan.npz", bridge=bridge, replay=replay, jitter=jitter,
             rot=g44.integers(0, 4, (S_, 8)).astype(np.int8), flip=(g44.random((S_, 8)) < 0.5).astype(np.int8),
             gain=g44.uniform(0.9, 1.1, (S_, 8)).astype(np.float32),
             shift=g44.uniform(-0.1, 0.1, (S_, 8)).astype(np.float32))
    (pack / "tiles.json").write_text(json.dumps(tiles))
    files = ["bridge_slab.npy", "bridge_lab.npy", "witness_img.npy", "witness_lab.npy", "replay_img.npy",
             "replay_lab.npy", "plan.npz", "tiles.json", "replay.json"]
    man = {"files": {f: sha256(pack / f) for f in files}, "n_bridge": N, "n_replay": M, "steps": S_,
           "bridge_lab": int((np.load(pack / "bridge_lab.npy") < 2).sum()),
           "bridge_ink": int((np.load(pack / "bridge_lab.npy") == 1).sum()),
           "witness_lab": int((np.load(pack / "witness_lab.npy") < 2).sum()),
           "witness_ink": int((np.load(pack / "witness_lab.npy") == 1).sum())}
    (pack / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
