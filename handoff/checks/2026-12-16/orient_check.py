"""For team segments: which way do the team's surface-volume layers run along our mesh normal (cross(d/drow, d/dcol)),
and does our normal point away from the scroll axis (volume centre in y, x)? CT only, no model output."""
import sys, json, os, re, subprocess, urllib.request, numpy as np, tifffile
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
S = "/tmp/claude-0/s/464152736277/scratchpad"
inv = {}
for f in ("inventory.json", "inventory2.json", "inventory3.json"):
    inv.update(json.load(open(f"{S}/web/{f}")))
def ls(prefix):
    x = urllib.request.urlopen(B + "?list-type=2&delimiter=/&prefix=" + prefix).read().decode()
    return re.findall(r"<Prefix>([^<]*)</Prefix>", x)
def load(z):
    m = json.load(open(f"{z}/0/.zarray")); Sd, h, w = m["shape"]; a = np.zeros((Sd, h, w), np.uint8)
    for i in range(h // 128):
        for j in range(w // 128):
            a[:, i*128:(i+1)*128, j*128:(j+1)*128] = np.fromfile(f"{z}/0/0/{i}/{j}", np.uint8).reshape(Sd, 128, 128)
    return a
for scroll, seg in [a.split(":") for a in sys.argv[1:]]:
    sp = f"{scroll}/segments/{seg}/"
    v = inv[scroll][sp]
    mesh = [m for m in v["mesh"] if re.search(r"(8\.64|9\.36\d?)um", m)][0]
    volid = re.search(r"-on-(\d+)-", mesh).group(1)
    svs = [p for p in ls(sp + "surface-volumes/") if re.search(r"(8\.64|9\.36\d?)um", p) and volid in p and "-t2" not in p]
    vols = [p for p in ls(f"{scroll}/volumes/") if p.split("/")[-2].startswith(volid) and p.endswith("masked.zarr/")]
    d = f"{S}/orient/{scroll}_{seg[:14]}"; os.makedirs(d + "/mesh", exist_ok=True)
    for n in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not os.path.exists(f"{d}/mesh/{n}"):
            open(f"{d}/mesh/{n}", "wb").write(urllib.request.urlopen(B + sp + "mesh/" + mesh + "/" + n).read())
    X = tifffile.imread(f"{d}/mesh/x.tif"); sc = json.load(open(f"{d}/mesh/meta.json"))["scale"][0]
    ok = X != -1
    # window of 640 x 640 render px around the valid pixel closest to the valid centroid, on the 128 grid
    rr, cc = np.nonzero(ok); i = np.argmin((rr - rr.mean())**2 + (cc - cc.mean())**2)
    r0 = int(rr[i] / sc) // 128 * 128 - 256; c0 = int(cc[i] / sc) // 128 * 128 - 256
    r0, c0 = max(r0, 0), max(c0, 0)
    win = [r0, r0 + 640, c0, c0 + 640]
    sv = B + svs[0].rstrip("/")
    subprocess.run(["python3", f"{S}/scripts/fetch_sv_window.py", sv, f"{d}/team.zarr", *map(str, win)], check=True, capture_output=True)
    subprocess.run(["python3", "/home/user/vesuvius-3d-ink-labels/tools/render_surface_volume.py", f"{d}/mesh", B + vols[0].rstrip("/"),
                    f"{d}/ours.zarr", "--slices", "31", "--first", "-15", "--window", *map(str, win)], check=True, capture_output=True)
    t = load(f"{d}/team.zarr").astype(np.float32); o = load(f"{d}/ours.zarr").astype(np.float32)
    m = (t[t.shape[0] // 2] > 0) & (o[15] > 0)
    def best(k):
        cs = [np.corrcoef(t[k][m], o[j][m])[0, 1] for j in range(o.shape[0])]
        j = int(np.argmax(cs)); return -15 + j, cs[j]
    (o0, c0_), (o1, c1_) = best(0), best(t.shape[0] - 1)
    # geometry: our normal vs radial direction from the volume axis, at the window centre
    vz = json.loads(urllib.request.urlopen(B + vols[0] + "0/.zarray").read())["shape"]
    sys.path.insert(0, "/home/user/vesuvius-3d-ink-labels/tools")
    from lift_surface_labels import load_mesh, place
    P, valid, spacing = load_mesh(f"{d}/mesh")
    rc = np.array([[win[0] + 320.0, win[2] + 320.0]])
    p0 = place(P, spacing, rc, 0.0)[0]; p1 = place(P, spacing, rc, 1.0)[0]
    n = p1 - p0; radial = np.array([0, p0[1] - vz[1] / 2, p0[2] - vz[2] / 2])
    out_ = float(np.dot(n, radial) / (np.linalg.norm(radial) + 1e-9))
    print(f"{scroll} {seg[:40]}: team layer 0 at our offset {o0:+d} (r={c0_:.2f}), last layer at {o1:+d} (r={c1_:.2f}) "
          f"-> team layers run {'against' if o1 < o0 else 'along'} our normal; our normal . outward-radial = {out_:+.2f}; "
          f"=> team layer 0 is on the {'OUTER' if (o0 > o1) == (out_ > 0) else 'INNER'} side", flush=True)
