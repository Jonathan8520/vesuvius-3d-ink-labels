"""Write a minimal importable `vesuvius.ink_detection.stos` package from ScrollPrize/villa at a pinned commit.

stos itself needs only numpy, torch and pyarrow. The rest of villa (and its Python 3.14 / C++ vc_reader build) is
only used for remote volumes; here a stub vc_reader stands in, so volumes must be local raw Zarr folders (training)
or read by tools/eval_points.py's HttpVolume (evaluation). Works on Python >= 3.10.

usage: python tools/stos_minipkg.py OUT_DIR [COMMIT]     then: PYTHONPATH=OUT_DIR python -m vesuvius.ink_detection.stos.train ...
"""
import hashlib, os, sys, urllib.request

COMMIT = "c7de81c8636873ab51e2d16b2b1bedc640914077"
BASE = "https://raw.githubusercontent.com/ScrollPrize/villa/{commit}/vesuvius/src/vesuvius/ink_detection/"
FILES = ["stos/__init__.py", "stos/data.py", "stos/train.py", "stos/model.py", "stos/kernels.py", "stos/infer.py", "volume_io.py"]
STUB = '''"""Stub: stos needs vc_reader only for remote volumes."""
def load_basic_auth(*a, **k):
    raise RuntimeError("vc_reader stub: stage the volume as a local raw Zarr")
def open_node(*a, **k):
    raise RuntimeError("vc_reader stub: stage the volume as a local raw Zarr")
'''


def build(out, commit=COMMIT):
    root = os.path.join(out, "vesuvius", "ink_detection")
    os.makedirs(os.path.join(root, "stos"), exist_ok=True)
    os.makedirs(os.path.join(out, "vc_reader"), exist_ok=True)
    open(os.path.join(out, "vesuvius", "__init__.py"), "w").write('"""minimal stos package (ScrollPrize/villa %s)"""\n' % commit)
    open(os.path.join(root, "__init__.py"), "w").write("")
    open(os.path.join(out, "vc_reader", "__init__.py"), "w").write("")
    open(os.path.join(out, "vc_reader", "reader.py"), "w").write(STUB)
    hashes = {}
    for f in FILES:
        data = urllib.request.urlopen(BASE.format(commit=commit) + f, timeout=60).read()
        open(os.path.join(root, f), "wb").write(data)
        hashes[f] = hashlib.sha256(data).hexdigest()
    return hashes


if __name__ == "__main__":
    h = build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else COMMIT)
    for k, v in h.items():
        print(v[:16], k)
