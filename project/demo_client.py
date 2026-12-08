"""Demo client for the deployed prototype: sends real clips from OUR speaker-disjoint
test split (outputs/splits.csv) to the running service.

1) Terminal 1 (project/):  python -m uvicorn serve:app --port 8001
2) Terminal 2 (project/):  python demo_client.py --n 20
   or with your own recording:  python demo_client.py my_command.wav
"""
import argparse
import json
import random
from pathlib import Path

import httpx
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
AUDIO = HERE / "data" / "mswc_ky" / "audio"


def index_audio():
    """Same lookup as data_pipeline.py: 'word/clip' and 'clip' -> wav path."""
    idx = {}
    for p in AUDIO.rglob("*.wav"):
        idx[f"{p.parent.name}/{p.stem}"] = p
        idx[p.stem] = p
    return idx


def resolve(link, idx):
    stem = link.rsplit(".", 1)[0]
    return idx.get(stem) or idx.get(stem.replace("/", "_"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="WAV files to send (default: random clips from our test split)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    args = ap.parse_args()

    labels = json.loads((OUT / "labels.json").read_text())
    if args.files:
        items = [(Path(f), "?") for f in args.files]
    else:
        df = pd.read_csv(OUT / "splits.csv", encoding="utf-8")
        df = df[(df.split == "test") & (df.label.isin(labels[:-2]))]      # keywords only
        idx = index_audio()
        items = [(resolve(r.link, idx), r.label) for r in df.itertuples()]
        items = [(p, l) for p, l in items if p is not None]
        print(f"{len(items)} keyword clips found in our test split")
        if not items:
            raise SystemExit(f"no audio found under {AUDIO}")
        random.seed(0)
        items = random.sample(items, min(args.n, len(items)))

    correct, lat = 0, []
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for p, truth in items:
            r = client.post("/predict", content=p.read_bytes(), headers={"Content-Type": "audio/wav"})
            if r.status_code != 200:
                print(f"{p.name}: HTTP {r.status_code} {r.json()}")
                continue
            res = r.json()
            ok = res["keyword"] == truth
            correct += ok
            lat.append(res["latency_ms"]["total"])
            print(f"{'OK ' if ok else '-- '} true={truth:8s} pred={res['keyword']:10s} "
                  f"conf={res['confidence']:.2f}  {res['latency_ms']['total']:.1f} ms")
    if not args.files and lat:
        print(f"\naccuracy on {len(items)} random test clips: {correct / len(items):.2f}")
        print(f"server-side latency: median {sorted(lat)[len(lat) // 2]:.1f} ms, max {max(lat):.1f} ms")


if __name__ == "__main__":
    main()