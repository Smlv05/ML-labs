"""Runs Locust headless for concurrency 1, 10, 50, 100 and builds the table
results/loadtest_table.md (p50/p95/p99, RPS, failures + Lab 9 offline numbers).

1) Terminal 1 (lab10/):  uvicorn app.main:app --host 127.0.0.1 --port 8000
2) Terminal 2 (lab10/):  python scripts/run_loadtest.py
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
CFG = json.loads((LAB_DIR / "config.json").read_text(encoding="utf-8"))


def read_stats(prefix: Path) -> dict:
    with open(f"{prefix}_stats.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r["Name"] == "/predict")
    return {
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "rps": float(row["Requests/s"]),
        "p50": float(row["50%"]),
        "p95": float(row["95%"]),
        "p99": float(row["99%"]),
        "avg": float(row["Average Response Time"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8000")
    ap.add_argument("--users", default="1,10,50,100")
    ap.add_argument("--duration", default="30s")
    args = ap.parse_args()

    out_dir = LAB_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    results = {}
    for u in [int(v) for v in args.users.split(",")]:
        prefix = out_dir / f"locust_u{u}"
        print(f"=== {u} concurrent users, {args.duration} ===")
        subprocess.run(
            [sys.executable, "-m", "locust", "-f", str(LAB_DIR / "locustfile.py"),
             "--headless", "-u", str(u), "-r", str(u), "-t", args.duration,
             "--host", args.host, "--csv", str(prefix), "--only-summary"],
            check=False, cwd=LAB_DIR,  # locust exits 1 if any request failed; we still want the table
        )
        results[u] = read_stats(prefix)
        print(results[u])

    off = CFG["lab9_offline_ms"]
    lines = [
        "| Concurrency | Requests | Failures | RPS | p50 (ms) | p95 (ms) | p99 (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| Lab 9 offline (batch=1) | - | - | - | {off['p50']} | {off['p95']} | {off['p99']} |",
    ]
    for u, s in results.items():
        lines.append(f"| {u} | {s['requests']} | {s['failures']} | {s['rps']:.1f} | "
                     f"{s['p50']:.0f} | {s['p95']:.0f} | {s['p99']:.0f} |")
    table = "\n".join(lines)
    (out_dir / "loadtest_table.md").write_text(table + "\n", encoding="utf-8")
    (out_dir / "loadtest_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
