"""Turn the raw benchmark CSVs into one comparison table (and optional charts).

  python -m bench.summarize                 # reads results/*.csv, prints a Markdown table, writes results/summary.csv
  python -m bench.summarize --plots         # also writes results/latency_breakdown.png and results/latency_boxplot.png
  python -m bench.summarize --price mac=0 --price gcp-cpu_frames=0.134   # adds cost per hour of play

Warm-up runs and the first 3 frames of every run are left out. Times are milliseconds.
Rows are grouped by (label, mode). `fps` is frames processed per second of wall time.
Accuracy (when the clip had expected sigils) is the share of expected sigils recognized in order.
"""
import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

SKIP_FRAMES = 3
STAGES = ["encode_ms", "client_detect_ms", "network_ms", "server_decode_ms", "server_detect_ms",
          "server_gesture_ms", "server_recognize_ms"]


def pct(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def load_rows(results_dir: str) -> Dict[Tuple[str, str], List[dict]]:
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        if os.path.basename(path) == "summary.csv" or path.endswith("_loadtest.csv"):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if int(row["warmup"]) or int(row["frame"]) < SKIP_FRAMES:
                    continue
                groups[(row["label"], row["mode"])].append(row)
    return groups


def load_runs(results_dir: str) -> Dict[Tuple[str, str], List[dict]]:
    runs: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_dir, "*_runs.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if not r["warmup"]:
                        runs[(r["label"], r["mode"])].append(r)
    return runs


def summarize(results_dir: str = "results", prices: Optional[Dict[str, float]] = None) -> List[dict]:
    groups, runs = load_rows(results_dir), load_runs(results_dir)
    out = []
    for key, rows in sorted(groups.items()):
        label, mode = key
        col = lambda name: [float(r[name]) for r in rows]
        lat = col("latency_ms")
        rs = runs.get(key, [])
        accs = [r["accuracy"] for r in rs if r.get("accuracy") is not None]
        entry = {
            "label": label, "mode": mode, "frames": len(rows),
            "fps": round(statistics.median([r["fps"] for r in rs]), 1) if rs else "",
            "latency_p50": round(pct(lat, 50), 2), "latency_p95": round(pct(lat, 95), 2), "latency_p99": round(pct(lat, 99), 2),
            "accuracy": round(statistics.mean(accs), 3) if accs else "",
            "kb_up_per_frame": round(statistics.mean(col("bytes_up")) / 1024, 2),
            "kb_down_per_frame": round(statistics.mean(col("bytes_down")) / 1024, 2),
        }
        for s in STAGES:
            entry[s.replace("_ms", "_p50")] = round(pct(col(s), 50), 2)
        price = (prices or {}).get(label) if prices else None
        if price is None and prices:
            price = prices.get(f"{label}_{mode}")
        if price is not None:
            entry["usd_per_hour"] = price
        out.append(entry)
    return out


def markdown(table: List[dict]) -> str:
    cols = ["label", "mode", "frames", "fps", "latency_p50", "latency_p95", "accuracy", "kb_up_per_frame", "kb_down_per_frame"]
    if any("usd_per_hour" in r for r in table):
        cols.append("usd_per_hour")
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in table:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def plots(results_dir: str, table: List[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [f"{r['label']}\n{r['mode']}" for r in table]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(table)), 4.5))
    bottom = [0.0] * len(table)
    for s in STAGES:
        key = s.replace("_ms", "_p50")
        vals = [float(r[key]) for r in table]
        if any(v > 0 for v in vals):
            ax.bar(names, vals, bottom=bottom, label=key[:-4])
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("median ms per frame")
    ax.set_title("Where the time goes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "latency_breakdown.png"), dpi=150)
    plt.close(fig)

    groups = load_rows(results_dir)
    keys = sorted(groups)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(keys)), 4.5))
    ax.boxplot([[float(r["latency_ms"]) for r in groups[k]] for k in keys], showfliers=False)
    ax.set_xticklabels([f"{a}\n{b}" for a, b in keys])
    ax.set_ylabel("latency per frame (ms)")
    ax.set_title("End-to-end latency per frame")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "latency_boxplot.png"), dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--price", action="append", default=[], metavar="LABEL=USD_PER_HOUR")
    args = ap.parse_args()
    prices = {k: float(v) for k, v in (p.split("=", 1) for p in args.price)}
    table = summarize(args.results, prices or None)
    if not table:
        print(f"No results found in {args.results}/ (run bench.run_bench first).")
        return 1
    print(markdown(table))
    with open(os.path.join(args.results, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in table for k in r}, key=lambda k: list(table[0]).index(k) if k in table[0] else 99))
        w.writeheader()
        w.writerows(table)
    if args.plots:
        plots(args.results, table)
        print(f"Charts written to {args.results}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
