"""Fasst raw/-Logs zu einer CSV zusammen.

Aufruf (Repo-Root): python3 bench/parse.py raw bench/results/summary.csv
Erwartet in raw/: trtexec_<tag>.log, val_<tag>.log, tegra_<tag>.log
"""

import argparse
import csv
import re
import statistics
from pathlib import Path


def _pick(pattern: str, line: str) -> str:
    hit = re.search(pattern, line)
    return hit.group(1) if hit else ""


def parse_trtexec(text: str) -> dict:
    thr = re.search(r"Throughput: ([\d.]+) qps", text)
    lat_line = next((ln for ln in text.splitlines() if "Latency: min" in ln), "")
    return {
        "fps": thr.group(1) if thr else "",
        "lat_mean_ms": _pick(r"mean = ([\d.]+) ms", lat_line),
        "lat_p50_ms": _pick(r"median = ([\d.]+) ms", lat_line),
        "lat_p95_ms": _pick(r"percentile\(95%\) = ([\d.]+) ms", lat_line),
    }


def parse_val(text: str) -> tuple[str, str]:
    m = re.search(
        r"\s+all\s+\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)", text)
    return (m.group(1), m.group(2)) if m else ("", "")


def parse_tegra(text: str) -> tuple[str, str]:
    watts, temps = [], []
    for line in text.splitlines():
        p = re.search(r"VDD_IN (\d+)mW", line)
        if p:
            watts.append(int(p.group(1)) / 1000)
        c = re.search(r"gpu@([\d.]+)C", line, re.I)
        if c:
            temps.append(float(c.group(1)))
    return (
        f"{statistics.mean(watts):.2f}" if watts else "",
        f"{max(temps):.1f}" if temps else "",
    )


def build_rows(raw: Path) -> list[dict]:
    rows = []
    for log in sorted(raw.glob("trtexec_*.log")):
        tag = log.stem.removeprefix("trtexec_")
        row = {"tag": tag}
        row.update(parse_trtexec(log.read_text(errors="replace")))

        val = raw / f"val_{tag}.log"
        map50, map50_95 = parse_val(
            val.read_text(errors="replace")) if val.exists() else ("", "")
        row["mAP50"] = map50
        row["mAP50_95"] = map50_95

        tg = raw / f"tegra_{tag}.log"
        watt_mean, gpu_temp_max = parse_tegra(
            tg.read_text(errors="replace")) if tg.exists() else ("", "")
        row["watt_mean"] = watt_mean
        row["gpu_temp_max"] = gpu_temp_max
        rows.append(row)
    return rows


FIELDS = ["tag", "fps", "lat_mean_ms", "lat_p50_ms", "lat_p95_ms",
          "mAP50", "mAP50_95", "watt_mean", "gpu_temp_max"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", help="Verzeichnis mit den raw/-Logs")
    ap.add_argument("out", help="Ziel-CSV (z. B. results/summary.csv)")
    args = ap.parse_args(argv)

    rows = build_rows(Path(args.raw))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} Zeilen -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
