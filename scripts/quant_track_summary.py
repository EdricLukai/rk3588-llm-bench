#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate the multi-tier logs produced by scripts/bench_matrix.sh and scripts/dmc_sweep.sh.

Reads   results/matrix/*_{RUN_SUFFIX}.log        -> summary_{suffix}.csv / .json
        results/dmc_sweep/*_{RUN_SUFFIX}.log     -> summary_{suffix}.csv / .json
Writes  both summaries plus, for every tier, the deviation from the vendor baseline
        (deltas are a sanity check, not a headline metric).

usage:
    python3 scripts/quant_track_summary.py                 # RUN_SUFFIX defaults to $RUN_SUFFIX
    python3 scripts/quant_track_summary.py --suffix smoke
    python3 scripts/quant_track_summary.py --root /srv/llm-bench --suffix matrix

Caliber note: the `quant` column is the evaluated tier, and it is reported together with
quant_source (vendor|self), weight_dtype (W8A8|W8A8_G256) and group_size (0|256). These three
are taken from the MEDIAN_JSON written by bench_npu, which resolves them from the model file
name it actually loaded; when an older log misses them they fall back to the tier name mapping.
A mismatch between the file name tier and the logged tier is reported as [warn] instead of
being silently averaged away.
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.environ.get("PROJECT_ROOT") or os.path.dirname(HERE)

# tier -> (conversion source, weight dtype, group size)
QUANT_TIER_META = {
    "w8a8":           {"quant_source": "vendor", "weight_dtype": "W8A8",      "group_size": 0},
    "self_w8a8":      {"quant_source": "self",   "weight_dtype": "W8A8",      "group_size": 0},
    "self_w8a8_g256": {"quant_source": "self",   "weight_dtype": "W8A8_G256", "group_size": 256},
}


def quant_meta(tier, metrics=None):
    meta = dict(QUANT_TIER_META.get(tier, {"quant_source": "unknown",
                                           "weight_dtype": "UNKNOWN",
                                           "group_size": 0}))
    if metrics:
        jq = metrics.get("json_quant")
        if jq and jq != tier:
            print("[warn] tier mismatch: filename=%s MEDIAN_JSON=%s model=%s"
                  % (tier, jq, metrics.get("model_file")))
        for k in ("quant_source", "weight_dtype", "group_size", "model_file"):
            v = metrics.get(k)
            if v not in (None, ""):
                meta[k] = v
    return meta


def npu_metrics(path):
    """MEDIAN_JSON gives the throughput medians; per-run mem_hwm_mb is median-ed here."""
    d, mems = {}, []
    if not os.path.exists(path):
        return None
    with io.open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"MEDIAN_JSON=(\{.*\})", line)
            if m:
                try:
                    d = json.loads(m.group(1))
                except Exception:
                    pass
            m2 = re.search(r'"mem_hwm_mb":\s*([\d.]+)', line)
            if m2:
                mems.append(float(m2.group(1)))
    if not d:
        return None
    return {
        "prefill_tps": d.get("prefill_tps"),
        "decode_tps": d.get("decode_tps"),
        "ttft_ms": d.get("ttft_ms"),
        "wall_s": d.get("wall_s"),
        "mem_hwm_mb": round(st.median(mems), 1) if mems else None,
        "n_runs": len(mems),
        "raw_runs": d.get("valid_runs", d.get("runs")),
        "json_quant": d.get("quant"),
        "quant_source": d.get("quant_source"),
        "weight_dtype": d.get("weight_dtype"),
        "group_size": d.get("group_size"),
        "model_file": d.get("model_file"),
    }


def cpu_metrics(path):
    """Parse llama-bench markdown rows (pp / tg mean and sd) plus the sampled peak RSS."""
    res = {}
    if not os.path.exists(path):
        return None
    with io.open(path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    for mm in re.finditer(r"\|\s*(pp\d+|tg\d+)\s*\|\s*([\d.]+)\s*.\s*([\d.]+)\s*\|", txt):
        k, mean, sd = mm.group(1), float(mm.group(2)), float(mm.group(3))
        res["pp_tps" if k.startswith("pp") else "tg_tps"] = mean
        res["pp_sd" if k.startswith("pp") else "tg_sd"] = sd
    m = re.search(r"peak_rss_kb=(\d+)", txt)
    res["mem_mb"] = round(int(m.group(1)) / 1024.0, 1) if m else None
    return res


def thermal_peak(path):
    vals = []
    if not os.path.exists(path):
        return None
    with io.open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8:
                try:
                    vals.append(max(int(x) for x in p[1:8]))
                except ValueError:
                    pass
    return max(vals) if vals else None


def pct(new, base):
    if new is None or base in (None, 0):
        return None
    return round((new - base) * 100.0 / base, 3)


def collect_matrix(root, suffix):
    out_dir = os.path.join(root, "results", "matrix")
    rows = []
    quant_re = re.compile(r"^p(\d+)_n(\d+)_npu-(.+?)_%s\.log$" % re.escape(suffix))
    for path in sorted(glob.glob(os.path.join(out_dir, "*_npu-*_%s.log" % suffix))):
        m = quant_re.match(os.path.basename(path))
        if not m:
            continue
        P, N, Q = int(m.group(1)), int(m.group(2)), m.group(3)
        mtr = npu_metrics(path)
        if not mtr:
            continue
        cm = cpu_metrics(os.path.join(out_dir, "p%d_n%d_cpu_%s.log" % (P, N, suffix)))
        rec = {"n_prompt": P, "n_gen": N, "quant": Q,
               "npu_prefill_tps": mtr["prefill_tps"], "npu_decode_tps": mtr["decode_tps"],
               "npu_ttft_ms": mtr["ttft_ms"], "npu_wall_s": mtr["wall_s"],
               "npu_mem_mb": mtr["mem_hwm_mb"], "npu_runs": mtr["n_runs"]}
        rec.update(quant_meta(Q, mtr))
        if mtr["prefill_tps"] and mtr["decode_tps"]:
            rec["npu_e2e_s"] = round(P / mtr["prefill_tps"] + N / mtr["decode_tps"], 3)
        if cm:
            rec["cpu_pp_tps"] = cm.get("pp_tps")
            rec["cpu_tg_tps"] = cm.get("tg_tps")
            rec["cpu_mem_mb"] = cm.get("mem_mb")
            if cm.get("pp_tps"):
                rec["speedup_prefill"] = round(mtr["prefill_tps"] / cm["pp_tps"], 2)
            if cm.get("tg_tps"):
                rec["speedup_decode"] = round(mtr["decode_tps"] / cm["tg_tps"], 2)
        rows.append(rec)
    return rows


def collect_dmc(root, suffix):
    out_dir = os.path.join(root, "results", "dmc_sweep")
    rows = []
    quant_re = re.compile(r"^(\d+)_npu-(.+?)_%s\.log$" % re.escape(suffix))
    for path in sorted(glob.glob(os.path.join(out_dir, "*_npu-*_%s.log" % suffix))):
        m = quant_re.match(os.path.basename(path))
        if not m:
            continue
        dmc, Q = int(m.group(1)), m.group(2)
        mtr = npu_metrics(path)
        if not mtr:
            continue
        cm = cpu_metrics(os.path.join(out_dir, "%d_cpu_%s.log" % (dmc, suffix)))
        rec = {"dmc_mhz": dmc, "quant": Q,
               "npu_prefill_tps": mtr["prefill_tps"], "npu_decode_tps": mtr["decode_tps"],
               "npu_ttft_ms": mtr["ttft_ms"], "npu_wall_s": mtr["wall_s"],
               "npu_mem_mb": mtr["mem_hwm_mb"], "npu_runs": mtr["n_runs"],
               "thermal_peak_c": thermal_peak(
                   os.path.join(out_dir, "%d_thermal_trace_%s.txt" % (dmc, suffix)))}
        rec.update(quant_meta(Q, mtr))
        if cm:
            rec["cpu_pp_tps"] = cm.get("pp_tps")
            rec["cpu_tg_tps"] = cm.get("tg_tps")
        rows.append(rec)
    return rows


def deltas(rows, key_fields, metric_fields, base_quant="w8a8"):
    base = {tuple(r[k] for k in key_fields): r for r in rows if r.get("quant") == base_quant}
    out = []
    for r in rows:
        if r.get("quant") == base_quant:
            continue
        b = base.get(tuple(r[k] for k in key_fields))
        if not b:
            continue
        rec = dict((k, r[k]) for k in key_fields)
        rec["quant"] = r["quant"]
        for k in ("quant_source", "weight_dtype", "group_size"):
            if k in r:
                rec[k] = r[k]
        for f in metric_fields:
            rec[f + "_base"] = b.get(f)
            rec[f + "_pct"] = pct(r.get(f), b.get(f))
        out.append(rec)
    return out


def write_csv(path, rows, cols):
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    print("wrote %s (%d rows)" % (path, len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="project root (default: $PROJECT_ROOT)")
    ap.add_argument("--suffix", default=os.environ.get("RUN_SUFFIX", "matrix"))
    a = ap.parse_args()
    root, sfx = a.root, a.suffix

    m_rows = collect_matrix(root, sfx)
    m_cols = ["n_prompt", "n_gen", "quant", "quant_source", "weight_dtype", "group_size",
              "npu_prefill_tps", "npu_decode_tps", "npu_ttft_ms", "npu_wall_s", "npu_e2e_s",
              "npu_mem_mb", "npu_runs",
              "cpu_pp_tps", "cpu_tg_tps", "cpu_mem_mb", "speedup_prefill", "speedup_decode"]
    if m_rows:
        out_dir = os.path.join(root, "results", "matrix")
        write_csv(os.path.join(out_dir, "summary_%s.csv" % sfx), m_rows, m_cols)
        m_delta = deltas(m_rows, ["n_prompt", "n_gen"],
                         ["npu_prefill_tps", "npu_decode_tps", "npu_ttft_ms",
                          "npu_wall_s", "npu_e2e_s", "npu_mem_mb"])
        with io.open(os.path.join(out_dir, "summary_%s.json" % sfx), "w", encoding="utf-8") as f:
            json.dump({"metric": "bench_matrix_multi_quant", "suffix": sfx,
                       "fixed": {"clock": "pinned", "cache": "dropped per cell",
                                 "tiers_default": ["w8a8", "self_w8a8", "self_w8a8_g256"]},
                       "delta_vs_w8a8": m_delta, "data": m_rows}, f, ensure_ascii=False, indent=2)
        print("wrote summary_%s.json" % sfx)

    d_rows = collect_dmc(root, sfx)
    d_cols = ["dmc_mhz", "quant", "quant_source", "weight_dtype", "group_size",
              "npu_prefill_tps", "npu_decode_tps", "npu_ttft_ms", "npu_wall_s",
              "npu_mem_mb", "npu_runs", "cpu_pp_tps", "cpu_tg_tps", "thermal_peak_c"]
    if d_rows:
        out_dir = os.path.join(root, "results", "dmc_sweep")
        write_csv(os.path.join(out_dir, "summary_%s.csv" % sfx), d_rows, d_cols)
        d_delta = deltas(d_rows, ["dmc_mhz"],
                         ["npu_prefill_tps", "npu_decode_tps", "npu_ttft_ms",
                          "npu_wall_s", "npu_mem_mb"])
        with io.open(os.path.join(out_dir, "summary_%s.json" % sfx), "w", encoding="utf-8") as f:
            json.dump({"metric": "dmc_sweep_multi_quant", "suffix": sfx,
                       "n_prompt": 512, "n_gen": 128,
                       "delta_vs_w8a8": d_delta, "data": d_rows}, f, ensure_ascii=False, indent=2)
        print("wrote summary_%s.json" % sfx)

    if not m_rows and not d_rows:
        print("no suffixed logs found for suffix=%s under %s" % (sfx, root))


if __name__ == "__main__":
    main()
