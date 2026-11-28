#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-purpose view over one DMC sweep batch.

The DMC section of quant_track_summary.py already collects the same logs; this wrapper exists
so that a memory-bandwidth sweep can be summarised on its own, with the sweep levels taken from
the log file names instead of a hard-coded list. It deliberately reuses the parser from
quant_track_summary.py rather than carrying a second copy of the regexes.

usage:
    python3 scripts/dmc_summary.py --suffix dmc
    python3 scripts/dmc_summary.py --root /srv/llm-bench --suffix dmc --quant self_w8a8_g256
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_track_summary import DEFAULT_ROOT, collect_dmc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="project root (default: $PROJECT_ROOT)")
    ap.add_argument("--suffix", default=os.environ.get("RUN_SUFFIX", "dmc"))
    ap.add_argument("--quant", default="", help="keep only this tier (default: all)")
    ap.add_argument("--out", default="", help="json output path (default: next to the logs)")
    a = ap.parse_args()

    rows = collect_dmc(a.root, a.suffix)
    if a.quant:
        rows = [r for r in rows if r.get("quant") == a.quant]
    if not rows:
        print("no dmc logs for suffix=%s under %s" % (a.suffix, a.root))
        return 1

    rows.sort(key=lambda r: (r["dmc_mhz"], str(r["quant"])))
    out = a.out or os.path.join(a.root, "results", "dmc_sweep", "dmc_only_%s.json" % a.suffix)
    payload = {"metric": "dmc_sweep", "suffix": a.suffix,
               "levels_mhz": sorted(set(r["dmc_mhz"] for r in rows)),
               "tiers": sorted(set(r["quant"] for r in rows)),
               "note": "CPU clock / NPU clock / governor are held constant; only DMC is stepped.",
               "data": rows}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("dmc_mhz,quant,npu_prefill_tps,npu_decode_tps,npu_ttft_ms,cpu_pp_tps,cpu_tg_tps,thermal_peak_c")
    for r in rows:
        print("%s,%s,%s,%s,%s,%s,%s,%s" % (
            r["dmc_mhz"], r["quant"], r.get("npu_prefill_tps"), r.get("npu_decode_tps"),
            r.get("npu_ttft_ms"), r.get("cpu_pp_tps"), r.get("cpu_tg_tps"),
            r.get("thermal_peak_c")))
    print("-> %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
