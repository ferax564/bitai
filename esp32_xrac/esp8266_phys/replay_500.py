#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay all 500 Demo B golden prompts over USB serial to physical ESP8266EX @ 160 MHz.
Verifies 500/500 bit-exact JSON match against smarthome_golden.json (or INT8-GRU golden)
and logs exact hardware CPU cycles/token and us/token."""
import argparse
import json
import os
import sys
import time
import serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--golden", required=True, help="Path to engine's OWN golden JSON (e.g. smarthome_golden.json, gru_d128_golden.json)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gold = json.load(open(args.golden))[:args.n]
    ser = serial.Serial(args.port, args.baud, timeout=15)
    # Trigger clean reset via DTR/RTS pulse
    ser.setDTR(False)
    ser.setRTS(True)
    time.sleep(0.1)
    ser.setRTS(False)
    time.sleep(0.2)

    banner = ""
    t0 = time.time()
    while time.time() - t0 < 8.0:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line.startswith("READY "):
            banner = line
            break
    if not banner:
        # Try sending a newline in case board was already booted
        ser.write(b"\n")
        time.sleep(0.2)
        banner = "READY (already booted)"
    print("BOARD:", banner, flush=True)

    exact_json = 0
    valid_json = 0
    tot_ptok = 0
    tot_gtok = 0
    tot_cyc = 0
    tot_us = 0
    min_us = 10**9
    max_us = 0
    mismatches = []
    rows = []

    t_wall0 = time.time()
    for i, g in enumerate(gold):
        prompt = g["prompt"]
        ser.write((prompt + "\n").encode("ascii"))
        ser.flush()
        resp = ""
        while True:
            ln = ser.readline().decode("utf-8", errors="replace").strip()
            if ln.startswith("RES\t"):
                resp = ln
                break
            if not ln:
                raise RuntimeError(f"Timeout waiting for prompt {i}: {prompt!r}")
        parts = resp.split("\t")
        out_json = parts[1]
        ptok, gtok = int(parts[2]), int(parts[3])
        cyc, us = int(parts[4]), int(parts[5])
        mn, mx = int(parts[6]), int(parts[7])
        lhash = int(parts[8]) if len(parts) > 8 else 0

        tot_ptok += ptok
        tot_gtok += gtok
        tot_cyc += cyc
        tot_us += us
        min_us = min(min_us, mn)
        max_us = max(max_us, mx)

        ok_json = False
        try:
            json.loads(out_json)
            ok_json = True
            valid_json += 1
        except Exception:
            pass
        if out_json == g["json"]:
            exact_json += 1
        elif len(mismatches) < 10:
            mismatches.append({"i": i, "prompt": prompt, "got": out_json, "exp": g["json"]})

        rows.append({"i": i, "ptok": ptok, "gtok": gtok, "cyc": cyc, "us": us, "match": out_json == g["json"], "json": out_json, "lhash": lhash})
        if (i + 1) % 50 == 0 or i == 0 or i + 1 == len(gold):
            toks = tot_ptok + tot_gtok
            print(f"[{i + 1:3d}/{len(gold)}] exact={exact_json}/{i + 1} valid={valid_json}/{i + 1} "
                  f"avg_us/tok={tot_us / toks:.1f} tok/s={1e6 * toks / tot_us:.2f} "
                  f"avg_cyc/tok={tot_cyc / toks:,.0f}", flush=True)

    wall_s = time.time() - t_wall0
    toks = tot_ptok + tot_gtok
    summary = {
        "banner": banner,
        "golden_file": os.path.basename(args.golden),
        "n_prompts": len(gold),
        "exact_vs_golden": exact_json,
        "valid_json": valid_json,
        "prompt_tokens": tot_ptok,
        "gen_tokens": tot_gtok,
        "total_tokens": toks,
        "total_cycles": tot_cyc,
        "total_us": tot_us,
        "wall_s": round(wall_s, 2),
        "cycles_per_token": round(tot_cyc / toks, 1),
        "us_per_token": round(tot_us / toks, 2),
        "min_us_per_token": min_us,
        "max_us_per_token": max_us,
        "tok_per_sec": round(1e6 * toks / tot_us, 2),
        "ms_per_command": round((tot_us / 1000.0) / len(gold), 2),
        "mismatches_sample": mismatches,
    }
    json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    ser.close()


if __name__ == "__main__":
    main()
