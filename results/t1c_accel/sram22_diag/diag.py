import os, re, json, subprocess

def run_corner(c):
    src_dir = fos.environ.get("SRAM_WORK", "sram_work") + "/s22_{c}"
    out_dir = fos.environ.get("SRAM_WORK", "sram_work") + "/s22_diag/{c}"
    os.makedirs(out_dir, exist_ok=True)
    # Split vdd drain/source into vdd_cell (special_pfet_pass), vdd_pc (connected to bl_/br_/rbl), vdd_per (rest)
    # Keep bulk (4th terminal) on vdd or same branch (bulk current is ~0 at 0V Vsb, keeping all vdd tokens on branch rail measures total branch supply)
    counts = {"cell": 0, "pc": 0, "per": 0}
    out_lines = []
    for ln in open(f"{src_dir}/net.sp"):
        if ln.startswith("M") and " vdd " in ln:
            toks = ln.split()
            # Mname d g s b model ...
            model = toks[5]
            if "special_pfet" in model or "special_nfet" in model:
                rail = "vdd_cell"; counts["cell"] += 1
            elif any(x.startswith(("bl_", "br_", "rbl")) for x in toks[1:4]):
                rail = "vdd_pc"; counts["pc"] += 1
            else:
                rail = "vdd_per"; counts["per"] += 1
            toks[1:5] = [rail if x == "vdd" else x for x in toks[1:5]]
            ln = " ".join(toks) + "\n"
        out_lines.append(ln)
    open(f"{out_dir}/net.sp", "w").writelines(out_lines)
    sp = open(f"{src_dir}/tran.sp").read()
    # Shorten 5ms wait to 0.25ms (s3 window t1+1e5..t1+2e5 is already flat!)
    sp = sp.replace(f"{src_dir}/net.sp", f"{out_dir}/net.sp")
    sp = sp.replace(f"{out_dir}/wave.txt", "/dev/null")
    sp = re.sub(r"wrdata .*", "", sp)
    sp = sp.replace("Vvdd vdd 0", "Varr vdd vdd_cell 0\nVpc vdd vdd_pc 0\nVper vdd vdd_per 0\nVvdd vdd 0")
    sp = sp.replace(".save ", ".save i(Varr) i(Vpc) i(Vper) ")
    # Stop at 260us instead of 5.01ms for fast 30s diagnosis
    sp = re.sub(r"tran 0\.5n [0-9.eE+]+n", "tran 0.5n 260000n", sp)
    sp = re.sub(r"meas tran (s4|s5|e12|e13|d12|d13).*", "", sp)
    sp = sp.replace("meas tran s3 AVG i(Vvdd) from=",
                    "meas tran s3_cell AVG i(Varr) from=101000n to=220000n\n"
                    "meas tran s3_pc AVG i(Vpc) from=101000n to=220000n\n"
                    "meas tran s3_per AVG i(Vper) from=101000n to=220000n\n"
                    "meas tran s3 AVG i(Vvdd) from=")
    open(f"{out_dir}/tran.sp", "w").write(sp)
    open(f"{out_dir}/.spiceinit", "w").write("set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads=2\n")
    with open(f"{out_dir}/tran.log", "w") as lf:
        subprocess.run(["ngspice", "-b", f"{out_dir}/tran.sp"], stdout=lf, stderr=lf, cwd=out_dir)
    txt = open(f"{out_dir}/tran.log").read()
    g = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\s*=\s*([-+.eE\d]+)", txt, re.M)}
    res = {
        "corner": c, "dev_counts": counts,
        "P_total_uW": -g.get("s3", 0) * 1.8e6,
        "P_cell_array_uW": g.get("s3_cell", 0) * 1.8e6,
        "P_bitline_pc_uW": g.get("s3_pc", 0) * 1.8e6,
        "P_periphery_uW": g.get("s3_per", 0) * 1.8e6,
    }
    json.dump(res, open(f"{out_dir}/diag.json", "w"), indent=1)
    print(json.dumps(res), flush=True)

for c in ("tt", "ff"):
    run_corner(c)
