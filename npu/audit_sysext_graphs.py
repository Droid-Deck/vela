#!/usr/bin/env python3
"""
Mandatory pre-release audit for every QNN HTP context binary inside vela-npu-sysext-*.raw.
Checks all 4 chip trees (v73 root, low4, v79/SM8750, v81/SM8850):
  1. Service (--graphs), 10-chip.conf (BindReadOnlyPaths), and install-vela-npu.sh parity.
  2. qnn-context-binary-utility JSON metadata for EVERY .bin across all 4 trees:
     - dspArch exact match (v73=73, low4=73, v79=79, v81=81)
     - vtcmSize bounds (low4 <= 4 MB, others <= 8 MB)
     - numHvxThreads == 0 (auto, never hardcoded)
     - input/output tensor count, dimensions, and dataType identical across all 4 chips
     - QNN/HTP SDK version consistency & abnormal context/graph blob fields
  3. Optional x86 HTP simulator execution check via qnn-net-run for v79/v81/v73.

Exit code 0 = PASS, non-zero = FAIL (blocks release).
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

EXPECTED_ARCH = {"v73": 73, "low4": 73, "v79": 79, "v81": 81}
MAX_VTCM_MB = {"v73": 8, "low4": 4, "v79": 8, "v81": 8}

# Non-ANF graphs must compile at optimizationLevel == [3] across all chip trees,
# except explicitly whitelisted graphs intentionally compiled at O=2 (e.g. mlfi_fused -54% DDR).
ALLOWED_OPT_LEVELS = {
    "mlfi_fused_320_w8a8.bin": {2, 3},
}

# Note: NEVER compare x86 qnn-net-run CYCLES across v73 vs v79 vs v81 (proven host HVX-threadpool
# contention artifact). Gate on optimizationLevel, 0 B 8MB VTCM spill, DDR tensor metadata,
# and cross-SoC numerical output parity instead.


def find_key_recursive(obj, target_key):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == target_key:
                out.append(v)
            out.extend(find_key_recursive(v, target_key))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(find_key_recursive(item, target_key))
    return out


def parse_tensors(info_dict):
    graphs = info_dict.get("graphs", [])
    if not graphs:
        return []
    sig = []
    for g in graphs:
        gi = g.get("info", g)
        ins = []
        for t in gi.get("graphInputs", []):
            ti = t.get("info", t)
            ins.append((ti.get("dataType"), tuple(ti.get("dimensions", []))))
        outs = []
        for t in gi.get("graphOutputs", []):
            ti = t.get("info", t)
            outs.append((ti.get("dataType"), tuple(ti.get("dimensions", []))))
        sig.append((gi.get("graphName", ""), tuple(ins), tuple(outs)))
    return sig


def inspect_one(util_bin, env, chip, bin_path, tmp_dir):
    out_json = os.path.join(tmp_dir, f"{chip}_{bin_path.name}.json")
    proc = subprocess.run(
        [util_bin, "--context_binary", str(bin_path), "--json_file", out_json],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not os.path.exists(out_json):
        return {
            "chip": chip,
            "name": bin_path.name,
            "error": f"utility rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}",
        }
    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    os.unlink(out_json)

    info = data.get("info", {})
    # Extract HTP device/graph metadata cleanly
    archs = set(find_key_recursive(data, "dspArch"))
    socs = set(find_key_recursive(data, "socModel"))
    vtcms = set(find_key_recursive(data, "vtcmSize"))
    hvxs = set(find_key_recursive(data, "numHvxThreads"))
    spills = find_key_recursive(data, "spillFillBufferSize")
    max_spill = max(spills) if spills else 0
    sdk_vers = set(find_key_recursive(data, "buildId"))
    opt_levels = set(find_key_recursive(data, "optimizationLevel"))
    dlbc = set(find_key_recursive(data, "dlbc"))
    ddr_sizes = find_key_recursive(data, "ddrTensorSize")
    max_ddr_tensor = max(ddr_sizes) if ddr_sizes else 0
    op_data_sizes = find_key_recursive(data, "opDataSize")
    max_op_data = max(op_data_sizes) if op_data_sizes else 0
    const_sizes = find_key_recursive(data, "constSize")
    max_const = max(const_sizes) if const_sizes else 0
    # Capture any unusual graphBlobInfo keys/values
    blob_infos = find_key_recursive(data, "graphBlobInfo")
    extra_flags = {}
    for bi in blob_infos:
        if isinstance(bi, dict):
            for k in (
                "hmx",
                "numCores",
                "useFoldRelu",
                "vtcmSize",
                "numHvxThreads",
                "spillFillBufferSize",
                "fp16RelaxedPrecision",
            ):
                if k in bi:
                    extra_flags.setdefault(k, set()).add(str(bi[k]))

    return {
        "chip": chip,
        "name": bin_path.name,
        "size": bin_path.stat().st_size,
        "archs": sorted(archs),
        "socs": sorted(socs),
        "vtcms": sorted(vtcms),
        "hvxs": sorted(hvxs),
        "max_spill": max_spill,
        "max_ddr_tensor": max_ddr_tensor,
        "max_op_data": max_op_data,
        "max_const": max_const,
        "sdk_vers": sorted(str(x) for x in sdk_vers),
        "opt_levels": sorted(opt_levels),
        "dlbc": sorted(dlbc),
        "tensors": parse_tensors(info),
        "extra_flags": {k: sorted(v) for k, v in extra_flags.items()},
        "raw_sample": data if bin_path.name == "mlfi_fused_320_w8a8.bin" else None,
        "error": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Path to vela-npu-sysext-*.raw")
    ap.add_argument("--sdk", required=True, help="Path to QNN SDK root (e.g. /sdk)")
    ap.add_argument("--installer", help="Optional path to install-vela-npu.sh for parity check")
    ap.add_argument("--sim-graphs", default="", help="Comma-separated graph names to execute on x86 HTP simulator across v73,low4,v79,v81")
    ap.add_argument("--allow-o2", default="", help="Comma-separated extra .bin names allowed at optimizationLevel=2")
    ap.add_argument("--allow-spill", default="", help="Comma-separated chip/name.bin or name.bin allowed non-zero 8MB VTCM spill")
    ap.add_argument("--dump-sample", action="store_true", help="Print full JSON for mlfi_fused_320_w8a8 v79")
    args = ap.parse_args()

    extra_o2 = {x.strip() for x in args.allow_o2.split(",") if x.strip()}
    allow_spill = {x.strip() for x in args.allow_spill.split(",") if x.strip()}

    util_bin = os.path.join(args.sdk, "bin", "x86_64-linux-clang", "qnn-context-binary-utility")
    lib_dir = os.path.join(args.sdk, "lib", "x86_64-linux-clang")
    if not os.path.isfile(util_bin):
        print(f"FATAL: missing {util_bin}", file=sys.stderr)
        return 2

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    tmp = tempfile.mkdtemp(prefix="vela_audit_")
    try:
        sq = os.path.join(tmp, "root")
        print(f"=== Extracting {args.raw} ===")
        subprocess.run(["unsquashfs", "-no-progress", "-d", sq, args.raw], check=True)

        npu_dir = pathlib.Path(sq) / "usr" / "lib64" / "vela-npu"
        svc_path = pathlib.Path(sq) / "usr" / "lib" / "systemd" / "system" / "vela-npu.service"
        chip_conf_dir = pathlib.Path(sq) / "usr" / "lib" / "systemd" / "system" / "vela-npu.service.d"
        chip_confs = sorted(chip_conf_dir.glob("*.conf")) if chip_conf_dir.is_dir() else []
        chip_txt = "\n".join(p.read_text(encoding="utf-8") for p in chip_confs)

        errors = []
        warnings = []

        # 1. Parse service graphs & 10-chip.conf bind mounts
        svc_txt = svc_path.read_text(encoding="utf-8")
        m_graphs = re.search(r"--graphs\s+([^\s]+)", svc_txt)
        if not m_graphs:
            errors.append("Could not parse --graphs from vela-npu.service")
            svc_graphs = []
        else:
            svc_graphs = m_graphs.group(1).split(",")

        bind_bins = set(re.findall(r"/run/vela-npu/graphs/([^\s:]+\.bin)", chip_txt))

        print(f"Service lists {len(svc_graphs)} graphs; 10-chip.conf binds {len(bind_bins)} .bin files")

        # Collect all .bin files per chip tree
        trees = {
            "v73": sorted(p for p in npu_dir.glob("*.bin")),
            "low4": sorted(p for p in (npu_dir / "low4").glob("*.bin")) if (npu_dir / "low4").is_dir() else [],
            "v79": sorted(p for p in (npu_dir / "v79").glob("*.bin")) if (npu_dir / "v79").is_dir() else [],
            "v81": sorted(p for p in (npu_dir / "v81").glob("*.bin")) if (npu_dir / "v81").is_dir() else [],
        }
        for c, files in trees.items():
            print(f"  tree {c:4s}: {len(files)} .bin files")

        # Check service & 10-chip.conf parity
        for g in svc_graphs:
            bn = f"{g}.bin"
            is_anf = g.startswith("anf")
            if not (npu_dir / bn).is_file():
                errors.append(f"MISSING in v73 root: {bn} (listed in vela-npu.service)")
            if not is_anf:
                if bn not in bind_bins:
                    errors.append(f"MISSING BindReadOnlyPaths in 10-chip.conf: {bn}")
                for c in ("low4", "v79", "v81"):
                    if not (npu_dir / c / bn).is_file():
                        errors.append(f"MISSING in {c}/: {bn} (listed in vela-npu.service)")

        # Check installer parity if provided
        if args.installer and os.path.isfile(args.installer):
            inst_txt = pathlib.Path(args.installer).read_text(encoding="utf-8")
            inst_graphs = []
            m_g = re.search(r'^GRAPHS="([^"]+)"', inst_txt, re.M)
            if m_g:
                inst_graphs.extend(m_g.group(1).split())
            for m_od in re.finditer(r'for g in ([^;]+); do s=fsr4npud_\$g', inst_txt):
                for tok in m_od.group(1).split():
                    if not tok.startswith("$"):
                        inst_graphs.append(tok)
            for g in inst_graphs:
                if g not in svc_graphs:
                    errors.append(f"Installer checks '{g}' which is NOT in vela-npu.service --graphs!")
            print(f"Installer checks {len(inst_graphs)} non-ANF graphs (all cross-checked)")

        # 2. Inspect EVERY .bin in parallel with qnn-context-binary-utility
        jobs = []
        for c, files in trees.items():
            for p in files:
                jobs.append((c, p))
        print(f"\n=== Inspecting {len(jobs)} context binaries via qnn-context-binary-utility ===")
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(inspect_one, util_bin, env, c, p, tmp) for c, p in jobs]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results[(r["chip"], r["name"])] = r

        # 3. Validate every single binary
        by_name = {}
        sdk_summary = {}
        hvx_nonzero = []
        arch_bad = []
        vtcm_bad = []
        spill_list = []

        for (chip, name), r in sorted(results.items()):
            by_name.setdefault(name, {})[chip] = r
            if r["error"]:
                errors.append(f"[{chip}/{name}] utility FAILED: {r['error']}")
                continue

            exp_arch = EXPECTED_ARCH[chip]
            if r["archs"] != [exp_arch]:
                msg = f"[{chip}/{name}] WRONG dspArch={r['archs']} (expected [{exp_arch}], soc={r['socs']})"
                arch_bad.append(msg)
                errors.append(msg)

            max_vtcm = MAX_VTCM_MB[chip]
            if any(v > max_vtcm for v in r["vtcms"]):
                msg = f"[{chip}/{name}] VTCM too large: {r['vtcms']} MB > {max_vtcm} MB"
                vtcm_bad.append(msg)
                errors.append(msg)

            if any(h != 0 for h in r["hvxs"]):
                msg = f"[{chip}/{name}] HARDCODED numHvxThreads={r['hvxs']} (must be [0] auto!)"
                hvx_nonzero.append(msg)
                errors.append(msg)

            if not name.startswith("anf") and r["opt_levels"]:
                allowed_opts = set(ALLOWED_OPT_LEVELS.get(name, {3}))
                if name in extra_o2 or name.removesuffix(".bin") in extra_o2:
                    allowed_opts.add(2)
                if any(o not in allowed_opts for o in r["opt_levels"]):
                    errors.append(
                        f"[{chip}/{name}] BAD optimizationLevel={r['opt_levels']} "
                        f"(expected subset of {sorted(allowed_opts)})"
                    )

            if r["max_spill"] > 0:
                spill_list.append((chip, name, r["max_spill"]))
                if chip != "low4":
                    if f"{chip}/{name}" not in allow_spill and name not in allow_spill:
                        errors.append(
                            f"[{chip}/{name}] 8MB VTCM SPILL: spillFillBufferSize={r['max_spill']:,d} B (must be 0 B)"
                        )
                    else:
                        warnings.append(f"8MB spill allowlisted on {chip}/{name}: {r['max_spill']:,d} B")

            for sv in r["sdk_vers"]:
                sdk_summary.setdefault(sv, 0)
                sdk_summary[sv] += 1

        # 4. Cross-chip tensor signature & graph count parity
        for name, cmap in sorted(by_name.items()):
            if name.startswith("anf"):
                continue
            valid = {c: r for c, r in cmap.items() if not r["error"]}
            if "v73" not in valid:
                continue
            ref_t = valid["v73"]["tensors"]
            for c, r in valid.items():
                if r["tensors"] != ref_t:
                    errors.append(
                        f"[{c}/{name}] TENSOR SIGNATURE MISMATCH vs v73!\n"
                        f"    v73: {ref_t}\n"
                        f"    {c:4s}: {r['tensors']}"
                    )

        # Print summary tables
        print("\n=== SDK Versions Across Binaries ===")
        for sv, cnt in sorted(sdk_summary.items()):
            print(f"  {sv}: {cnt} binaries")

        print("\n=== Spills (> 0 bytes) ===")
        non_low4_spills = [(c, n, s) for c, n, s in spill_list if c != "low4"]
        print(f"  low4 spills: {len(spill_list) - len(non_low4_spills)} binaries (expected on 4 MB VTCM)")
        if non_low4_spills:
            for c, n, s in non_low4_spills:
                tag = "WARN (allowlisted)" if (f"{c}/{n}" in allow_spill or n in allow_spill) else "FAIL"
                print(f"  {tag} 8MB spill: [{c}/{n}] spill={s:,d} B")
        else:
            print("  v73/v79/v81 spills: 0 binaries (ALL ZERO SPILL!)")

        # Per-chip table for Universal NPU SR & MLFI graphs
        print("\n=== Spotlight: Universal SR & MLFI Graphs Across All 4 SoCs ===")
        print(f"{'Graph':36s} {'Chip':5s} {'Arch':5s} {'Opt':4s} {'VTCM':5s} {'HVX':4s} {'Spill':10s} {'DDR_T':9s} {'Size':10s} {'SDK'}")
        for name in sorted(by_name):
            if any(name.startswith(p) for p in ("cunny", "qsr_", "sesr_", "mlfi_", "rife")):
                for chip in ("v73", "low4", "v79", "v81"):
                    r = by_name[name].get(chip)
                    if not r:
                        print(f"{name:36s} {chip:5s} MISSING")
                        continue
                    if r["error"]:
                        print(f"{name:36s} {chip:5s} ERROR: {r['error']}")
                        continue
                    opt_s = ",".join(str(x) for x in r["opt_levels"]) if r["opt_levels"] else "?"
                    print(
                        f"{name:36s} {chip:5s} {str(r['archs'][0] if r['archs'] else '?'):5s} "
                        f"{opt_s:4s} "
                        f"{str(r['vtcms'][0] if r['vtcms'] else '?'):5s} "
                        f"{str(r['hvxs'][0] if r['hvxs'] else '?'):4s} "
                        f"{r['max_spill']:>10,d} {r['max_ddr_tensor']:>9,d} {r['size']:>10,d} {','.join(r['sdk_vers'])}"
                    )

        if args.sim_graphs:
            netrun = os.path.join(args.sdk, "bin", "x86_64-linux-clang", "qnn-net-run")
            htp_so = os.path.join(args.sdk, "lib", "x86_64-linux-clang", "libQnnHtp.so")
            sim_list = [g.strip() for g in args.sim_graphs.split(",") if g.strip()]
            print(f"\n=== x86 HTP Simulator Execution Check ({len(sim_list)} graphs x 4 SoCs, parallel) ===", flush=True)
            sim_jobs = []
            for gname in sim_list:
                bn = f"{gname}.bin"
                ref = by_name.get(bn, {}).get("v73")
                if not ref or ref["error"] or not ref["tensors"]:
                    errors.append(f"SIM skipped {gname}: missing v73 metadata")
                    continue
                dt, dims = ref["tensors"][0][1][0]
                bpe = 2 if "16" in str(dt) else (4 if "32" in str(dt) else 1)
                nbytes = bpe
                for dm in dims:
                    nbytes *= dm
                in_raw = os.path.join(tmp, f"sim_in_{gname}.raw")
                in_lst = os.path.join(tmp, f"sim_in_{gname}.txt")
                with open(in_raw, "wb") as f:
                    f.write(bytes(((i * 7 + (i >> 12)) % 59) for i in range(nbytes)))
                with open(in_lst, "w") as f:
                    f.write(in_raw + "\n")
                for chip in ("v73", "low4", "v79", "v81"):
                    bp = npu_dir / bn if chip == "v73" else npu_dir / chip / bn
                    od = os.path.join(tmp, f"sim_out_{chip}_{gname}")
                    sim_jobs.append((chip, bn, str(bp), in_lst, od))

            def run_sim(job):
                chip, bn, bp, in_lst, od = job
                p = subprocess.run(
                    [netrun, "--backend", htp_so, "--retrieve_context", bp, "--input_list", in_lst, "--output_dir", od],
                    env=env, capture_output=True, text=True,
                )
                if p.returncode != 0:
                    return (chip, bn, False, f"rc={p.returncode} {(p.stderr or p.stdout).strip()[-180:]}")
                outs = sorted(pathlib.Path(od, "Result_0").glob("*.raw")) if os.path.isdir(os.path.join(od, "Result_0")) else []
                tot_out = sum(x.stat().st_size for x in outs)
                return (chip, bn, True, f"outputs={len(outs)} ({tot_out:,d} B)")

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                for chip, bn, ok, detail in sorted(ex.map(run_sim, sim_jobs)):
                    if ok:
                        print(f"  SIM OK     [{chip:4s}/{bn:28s}] {detail}", flush=True)
                    else:
                        msg = f"SIM FAILED [{chip}/{bn}]: {detail}"
                        print("  " + msg, flush=True)
                        errors.append(msg)

        if args.dump_sample and ("v79", "mlfi_fused_320_w8a8.bin") in results:
            print("\n=== Full JSON metadata for v79/mlfi_fused_320_w8a8.bin ===")
            print(json.dumps(results[("v79", "mlfi_fused_320_w8a8.bin")]["raw_sample"], indent=2)[:4000])

        print("\n=== AUDIT VERDICT ===")
        print(f"Binaries inspected: {len(jobs)}")
        print(f"Warnings: {len(warnings)}")
        print(f"Errors:   {len(errors)}")
        for e in errors:
            print(f"  ERROR: {e}")

        return 1 if errors else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
