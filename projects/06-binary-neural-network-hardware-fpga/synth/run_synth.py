"""Synthesis + place-and-route results for the binary cores (open-source tools only).

For every design in DESIGNS:
  * Xilinx 7-series (Yosys synth_xilinx):     LUTs, flip-flops, DSP48E1 blocks, CARRY4
  * Lattice ECP5-85F (Yosys synth_ecp5 + nextpnr-ecp5, out of context): LUT4s, FFs,
    MULT18X18D blocks and the maximum clock frequency after placement and routing

Sources go through sv2v too, so both projects use the same flow.

    python synth/run_synth.py            # writes results/synthesis/synthesis.csv
Needs: sv2v, yosys, nextpnr-ecp5 on PATH.
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent

DESIGNS = [  # (top, description, sources relative to the project)
    ("syn_bnn_dot32", "binary dot, 32 bits / cycle", ["rtl/popcount32.v", "rtl/xnor_popcount_dot.v", "rtl/bnn_layer.v", "synth/wrappers.v"]),
    ("syn_bnn_dot64", "binary dot, 64 bits / cycle", ["rtl/popcount32.v", "rtl/xnor_popcount_dot.v", "rtl/bnn_layer.v", "synth/wrappers.v"]),
    ("syn_bnn_dot128", "binary dot, 128 bits / cycle", ["rtl/popcount32.v", "rtl/xnor_popcount_dot.v", "rtl/bnn_layer.v", "synth/wrappers.v"]),
    ("syn_bnn_layer16", "binary layer, 16 neurons, 32 bits / cycle", ["rtl/popcount32.v", "rtl/xnor_popcount_dot.v", "rtl/bnn_layer.v", "synth/wrappers.v"]),
]


def run(cmd: list[str], cwd: Path, log: Path) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    log.write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        sys.exit(f"command failed ({log}):\n{(p.stdout + p.stderr)[-2000:]}")
    return p.stdout + p.stderr


def cell_counts(text: str) -> dict[str, int]:
    """Parses the last 'stat' cell table of a Yosys log."""
    block = text[text.rfind("Number of cells"):]
    counts = {}
    for name, n in re.findall(r"^\s+(\$?[A-Za-z0-9_]+)\s+(\d+)\s*$", block, flags=re.M):
        counts[name] = counts.get(name, 0) + int(n)
    return counts


def synth_one(top: str, sources: list[str], work: Path, logs: Path) -> dict:
    v = work / f"{top}.v"
    v.write_text(run(["sv2v", "--top", top, *[str(PROJ / s) for s in sources]], PROJ, logs / f"{top}_sv2v.log"))

    xil = run(["yosys", "-p", f"read_verilog -defer {v}; synth_xilinx -top {top} -flatten; stat"], work, logs / f"{top}_xilinx.log")
    c = cell_counts(xil)
    row = {
        "xilinx_lut": sum(n for k, n in c.items() if re.fullmatch(r"LUT\d", k)),
        "xilinx_ff": sum(n for k, n in c.items() if re.fullmatch(r"FD[A-Z]*", k)),
        "xilinx_dsp48": c.get("DSP48E1", 0),
        "xilinx_carry4": c.get("CARRY4", 0),
    }

    js = work / f"{top}.json"
    ecp = run(["yosys", "-p", f"read_verilog -defer {v}; synth_ecp5 -top {top} -json {js}; stat"], work, logs / f"{top}_ecp5.log")
    c = cell_counts(ecp)
    row.update(ecp5_lut4=c.get("LUT4", 0), ecp5_ff=c.get("TRELLIS_FF", 0), ecp5_mult18=c.get("MULT18X18D", 0))
    pnr = run(["nextpnr-ecp5", "--85k", "--out-of-context", "--json", str(js), "--freq", "100",
               "--timing-allow-fail", "--seed", "1"], work, logs / f"{top}_nextpnr.log")
    f = re.findall(r"Max frequency for clock\s+'[^']*':\s+([\d.]+) MHz", pnr)
    row["ecp5_fmax_mhz"] = float(f[-1]) if f else float("nan")
    return row


def main() -> None:
    out = PROJ / "results" / "synthesis"
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for top, desc, sources in DESIGNS:
            if only and top not in only:
                continue
            print(f"synthesising {top} ...", flush=True)
            r = {"design": top, "description": desc, **synth_one(top, sources, Path(tmp), logs)}
            print("   ", r, flush=True)
            rows.append(r)
    ver = subprocess.run(["yosys", "-V"], capture_output=True, text=True).stdout.strip()
    pnr = subprocess.run(["nextpnr-ecp5", "--version"], capture_output=True, text=True)
    (out / "tools.txt").write_text(f"{ver}\n{(pnr.stdout + pnr.stderr).strip()}\n"
                                   + subprocess.run(["sv2v", "--version"], capture_output=True, text=True).stdout)
    with (out / "synthesis.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out / 'synthesis.csv'}")


if __name__ == "__main__":
    main()
