#!/usr/bin/env python3
"""
Reproduce the numbers in the LASSI-Verify paper (Correctness '26) from the shipped data.

Runs the paper's analyses over `paper_data/campaign/` (the 17 experiment folders behind the
350 LASSI and 37 zero-shot variants) and checks each result against the value printed in the
paper. No GPU and no LLM are needed.

    python scripts/reproduce_paper.py [--out-dir paper_results]

Checks, with the paper element each one backs:
  1. Table III      confusion matrices, 4 axes   (oracle_confusion.py)
  2. Table III, Fig. 2, Sec. VI-A   per-kernel outcomes   (paper_oracle_results.py)
  3. Sec. VI-B      546 / 19 / 380 / 62 attempts and failures   (ablation.py)
  4. Sec. VI-C      judge matches printed token on 250 of 278 variants   (judge_token_agreement.py)

Exit status is 0 only if every check matches. Figures and tables are written to --out-dir.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from lassi_verify_analysis import (  # noqa: E402
    ablation, judge_token_agreement, oracle_confusion, paper_oracle_results)

DATA = os.path.join(ROOT, "paper_data")

# Values printed in the paper. Table III cells are (TA, FA, FR, TR) = (true accept,
# false accept, false reject / over-strict, true reject).
TABLE_III = {
    ("framework", "lassi"):    (318, 0, 19, 13),
    ("judge", "lassi"):        (309, 3, 28, 10),
    ("framework", "zeroshot"): (25, 1, 8, 3),
    ("judge", "zeroshot"):     (33, 1, 0, 3),
}
ABLATION = {"tier1": (546, 19), "tier3": (380, 62)}  # (attempts tested, failures)
TOKEN = (278, 250)                                    # (variants with a token, judge matches)

results: list[tuple[str, bool, str]] = []


def check(name: str, got, want) -> None:
    ok = got == want
    results.append((name, ok, f"got {got}, paper {want}"))
    print(f"  [{'ok' if ok else 'MISMATCH'}] {name}: got {got}, paper {want}")


def cells(ct: pd.DataFrame) -> tuple[int, int, int, int]:
    def g(r, c):
        try:
            return int(ct.loc[r, c])
        except (KeyError, TypeError):
            return 0
    return g("VALID", "PASS"), g("VALID", "FAIL"), g("INVALID", "PASS"), g("INVALID", "FAIL")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "paper_results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    folders = sorted(glob.glob(os.path.join(DATA, "campaign", "KERNEL_EXP-SC26_*")))
    if not folders:
        print(f"no experiment folders found under {DATA}/campaign")
        return 2
    print(f"{len(folders)} experiment folders in paper_data/campaign\n")

    print("1. Table III (oracle_confusion.py)")
    for zeroshot in (False, True):
        pop = "zeroshot" if zeroshot else "lassi"
        frames = [m for m in (oracle_confusion._load_one(d, zeroshot=zeroshot) for d in folders)
                  if m is not None]
        allm = pd.concat(frames, ignore_index=True)
        for axis in ("framework", "judge"):
            got = cells(oracle_confusion._confusion(allm, axis))
            check(f"{axis} x {pop} (TA, FA, FR, TR)", got, TABLE_III[(axis, pop)])

    print("\n2. Per-kernel outcomes, Fig. 2 (paper_oracle_results.py)")
    csv_path = os.path.join(DATA, "reference", "oracle_confusion_matrix_cumulative.csv")
    saved_argv = sys.argv  # paper_oracle_results.main() reads sys.argv directly
    sys.argv = ["paper_oracle_results", "--csv", csv_path, "--out-dir", args.out_dir]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            paper_oracle_results.main()
    finally:
        sys.argv = saved_argv
    md = open(os.path.join(args.out_dir, "results_tables.md")).read()
    row = re.search(r"\| Verify x LASSI \| (\d+) \| (\d+) \| \*\*(\d+)\*\* \| (\d+) \| (\d+) \|", md)
    got = tuple(int(x) for x in row.groups()) if row else None
    check("headline Verify x LASSI (n, TA, FA, OS, TR)", got, (350, 318, 0, 19, 13))
    print(f"  tables and figures written to {args.out_dir}")

    print("\n3. Per-layer attempts and failures (ablation.py)")
    with contextlib.redirect_stdout(io.StringIO()):
        ablation.main(["--exp-dir", *folders, "--out-csv", os.path.join(args.out_dir, "ablation.csv")])
    d = pd.read_csv(os.path.join(args.out_dir, "ablation.csv"))
    a = d[(d["view"] == "A") & d["metric"].isin(["reachable", "fail"])]
    t = a.groupby(["name", "metric"])["value"].sum().unstack()
    for tier, want in ABLATION.items():
        check(f"{tier} (attempts, failures)", (int(t.loc[tier, "reachable"]), int(t.loc[tier, "fail"])), want)
    check("in-flight corrections, tier1 + tier3", int(t.loc["tier1", "fail"] + t.loc["tier3", "fail"]), 81)

    print("\n4. Judge vs printed check (judge_token_agreement.py)")
    r = judge_token_agreement.compute(folders)
    check("variants with a printed token, judge matches", (r["with_token"], r["matches"]), TOKEN)
    print(f"  = {100.0 * r['matches'] / r['with_token']:.1f}%")

    bad = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks match the paper.")
    if bad:
        print("MISMATCHES:", "; ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
