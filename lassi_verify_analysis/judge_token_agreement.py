"""
Judge-vs-printed-check agreement (paper Sec. VI-C, "token copying").

Of the oracle-gradable LASSI variants, how often does the LLM judge's verdict match the
PASS/FAIL token that the benchmark's own built-in check printed? On the paper's 16-kernel
campaign this is 250 of the 278 variants that print such a token (89.9%).

Note: this script was written after the paper, from the same two inputs the analysis used
(the oracle harness's `class1_verdict`, which is the kernel's printed-check result, and the
attempt log's `judge_baseline_verdict`). It reproduces the paper's 278 / 250 / 89.9% exactly.

Join keys match oracle_confusion.py: (trial_number, code_version == code_block_index), taking
the final attempt of non-zero-shot rows. Only variants the oracle could run (PASS/FAIL) count.

Usage:
    python -m lassi_verify_analysis.judge_token_agreement --exp-dir DIR1 [DIR2 ...]
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

TESTABLE = {"PASS", "FAIL"}
JUDGE_TO_TOKEN = {"VALID": "PASS", "INVALID": "FAIL"}


def compute(exp_dirs: list[str]) -> dict:
    """Return counts: variants graded, variants with a printed token, judge matches."""
    frames = []
    for d in exp_dirs:
        orc_p = os.path.join(d, "oracle_results.csv")
        al_g = glob.glob(os.path.join(d, "*attempt_log.csv"))
        if not os.path.exists(orc_p) or not al_g:
            continue
        orc = pd.read_csv(orc_p, index_col=False)
        al = pd.read_csv(al_g[0], index_col=False)
        is_zs = al["generation_type"].astype(str).str.lower() == "zeroshot"
        al = al[~is_zs & (al["is_final_attempt"] == True)]
        al = al[["trial_number", "code_block_index", "judge_baseline_verdict"]].rename(
            columns={"code_block_index": "code_version"})
        m = orc.merge(al, on=["trial_number", "code_version"], how="left")
        frames.append(m[m["oracle_verdict"].isin(TESTABLE)])
    if not frames:
        return {"graded": 0, "with_token": 0, "matches": 0}
    allm = pd.concat(frames, ignore_index=True)
    tok = allm[allm["class1_verdict"].isin(TESTABLE)].copy()
    judge = tok["judge_baseline_verdict"].astype(str).str.strip().str.upper().map(JUDGE_TO_TOKEN)
    return {
        "graded": int(len(allm)),
        "with_token": int(len(tok)),
        "matches": int((judge == tok["class1_verdict"]).sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Judge vs printed-check token agreement")
    ap.add_argument("--exp-dir", nargs="+", required=True)
    a = ap.parse_args(argv)
    r = compute(a.exp_dir)
    pct = 100.0 * r["matches"] / r["with_token"] if r["with_token"] else float("nan")
    print(f"oracle-gradable LASSI variants: {r['graded']}")
    print(f"variants whose built-in check prints a PASS/FAIL token: {r['with_token']}")
    print(f"judge verdict matches the printed token: {r['matches']} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
